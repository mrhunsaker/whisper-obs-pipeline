#!/usr/bin/env python3
"""Transcribe OBS multitrack recordings with OpenAI Whisper through PyTorch (ROCm).

This is the PyTorch counterpart of whisperCPPPipeline.sh, so the two can be compared.

Model:    openai/whisper-large-v3 (same size as the ggml-large-v3.bin the shell script
          defaults to). --model-id openai/whisper-large-v3-turbo is ~3x faster.
Backend:  Transformers ASR pipeline, fp16 on the GPU, fp32 on CPU.
Timing:   Whisper's own segment timestamps are used, like whisper.cpp does.

How the shared options map onto Whisper's own terms:
    --language                      `language` (code; en). Unset = detect per chunk, so pass en for English
    --temperature                   `temperature` (+ do_sample when above 0)
    --beam-size                     `num_beams`
    --prompt                        `prompt_ids`: the "initial prompt" (spelling hints, not instructions)
    --max-new-tokens                `max_new_tokens`
    --no-speech-threshold           `no_speech_threshold`
    --logprob-threshold             `logprob_threshold`
    --compression-ratio-threshold   `compression_ratio_threshold`   (whisper.cpp: entropy threshold)
    --threads/--seed                torch.set_num_threads / torch.manual_seed
  When a threshold is set, Whisper's temperature fallback is enabled: 0.0, 0.2, ... up to 1.0 (as in
  the original Whisper and whisper.cpp), starting from --temperature if you gave one.

    uv run scripts/whisper_pipeline.py ~/Videos/recordings --language en
"""
import common
from common import SR, ModelSpec, run

SUPPORTS = frozenset({"language", "temperature", "beam_size", "prompt", "max_new_tokens", "threads", "seed",
                      "no_speech_threshold", "logprob_threshold", "compression_ratio_threshold"})
# Whisper reserves decoder context for generated text; keep the initial prompt to half
# of max_target_positions so it cannot consume the model's entire 448-token context.
MAX_PROMPT_TOKENS = 224


def build_prompt_ids(tokenizer, prompt: str | None, max_tokens: int = MAX_PROMPT_TOKENS, engine_key: str = "whisper"):
    """Build a bounded Whisper initial prompt, retaining its leading special/prompt tokens."""
    if not prompt:
        return None
    prompt_ids = tokenizer.get_prompt_ids(prompt, return_tensors="pt")
    token_count = int(prompt_ids.shape[-1])
    if token_count > max_tokens:
        common.notice(
            f"[{engine_key}] vocabulary prompt has {token_count} tokens; truncating to "
            f"{max_tokens} to fit Whisper's decoder context")
        prompt_ids = prompt_ids[..., :max_tokens]
    return prompt_ids


def extra(p):
    p.add_argument("--translate", action="store_true",
                   help="translate to English instead of transcribing (Whisper's built-in task)")


def load(model_id, device, args):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    on_gpu = device == "cuda"
    dtype = torch.float16 if on_gpu else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, torch_dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True)
    processor = AutoProcessor.from_pretrained(model_id)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=dtype,
        device="cuda:0" if on_gpu else "cpu",
    )
    pipe._engine_key = getattr(args, "_engine_key", "whisper")
    pipe._prompt_ids = build_prompt_ids(pipe.tokenizer, args.prompt, engine_key=pipe._engine_key)
    return pipe


def tuned_kwargs(args) -> dict:
    kw = common.gen_kwargs(args)
    if args.max_new_tokens:
        kw["max_new_tokens"] = args.max_new_tokens
    guards = {"no_speech_threshold": args.no_speech_threshold, "logprob_threshold": args.logprob_threshold,
              "compression_ratio_threshold": args.compression_ratio_threshold}
    guards = {k: v for k, v in guards.items() if v is not None}
    if guards:
        kw.update(guards)
        base = args.temperature or 0.0   # fallback needs a list of temperatures to climb through
        kw.pop("do_sample", None)
        kw["temperature"] = tuple(sorted({round(min(base + 0.2 * i, 1.0), 2) for i in range(6)}))
    return kw


def infer(pipe, wav, device, args):
    import torch

    base = {"task": "translate" if args.translate else "transcribe"}
    if args.language:
        base["language"] = common.language_code(args.language)
    if pipe._prompt_ids is not None:
        base["prompt_ids"] = pipe._prompt_ids.to("cuda:0" if device == "cuda" else "cpu")

    def run_pipe(gen):
        with torch.inference_mode():
            return pipe({"raw": wav, "sampling_rate": SR}, return_timestamps=True, generate_kwargs=gen)

    out = common.with_decode_fallback(getattr(pipe, "_engine_key", "whisper"), lambda: run_pipe({**base, **tuned_kwargs(args)}),
                                      lambda: run_pipe(base))
    dur = len(wav) / SR
    segs = []
    for c in out.get("chunks") or []:
        start, end = c["timestamp"]
        start = 0.0 if start is None else float(start)
        end = dur if end is None else float(end)
        segs.append((start, max(end, start), c["text"].strip()))
    return out["text"], ({"segments": segs} if segs else None)


SPEC = ModelSpec(key="whisper", default_model_id="openai/whisper-large-v3", default_chunk_s=30.0,
                 load=load, infer=infer, extra_args=extra, supports=SUPPORTS)

if __name__ == "__main__":
    run(SPEC)
