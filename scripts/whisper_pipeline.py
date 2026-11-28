#!/usr/bin/env python3
"""Transcribe OBS multitrack .mkv files with OpenAI Whisper through PyTorch (ROCm).

This is the PyTorch counterpart of whisperCPPPipeline.sh, so the two can be compared.

Model:    openai/whisper-large-v3 (same size as the ggml-large-v3.bin the shell script
          defaults to). --model-id openai/whisper-large-v3-turbo is ~3x faster.
Backend:  Transformers ASR pipeline, fp16 on the GPU, fp32 on CPU.
Timing:   Whisper's own segment timestamps are used, like whisper.cpp does.
Language: Whisper language name or code (en, english, de, ...). Unset = auto-detect
          per chunk. Pass --language en for English recordings: it avoids mis-detection
          on short utterances.

    uv run scripts/whisper_pipeline.py ~/Videos/recordings --language en
"""
from common import SR, ModelSpec, run


def extra(p):
    p.add_argument("--translate", action="store_true",
                   help="translate to English instead of transcribing (Whisper's built-in task)")
    p.add_argument("--prompt", default=None,
                   help="initial prompt (names/jargon); biases spelling, it is not an instruction")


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
    pipe._prompt_ids = (pipe.tokenizer.get_prompt_ids(args.prompt, return_tensors="pt")
                        if args.prompt else None)
    return pipe


def infer(pipe, wav, device, args):
    import torch

    gen = {"task": "translate" if args.translate else "transcribe"}
    if args.language:
        gen["language"] = args.language
    if pipe._prompt_ids is not None:
        gen["prompt_ids"] = pipe._prompt_ids.to("cuda:0" if device == "cuda" else "cpu")
    with torch.inference_mode():
        out = pipe({"raw": wav, "sampling_rate": SR}, return_timestamps=True, generate_kwargs=gen)

    dur = len(wav) / SR
    segs = []
    for c in out.get("chunks") or []:
        start, end = c["timestamp"]
        start = 0.0 if start is None else float(start)
        end = dur if end is None else float(end)
        segs.append((start, max(end, start), c["text"].strip()))
    return out["text"], ({"segments": segs} if segs else None)


SPEC = ModelSpec(key="whisper", default_model_id="openai/whisper-large-v3",
                 default_chunk_s=30.0, load=load, infer=infer, extra_args=extra)

if __name__ == "__main__":
    run(SPEC)
