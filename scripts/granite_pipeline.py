#!/usr/bin/env python3
"""Transcribe (or translate) recordings with IBM Granite Speech.

Models:   ibm-granite/granite-speech-5.0-2b  (default; released 2026-10-20, Apache 2.0)
          ibm-granite/granite-speech-4.1-2b  (--model-id ...; run it under its own folder with --tag granite41)
          ASR: English, French, German, Spanish, Portuguese, Japanese.
Backend:  Transformers (AutoModelForSpeechSeq2Seq). IBM recommends segments up to ~2 min.

Granite Speech is prompted with text, so some shared options become part of the prompt:
    --language       English (or unset): the plain punctuating prompt. Any other language adds
                     "The speech is in <language>. Transcribe it exactly; do not translate."
    --prompt         a keyword list: the prompt becomes "transcribe the speech to text. Keywords: <prompt>"
                     (names and jargon, comma separated)
    --temperature    `do_sample` + `temperature`        --beam-size   `num_beams`
    --max-new-tokens `max_new_tokens` (default: 8 tokens per second of audio + 64)
    --threads/--seed torch.set_num_threads / torch.manual_seed
  Granite has no equivalent of the Whisper-family thresholds; those are reported and ignored.

    uv run scripts/granite_pipeline.py ~/Videos/recordings
    uv run scripts/granite_pipeline.py ~/Videos/recordings --tag granite41 --model-id ibm-granite/granite-speech-4.1-2b
    uv run scripts/granite_pipeline.py talk.mkv --language German --translate-to English
"""
import common
from common import ModelSpec, run

SUPPORTS = frozenset({"language", "temperature", "beam_size", "prompt", "max_new_tokens", "threads", "seed"})
PROMPT_PUNCT = "transcribe the speech with proper punctuation and capitalization."
PROMPT_RAW = "can you transcribe the speech into a written format?"


def extra(p):
    p.add_argument("--raw", action="store_true", help="unpunctuated transcript prompt")
    p.add_argument("--translate-to", default=None, metavar="LANG",
                   help="speech translation target: English, French, German, Spanish, Japanese, Italian, Mandarin")


def build_prompt(args) -> str:
    kw = f" Keywords: {args.prompt}" if args.prompt else ""
    if args.translate_to:
        if kw:
            return f"translate the speech to {args.translate_to}.{kw}"
        return f"translate the speech to {args.translate_to} with proper punctuation and capitalization."
    if kw:
        return f"transcribe the speech to text.{kw}"
    if args.language and not common.is_english(args.language):
        return (f"The speech is in {common.language_name(args.language)}. "
                f"Transcribe it exactly; do not translate. {PROMPT_RAW}")
    return PROMPT_RAW if args.raw else PROMPT_PUNCT


def load(model_id, device, args):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        device_map=device,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    )
    model.eval()
    return model, processor


def infer(bundle, wav, device, args):
    import torch

    model, processor = bundle
    tok = processor.tokenizer
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "<|audio|>" + build_prompt(args)}],
        tokenize=False, add_generation_prompt=True)
    wav_t = torch.from_numpy(wav).unsqueeze(0)  # (1, N) mono 16 kHz
    inputs = processor(prompt, wav_t, device=device, return_tensors="pt").to(device)
    budget = args.max_new_tokens or int(len(wav) / 16000 * 8) + 64
    plain = {"do_sample": False, "num_beams": 1}

    def generate(opts):
        with torch.inference_mode():
            return model.generate(**inputs, max_new_tokens=budget, **opts)

    out = common.with_decode_fallback("granite", lambda: generate({**plain, **common.gen_kwargs(args)}),
                                      lambda: generate(plain))
    new = out[0, inputs["input_ids"].shape[-1]:].unsqueeze(0)
    return tok.batch_decode(new, add_special_tokens=False, skip_special_tokens=True)[0], None


SPEC = ModelSpec(key="granite", default_model_id="ibm-granite/granite-speech-5.0-2b", default_chunk_s=90.0,
                 load=load, infer=infer, extra_args=extra, supports=SUPPORTS)

if __name__ == "__main__":
    run(SPEC)
