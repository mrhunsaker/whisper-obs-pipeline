#!/usr/bin/env python3
"""3-channel transcription (and optional speech translation) with IBM Granite Speech 5.0 2B.

Model:    ibm-granite/granite-speech-5.0-2b  (released 2026-10-20, Apache 2.0)
          ASR: English, French, German, Spanish, Portuguese, Japanese
          Translation: those languages <-> English, plus English -> Italian / Mandarin
Backend:  Transformers (AutoModelForSpeechSeq2Seq). IBM recommends segments up to ~2 min.
Note:     --model-id ibm-granite/granite-speech-5.0-470m-turboctc is the much faster
          (but ASR-only, 7-language) sibling released/updated 2026-10-21.

    python granite_pipeline.py session.wav --names host,guest,game
    python granite_pipeline.py session.wav --language German --translate-to English
"""
from common import ModelSpec, run

PROMPT_PUNCT = "transcribe the speech with proper punctuation and capitalization."
PROMPT_RAW = "can you transcribe the speech into a written format?"


def extra(p):
    p.add_argument("--raw", action="store_true", help="unpunctuated lowercase-ish transcript prompt")
    p.add_argument("--translate-to", default=None, metavar="LANG",
                   help="speech translation target: English, French, German, Spanish, Japanese, Italian, Mandarin")
    p.add_argument("--keywords", default=None, help="comma-separated bias words (up to 2000)")


def build_prompt(args) -> str:
    kw = f" Keywords: {args.keywords}" if args.keywords else ""
    if args.translate_to:
        if args.keywords:
            return f"translate the speech to {args.translate_to}.{kw}"
        return f"translate the speech to {args.translate_to} with proper punctuation and capitalization."
    if args.keywords:
        return f"transcribe the speech to text.{kw}"
    if args.language:
        return (f"The speech is in {args.language}. Transcribe it exactly; do not translate. "
                f"{PROMPT_RAW}")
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
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=budget, do_sample=False, num_beams=1)
    new = out[0, inputs["input_ids"].shape[-1]:].unsqueeze(0)
    return tok.batch_decode(new, add_special_tokens=False, skip_special_tokens=True)[0], None


SPEC = ModelSpec(key="granite", default_model_id="ibm-granite/granite-speech-5.0-2b",
                 default_chunk_s=90.0, load=load, infer=infer, extra_args=extra)

if __name__ == "__main__":
    run(SPEC)
