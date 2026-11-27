#!/usr/bin/env python3
"""3-channel transcription with Qwen3-ASR (replaces whisper.cpp for this run).

Model:    Qwen/Qwen3-ASR-1.7B  (Apache 2.0; 52 languages/dialects; auto language ID)
          use --model-id Qwen/Qwen3-ASR-0.6B for a lighter/faster model
Backend:  `qwen-asr` package, transformers backend (vLLM is not used: not practical on a laptop AMD GPU)
Language: leave unset for auto-detect, or pass English / German / ... (ISO codes like en, de also work)

    python qwen_pipeline.py session.wav --names host,guest,game
"""
import os
import tempfile

from common import SR, ModelSpec, run

LANG_NAMES = {
    "en": "English", "zh": "Chinese", "yue": "Cantonese", "ja": "Japanese", "ko": "Korean",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese", "it": "Italian",
    "ru": "Russian", "ar": "Arabic", "hi": "Hindi", "nl": "Dutch", "tr": "Turkish",
}


def load(model_id, device, args):
    import torch
    from qwen_asr import Qwen3ASRModel

    on_gpu = device == "cuda"
    return Qwen3ASRModel.from_pretrained(
        model_id,
        dtype=torch.bfloat16 if on_gpu else torch.float32,
        device_map="cuda:0" if on_gpu else "cpu",
        max_inference_batch_size=1,
        max_new_tokens=args.max_new_tokens or 1024,
    )


def infer(model, wav, device, args):
    import soundfile as sf

    lang = args.language and LANG_NAMES.get(args.language.lower(), args.language)
    # a temp file is the most reliably supported input type of qwen-asr
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sf.write(path, wav, SR)
        res = model.transcribe(audio=path, language=lang or None)
    finally:
        os.unlink(path)
    r = res[0]
    return r.text, {"language": getattr(r, "language", None)}


SPEC = ModelSpec(key="qwen", default_model_id="Qwen/Qwen3-ASR-1.7B",
                 default_chunk_s=30.0, load=load, infer=infer)

if __name__ == "__main__":
    run(SPEC)
