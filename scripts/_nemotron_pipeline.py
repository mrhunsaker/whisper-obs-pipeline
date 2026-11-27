#!/usr/bin/env python3
"""3-channel transcription with NVIDIA Nemotron 3.5 ASR (streaming, 0.6B, 40 locales).

Model:    nvidia/nemotron-3.5-asr-streaming-0.6b  (released 2026-06-04, OpenMDW-1.1)
Backend:  Hugging Face Transformers >= 5.13 (AutoModelForRNNT) - no NeMo install needed,
          which matters on an AMD GPU. Runs offline over chunks here, not live-streaming.
Language: a locale such as en-US / de-DE / es-ES (default en-US), a bare code (de), or
          "auto" to let the model detect it (detected locale is stored per segment).

    python nemotron_pipeline.py session.wav --names host,guest,game --language en-US
"""
import re

from common import SR, ModelSpec, run

TAG = re.compile(r"<([a-z]{2,3}-[A-Z]{2})>")


def load(model_id, device, args):
    from transformers import AutoModelForRNNT, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForRNNT.from_pretrained(model_id, device_map="cuda:0" if device == "cuda" else "cpu")
    model.eval()
    return model, processor


def _first(x):
    return x[0] if isinstance(x, (list, tuple)) else x


def infer(bundle, wav, device, args):
    import torch

    model, processor = bundle
    lang = args.language or "en-US"
    inputs = processor(wav, sampling_rate=SR, language=lang)
    inputs.to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, return_dict_in_generate=True)
    text = _first(processor.decode(out.sequences, skip_special_tokens=True))
    info = None
    if lang == "auto":
        tagged = _first(processor.decode(out.sequences, skip_special_tokens=False))
        m = TAG.search(tagged)
        info = {"language": m.group(1) if m else None}
    return text, info


SPEC = ModelSpec(key="nemotron", default_model_id="nvidia/nemotron-3.5-asr-streaming-0.6b",
                 default_chunk_s=60.0, load=load, infer=infer)

if __name__ == "__main__":
    run(SPEC)
