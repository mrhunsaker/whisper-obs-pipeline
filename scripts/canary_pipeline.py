#!/usr/bin/env python3
"""NVIDIA Canary-1B-v2 using the native Transformers implementation.

The Transformers implementation is available in the 5.x series (the model is documented
in current Transformers 5.24). Decoder output has no timestamps; segment alignment requires
the separate NeMo Forced Aligner, which this wrapper deliberately does not install.
"""
from __future__ import annotations

import common
from common import SR, ModelSpec, run

SUPPORTS = frozenset({"language", "max_new_tokens", "threads", "seed"})


def load(model_id, device, args):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    )
    model = model.to("cuda:0" if device == "cuda" else "cpu").eval()
    return model, processor


def infer(bundle, wav, device, args):
    import torch

    model, processor = bundle
    language = common.language_code(args.language) or "en"
    if language == "auto":
        language = "en"
    inputs = processor.apply_transcription_request(
        audio=wav,
        source_language=language,
        target_language=language,
        punctuation=True,
        return_tensors="pt",
    ).to(model.device, model.dtype)
    opts = {"max_new_tokens": args.max_new_tokens or 256}
    with torch.inference_mode():
        generated = model.generate(**inputs, **opts)
    return processor.decode(generated, skip_special_tokens=True)[0].strip(), None


SPEC = ModelSpec(
    key="canary",
    default_model_id="nvidia/canary-1b-v2",
    default_chunk_s=30.0,
    load=load,
    infer=infer,
    supports=SUPPORTS,
)

if __name__ == "__main__":
    run(SPEC)
