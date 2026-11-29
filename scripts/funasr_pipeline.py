#!/usr/bin/env python3
"""Fun-ASR-Nano through its native Transformers export.

Checkpoint: FunAudioLLM/Fun-ASR-Nano-2512-hf (English, Chinese and Japanese).
Requires Transformers >=5.17.0. The native HF export supports contextual prompts and
keyword lists, but does not include the original checkpoint's CTC timestamps/diarization.
The upstream GPU validation is CUDA-specific; ROCm behavior must be checked locally.
"""
from __future__ import annotations

import common
from common import SR, ModelSpec, run

SUPPORTS = frozenset({"language", "temperature", "beam_size", "prompt", "max_new_tokens", "threads", "seed"})
REVISION = "d93b302ee7fd505e1b3576120fc142fc6f7820e1"


def load(model_id, device, args):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(
        model_id, revision=REVISION, trust_remote_code=False, token=False)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, revision=REVISION, trust_remote_code=False, token=False, dtype=dtype)
    model = model.to("cuda:0" if device == "cuda" else "cpu").eval()
    return model, processor


def infer(bundle, wav, device, args):
    import torch

    model, processor = bundle
    language = common.language_code(args.language)
    if language == "auto":
        language = None
    keywords = [term.strip() for term in (args.prompt or "").split(",") if term.strip()]
    inputs = processor.apply_transcription_request(
        audio=wav,
        language=language,
        prompt=args.prompt or None,
        keywords=keywords or None,
        processor_kwargs={
            "return_tensors": "pt",
            "audio_kwargs": {"sampling_rate": SR},
            "text_kwargs": {"padding": True},
        },
    ).to(model.device, model.dtype)
    opts = common.gen_kwargs(args)
    opts["max_new_tokens"] = args.max_new_tokens or 256
    with torch.inference_mode():
        generated = model.generate(**inputs, **opts)
    new_tokens = generated[:, inputs.input_ids.shape[1]:]
    text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    return text.strip(), None


SPEC = ModelSpec(
    key="funasr",
    default_model_id="FunAudioLLM/Fun-ASR-Nano-2512-hf",
    default_chunk_s=30.0,
    load=load,
    infer=infer,
    supports=SUPPORTS,
)

if __name__ == "__main__":
    run(SPEC)
