#!/usr/bin/env python3
"""Microsoft VibeVoice-ASR through native Transformers.

Checkpoint: microsoft/VibeVoice-ASR-HF. Requires Transformers >=5.3.0.
The processor accepts contextual hotwords/prompts and the model can produce structured
speaker/timestamp output; this adapter requests transcription text for each isolated OBS track.
"""
from __future__ import annotations

import numpy as np

import common
from common import SR, ModelSpec, run

SUPPORTS = frozenset({"temperature", "beam_size", "prompt", "max_new_tokens", "threads", "seed"})
MODEL_SR = 24000


def load(model_id, device, args):
    import torch
    from transformers import AutoProcessor, VibeVoiceAsrForConditionalGeneration

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=dtype, low_cpu_mem_usage=True)
    model = model.to("cuda:0" if device == "cuda" else "cpu").eval()
    return model, processor


def infer(bundle, wav, device, args):
    import torch
    import torchaudio

    model, processor = bundle
    audio = torchaudio.functional.resample(torch.from_numpy(wav), SR, MODEL_SR).numpy()
    inputs = processor.apply_transcription_request(
        audio=audio,
        prompt=args.prompt or None,
    ).to(model.device, model.dtype)
    opts = common.gen_kwargs(args)
    if args.max_new_tokens:
        opts["max_new_tokens"] = args.max_new_tokens
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **opts)
    generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
    text = processor.decode(generated_ids, return_format="transcription_only")[0]
    return text.strip(), None


SPEC = ModelSpec(
    key="vibevoice",
    default_model_id="microsoft/VibeVoice-ASR-HF",
    default_chunk_s=60.0,
    load=load,
    infer=infer,
    supports=SUPPORTS,
)

if __name__ == "__main__":
    run(SPEC)
