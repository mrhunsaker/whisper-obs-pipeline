#!/usr/bin/env python3
"""Transcribe OBS multitrack recordings with native Transformers Qwen3-ASR.

Checkpoint: Qwen/Qwen3-ASR-1.7B-hf (Apache-2.0; 30 languages and 22 Chinese dialects).
Transformers: native support from 5.13.0; this project already requires >=5.17.0.
The adapter uses AutoProcessor.apply_transcription_request; qwen-asr is not required.

Shared options:
    --language       native language hint (unset / auto = model language detection)
    --prompt         free-form context / vocabulary hint
    --temperature    do_sample + temperature
    --beam-size      num_beams
    --max-new-tokens generation token limit
    --threads/--seed PyTorch runtime settings

Qwen's ASR checkpoint does not itself emit timestamps. The common pipeline assigns each
recognized chunk to its source audio interval.
"""
from __future__ import annotations

import os
import tempfile

import common
from common import SR, ModelSpec, run

SUPPORTS = frozenset({"language", "temperature", "beam_size", "prompt", "max_new_tokens", "threads", "seed"})


def model_load_kwargs(dtype, args):
    """Keep model loading compatible with ROCm and strict offline execution."""
    return {
        "dtype": dtype,
        "attn_implementation": "sdpa",
        "trust_remote_code": False,
        "token": False,
        "local_files_only": bool(getattr(args, "offline", False)),
        "low_cpu_mem_usage": True,
    }


def load(model_id, device, args):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    # PyTorch exposes AMD ROCm devices through its CUDA-compatible device API. SDPA
    # selects PyTorch attention kernels without requiring FlashAttention, which is not
    # a safe assumption on ROCm.
    local_only = bool(getattr(args, "offline", False))
    processor = AutoProcessor.from_pretrained(
        model_id, trust_remote_code=False, token=False, local_files_only=local_only)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id, **model_load_kwargs(dtype, args))
    model = model.to("cuda:0" if device == "cuda" else "cpu").eval()
    return model, processor


def prepare_inputs(processor, audio_path, model, args):
    """Build the native Qwen transcription request and place tensors on the model device."""
    return processor.apply_transcription_request(
        audio=audio_path,
        language=common.language_name(args.language),
        prompt=(f"Vocabulary: {args.prompt}" if args.prompt else None),
    ).to(model.device, model.dtype)


def infer(bundle, wav, device, args):
    import soundfile as sf
    import torch

    model, processor = bundle
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sf.write(path, wav, SR)
        inputs = prepare_inputs(processor, path, model, args)
        max_new_tokens = args.max_new_tokens or 256

        def generate(options):
            with torch.inference_mode():
                return model.generate(**inputs, max_new_tokens=max_new_tokens, **options)

        output_ids = common.with_decode_fallback(
            getattr(args, "_engine_key", "qwen"),
            lambda: generate(common.gen_kwargs(args)),
            lambda: generate({}),
        )
        generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
        parsed = processor.decode(generated_ids, return_format="parsed")[0]
        return str(parsed.get("transcription", "")).strip(), {"language": parsed.get("language")}
    finally:
        os.unlink(path)


SPEC = ModelSpec(
    key="qwen",
    default_model_id="Qwen/Qwen3-ASR-1.7B-hf",
    default_chunk_s=30.0,
    load=load,
    infer=infer,
    supports=SUPPORTS,
)

if __name__ == "__main__":
    run(SPEC)
