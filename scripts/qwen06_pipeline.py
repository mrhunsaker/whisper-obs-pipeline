#!/usr/bin/env python3
"""Qwen3-ASR 0.6B using the shared native Transformers/ROCm adapter."""
from __future__ import annotations

import qwen_pipeline
from common import ModelSpec, run

def infer(bundle, wav, device, args):
    args._engine_key = "qwen06"
    return qwen_pipeline.infer(bundle, wav, device, args)


SPEC = ModelSpec(
    key="qwen06",
    default_model_id="Qwen/Qwen3-ASR-0.6B-hf",
    default_chunk_s=qwen_pipeline.SPEC.default_chunk_s,
    load=qwen_pipeline.load,
    infer=infer,
    supports=qwen_pipeline.SUPPORTS,
)

if __name__ == "__main__":
    run(SPEC)
