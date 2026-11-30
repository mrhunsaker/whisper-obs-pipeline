#!/usr/bin/env python3
"""NVIDIA Canary-Qwen 2.5B via the NeMo SpeechLM2 SALM runtime.

This is distinct from the legacy qwen-asr wrapper and from Transformers Canary-1B.
Install the optional backend with: uv sync --extra canary-qwen
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import common
from common import SR, ModelSpec, run

SUPPORTS = frozenset({"prompt", "max_new_tokens", "threads", "seed"})


def load(model_id, device, args):
    from nemo.collections.speechlm2.models import SALM

    model = SALM.from_pretrained(model_id)
    model = model.to("cuda:0" if device == "cuda" else "cpu").eval()
    return model


def infer(model, wav, device, args):
    import soundfile as sf
    import torch

    instruction = "Transcribe the following:"
    if args.prompt:
        instruction += f" Use these vocabulary hints where appropriate: {args.prompt}."
    content = f"{instruction} {model.audio_locator_tag}"

    with tempfile.TemporaryDirectory(prefix="wop-canary-qwen-") as tmp:
        audio_path = Path(tmp) / "chunk.wav"
        sf.write(audio_path, wav, SR, subtype="PCM_16")
        prompts = [[{
            "role": "user",
            "content": content,
            "audio": [str(audio_path)],
        }]]
        with torch.inference_mode():
            answer_ids = model.generate(
                prompts=prompts,
                max_new_tokens=args.max_new_tokens or 256,
            )
    answer = answer_ids[0]
    if hasattr(answer, "cpu"):
        answer = answer.cpu()
    return model.tokenizer.ids_to_text(answer).strip(), None


SPEC = ModelSpec(
    key="canary-qwen",
    default_model_id="nvidia/canary-qwen-2.5b",
    default_chunk_s=30.0,
    load=load,
    infer=infer,
    supports=SUPPORTS,
)

if __name__ == "__main__":
    run(SPEC)
