#!/usr/bin/env python3
"""English-only Distil-Whisper large-v3 using the shared Whisper inference implementation.

Checkpoint: distil-whisper/distil-large-v3 (MIT; 756M parameters).
Transformers compatibility: model card supports Transformers >=4.39; project pins 4.57.6.
Vocabulary: .dictionary / --prompt is passed as Whisper initial-prompt token IDs.
This is optional because it is a distilled Whisper-family sibling, not an independent
architecture. Use --engines all or --engines distil to run it.
"""
from __future__ import annotations

import common
import whisper_pipeline as whisper
from common import ModelSpec, run

SUPPORTS = whisper.SUPPORTS


def load(model_id, device, args):
    args._engine_key = "distil"
    return whisper.load(model_id, device, args)


def infer(pipe, wav, device, args):
    requested = (args.language or "en").strip().lower()
    if requested not in ("en", "english", "auto"):
        raise ValueError("Distil-Whisper large-v3 is English-only; use --language en")
    if requested == "auto":
        common.notice("[distil] English-only checkpoint: forcing language=en instead of auto detection")
    args.language = "en"
    args.translate = False
    return whisper.infer(pipe, wav, device, args)


SPEC = ModelSpec(
    key="distil",
    default_model_id="distil-whisper/distil-large-v3",
    default_chunk_s=30.0,
    load=load,
    infer=infer,
    supports=SUPPORTS,
    english_only=True,
)

if __name__ == "__main__":
    run(SPEC)
