#!/usr/bin/env python3
"""Mandarin SeACo-Paraformer with contextual hotword biasing via FunASR.

Install the optional backend with: uv sync --extra seaco
The selected checkpoint is Mandarin-only; invoke with --language zh.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import common
from common import SR, ModelSpec, run

SUPPORTS = frozenset({"language", "prompt", "threads", "seed"})


def load(model_id, device, args):
    from funasr import AutoModel

    return AutoModel(
        model=model_id,
        device="cuda:0" if device == "cuda" else "cpu",
        disable_update=True,
    )


def infer(model, wav, device, args):
    import soundfile as sf

    language = common.language_code(args.language)
    if language and language != "auto" and not language.startswith("zh"):
        raise ValueError("SeACo-Paraformer is Mandarin-only; run it with --language zh")

    hotword = (args.prompt or "").replace(",", " ").strip() or None
    with tempfile.TemporaryDirectory(prefix="wop-seaco-") as tmp:
        audio_path = Path(tmp) / "chunk.wav"
        sf.write(audio_path, wav, SR, subtype="PCM_16")
        kwargs = {"input": str(audio_path)}
        if hotword:
            kwargs["hotword"] = hotword
        result = model.generate(**kwargs)

    if isinstance(result, list) and result:
        item = result[0]
    else:
        item = result
    if isinstance(item, dict):
        text = item.get("text", "")
    else:
        text = str(item)
    return text.strip(), None


SPEC = ModelSpec(
    key="seaco",
    default_model_id="iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404",
    default_chunk_s=30.0,
    load=load,
    infer=infer,
    supports=SUPPORTS,
)

if __name__ == "__main__":
    run(SPEC)
