#!/usr/bin/env python3
"""Multilingual SenseVoice Small ASR through the CPU-only sherpa-onnx runtime.

Uses the int8 ONNX export for English, Mandarin, Cantonese, Japanese and Korean. The
adapter intentionally stays on CPU and does not load the PyTorch/ROCm GPU.
"""
from __future__ import annotations

from pathlib import Path

import common
from common import SR, ModelSpec, run

MODEL_FILES = ["model.int8.onnx", "tokens.txt"]
LANGUAGES = frozenset({"auto", "zh", "en", "ja", "ko", "yue"})
SUPPORTS = frozenset({"language", "threads"})


def load(model_id, device, args):
    import sherpa_onnx
    from huggingface_hub import snapshot_download

    language = common.language_code(args.language) or "auto"
    if language not in LANGUAGES:
        raise ValueError(
            "SenseVoice supports --language auto, en, zh, yue, ja or ko; "
            f"received {args.language!r}"
        )

    local = Path(model_id).expanduser()
    if local.is_dir():
        model_dir = local
    else:
        model_dir = Path(snapshot_download(
            repo_id=model_id,
            allow_patterns=MODEL_FILES,
            local_files_only=bool(getattr(args, "offline", False)),
        ))

    return sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model_dir / "model.int8.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        num_threads=args.threads or 2,
        provider="cpu",
        language=language,
        use_itn=True,
    )


def infer(recognizer, wav, device, args):
    stream = recognizer.create_stream()
    stream.accept_waveform(SR, wav)
    recognizer.decode_stream(stream)
    return stream.result.text.strip(), None


SPEC = ModelSpec(
    key="sensevoice",
    default_model_id="csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
    default_chunk_s=30.0,
    load=load,
    infer=infer,
    gpu=False,
    supports=SUPPORTS,
)

if __name__ == "__main__":
    run(SPEC)
