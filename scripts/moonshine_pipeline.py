#!/usr/bin/env python3
"""English-only Moonshine Base ASR through the CPU-only sherpa-onnx runtime.

The int8 ONNX checkpoint is designed for efficient on-device transcription. This adapter
intentionally stays on CPU; it does not load or consume the PyTorch/ROCm GPU.
"""
from __future__ import annotations

from pathlib import Path

import common
from common import SR, ModelSpec, run

MODEL_FILES = [
    "preprocess.onnx",
    "encode.int8.onnx",
    "uncached_decode.int8.onnx",
    "cached_decode.int8.onnx",
    "tokens.txt",
]
SUPPORTS = frozenset({"threads"})


def load(model_id, device, args):
    import sherpa_onnx
    from huggingface_hub import snapshot_download

    local = Path(model_id).expanduser()
    if local.is_dir():
        model_dir = local
    else:
        model_dir = Path(snapshot_download(
            repo_id=model_id,
            allow_patterns=MODEL_FILES,
            local_files_only=bool(getattr(args, "offline", False)),
        ))

    return sherpa_onnx.OfflineRecognizer.from_moonshine(
        preprocessor=str(model_dir / "preprocess.onnx"),
        encoder=str(model_dir / "encode.int8.onnx"),
        uncached_decoder=str(model_dir / "uncached_decode.int8.onnx"),
        cached_decoder=str(model_dir / "cached_decode.int8.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        num_threads=args.threads or 2,
        provider="cpu",
    )


def infer(recognizer, wav, device, args):
    stream = recognizer.create_stream()
    stream.accept_waveform(SR, wav)
    recognizer.decode_stream(stream)
    return stream.result.text.strip(), None


SPEC = ModelSpec(
    key="moonshine",
    default_model_id="csukuangfj/sherpa-onnx-moonshine-base-en-int8",
    default_chunk_s=20.0,
    load=load,
    infer=infer,
    gpu=False,
    supports=SUPPORTS,
    english_only=True,
)

if __name__ == "__main__":
    run(SPEC)
