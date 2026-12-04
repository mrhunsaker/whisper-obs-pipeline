#!/usr/bin/env python3
"""Pre-download the ASR checkpoints and fusion judge used by this project.

The Hugging Face cache is shared by Transformers, ONNX-ASR and sherpa-onnx model snapshots. Set HF_HOME before
importing any model loader so the cache can live on a large data drive.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import engines

ENGINE_MODEL_IDS = {
    "whisper": "openai/whisper-large-v3",
    "granite": "ibm-granite/granite-speech-5.0-2b",
    "granite41": "ibm-granite/granite-speech-4.1-2b",
    "kyutai": "kyutai/stt-2.6b-en-trfs",
    "nemotron": "nvidia/nemotron-3.5-asr-streaming-0.6b",
    "qwen": "Qwen/Qwen3-ASR-1.7B-hf",
    "qwen06": "Qwen/Qwen3-ASR-0.6B-hf",
    "distil": "distil-whisper/distil-large-v3",
    "moonshine": "csukuangfj/sherpa-onnx-moonshine-base-en-int8",
    "sensevoice": "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
}
ENGINE_ALLOW_PATTERNS = {
    "moonshine": ["preprocess.onnx", "encode.int8.onnx", "uncached_decode.int8.onnx", "cached_decode.int8.onnx", "tokens.txt"],
    "sensevoice": ["model.int8.onnx", "tokens.txt"],
}
JUDGES = {
    "granite": "ibm-granite/granite-4.0-micro",
    "qwen": "Qwen/Qwen3-1.7B",
    "qwen-4b": "Qwen/Qwen3-4B",
}


def engine_model_id(tag: str, definition: engines.EngineDef) -> str:
    """Return the exact HF repository selected by an engine, including registry overrides."""
    if "--model-id" in definition.args:
        return definition.args[definition.args.index("--model-id") + 1]
    return ENGINE_MODEL_IDS[tag]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engines", default="default",
                   help="default, all, or comma-separated registered engine tags")
    p.add_argument("--judge", default="granite",
                   help="fusion judge alias or Hugging Face model ID (default: granite)")
    p.add_argument("--no-judge", action="store_true",
                   help="skip downloading a fusion judge")
    p.add_argument("--model-cache", type=Path, default=None,
                   help="Hugging Face cache root (sets HF_HOME)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.model_cache:
        cache = args.model_cache.expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache)
        os.environ["HF_HUB_CACHE"] = str(cache / "hub")

    tags = (engines.DEFAULT_TAGS if args.engines == "default" else
            engines.ALL_TAGS if args.engines == "all" else
            [tag.strip() for tag in args.engines.split(",") if tag.strip()])
    unknown = [tag for tag in tags if tag not in engines.ENGINES]
    if unknown:
        print("Unknown engine(s): " + ", ".join(unknown), file=sys.stderr)
        return 2

    # Import only after HF_HOME has been configured.
    from huggingface_hub import snapshot_download

    models = []
    for tag in tags:
        definition = engines.ENGINES[tag]
        model_id = (definition.args[definition.args.index("--model-id") + 1]
                    if "--model-id" in definition.args else None)
        if tag == "parakeet":
            models.append((tag, "onnx-asr:" + (model_id or "nemo-parakeet-tdt-0.6b-v2")))
        else:
            repo_id = engine_model_id(tag, definition)
            models.append((tag, repo_id, ENGINE_ALLOW_PATTERNS.get(tag)))

    if not args.no_judge:
        judge_id = JUDGES.get(args.judge, args.judge)
        models.append(("fusion judge", judge_id, None))

    failed = []
    for entry in models:
        tag, model_id, *options = entry
        print(f"\n[{tag}] {model_id}", flush=True)
        try:
            if model_id.startswith("onnx-asr:"):
                import onnx_asr
                # Loading creates/downloads the ONNX model in the same HF cache used offline later.
                onnx_asr.load_model(model_id.split(":", 1)[1], quantization="int8")
            else:
                kwargs = {"repo_id": model_id}
                if options and options[0]:
                    kwargs["allow_patterns"] = options[0]
                snapshot_download(**kwargs)
            print(f"[{tag}] cached", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed.append((tag, model_id, exc))
            print(f"[{tag}] FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    if failed:
        print("\nSome models were not cached:", file=sys.stderr)
        for tag, model_id, exc in failed:
            print(f"  {tag}: {model_id}: {exc}", file=sys.stderr)
        return 1
    print("\nAll requested model assets are cached.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
