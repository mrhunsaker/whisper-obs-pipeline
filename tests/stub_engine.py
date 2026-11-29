#!/usr/bin/env python3
"""Stand-in engine for tests: runs scripts/common.py's real pipeline with a fake model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from common import ModelSpec, run  # noqa: E402

TEXT = {
    "a": "The quick brown fox jumps over the lazy dog.",
    "b": "the quick brown fox jumps over the lazy dog",
    "c": "the quick brown box jumps over the lazy dog",
    "d": "the quick brown socks jumps over the lazy dog",
}


def extra(p):
    p.add_argument("--variant", default="a")


SPEC = ModelSpec(
    key="stub", default_model_id="stub/model", default_chunk_s=30.0, gpu=False, extra_args=extra,
    load=lambda model_id, device, args: object(),
    infer=lambda model, wav, device, args: (TEXT[args.variant], {"language": "en"}))

if __name__ == "__main__":
    run(SPEC)
