#!/usr/bin/env python3
"""Transcribe OBS multitrack .mkv files with NVIDIA Parakeet TDT 0.6B v3 (ONNX Runtime).

Why ONNX and not PyTorch: Parakeet's PyTorch loaders need either NeMo or a Transformers 5.x
release, and this project is pinned to transformers==4.57.6 (plus a ROCm torch that NeMo
would try to replace). onnx-asr runs the same weights with no PyTorch and no version
conflict. It is CPU-only here (no ROCm execution provider is installed), and still fast:
the 0.6B model is many times faster than real time on a modern laptop CPU.

Model:    nemo-parakeet-tdt-0.6b-v3 (25 European languages, language auto-detected, CC-BY-4.0)
          nemo-parakeet-tdt-0.6b-v2 is English-only and can be a little better on English.
          NOTE: --model-id here is an onnx-asr model name, not a Hugging Face repo id.
Limits:   onnx-asr handles ~20-30 s per call, so --chunk-s defaults to 20.
Output:   punctuated, capitalised text; chunk-level timestamps.

    uv run scripts/parakeet_pipeline.py ~/Videos/recordings
"""
from common import SR, ModelSpec, run


def extra(p):
    p.add_argument("--quantization", choices=["int8", "fp32"], default="int8",
                   help="int8 is the fastest with the same accuracy in practice (default)")


def load(model_id, device, args):
    import onnx_asr

    return onnx_asr.load_model(model_id, quantization=None if args.quantization == "fp32" else "int8")


def infer(model, wav, device, args):
    out = model.recognize(wav, sample_rate=SR)
    if isinstance(out, (list, tuple)):
        out = out[0]
    return str(getattr(out, "text", out)), None


SPEC = ModelSpec(key="parakeet", default_model_id="nemo-parakeet-tdt-0.6b-v3",
                 default_chunk_s=20.0, load=load, infer=infer, extra_args=extra, gpu=False)

if __name__ == "__main__":
    run(SPEC)
