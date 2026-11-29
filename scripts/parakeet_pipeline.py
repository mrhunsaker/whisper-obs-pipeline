#!/usr/bin/env python3
"""Transcribe OBS multitrack recordings with NVIDIA Parakeet TDT 0.6B v2 (English, ONNX Runtime).

Why ONNX and not PyTorch: Parakeet's PyTorch loaders need either NeMo or a Transformers 5.x
release, and this project is pinned to transformers==4.57.6 (plus a ROCm torch that NeMo
would try to replace). onnx-asr runs the same weights with no PyTorch and no version
conflict. It is CPU-only here (no ROCm execution provider is installed), and still fast:
the 0.6B model is many times faster than real time on a modern laptop CPU.

Model:    nemo-parakeet-tdt-0.6b-v2 (English only, CC-BY-4.0): the right pick when every
          recording is English. --model-id nemo-parakeet-tdt-0.6b-v3 gives the 25-language
          model; onnx-asr also loads nemo-parakeet-ctc-0.6b, nemo-parakeet-rnnt-0.6b and
          nemo-canary-1b-v2 the same way.
          NOTE: --model-id here is an onnx-asr model name, not a Hugging Face repo id.
Limits:   onnx-asr handles ~20-30 s per call, so --chunk-s defaults to 20.
Output:   punctuated, capitalised text; chunk-level timestamps.

Shared options: Parakeet decodes greedily with no prompt or sampling controls, so only
    --threads        ONNX Runtime intra-op threads
is applied. --language en is accepted silently (the model is English); the other shared
options are reported once and ignored.

    uv run scripts/parakeet_pipeline.py ~/Videos/recordings
"""
from common import SR, ModelSpec, run

SUPPORTS = frozenset({"threads"})


def extra(p):
    p.add_argument("--quantization", choices=["int8", "fp32"], default="int8",
                   help="int8 is smaller and faster (default); fp32 is the unquantised model")


def load(model_id, device, args):
    import onnx_asr

    kw = {}
    if args.threads:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        kw["sess_options"] = so
    return onnx_asr.load_model(model_id, quantization=None if args.quantization == "fp32" else "int8", **kw)


def infer(model, wav, device, args):
    out = model.recognize(wav, sample_rate=SR)
    if isinstance(out, (list, tuple)):
        out = out[0]
    return str(getattr(out, "text", out)), None


SPEC = ModelSpec(key="parakeet", default_model_id="nemo-parakeet-tdt-0.6b-v2", default_chunk_s=20.0,
                 load=load, infer=infer, extra_args=extra, gpu=False, supports=SUPPORTS, english_only=True)

if __name__ == "__main__":
    run(SPEC)
