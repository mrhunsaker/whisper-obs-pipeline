#!/usr/bin/env python3
"""Verify that uv installed ROCm builds of torch/torchaudio and no NVIDIA/CUDA baggage.

    uv run --extra rocm scripts/check_rocm.py

The same extra must be supplied to later `uv run` commands (for example, `uv run --extra rocm translate ...`) unless using `--no-sync`.

Exit code 0 = good; 1 = something resolved to a CPU/CUDA wheel (it prints what and why).
"""
import importlib.metadata as md
import sys

problems = []

try:
    import torch
except Exception as e:  # noqa: BLE001
    sys.exit(f"cannot import torch: {e}")

print(f"torch        {torch.__version__}")
print(f"  HIP/ROCm   {getattr(torch.version, 'hip', None)}")
print(f"  CUDA       {getattr(torch.version, 'cuda', None)}")
print(f"  GPU usable {torch.cuda.is_available()}")

if not getattr(torch.version, "hip", None):
    problems.append("torch is not a ROCm build (torch.version.hip is None)")
if getattr(torch.version, "cuda", None):
    problems.append("torch was built against CUDA (NVIDIA)")

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  device {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB")
    x = torch.randn(1024, 1024, device="cuda")
    torch.cuda.synchronize()
    print(f"  GPU matmul ok (checksum {float((x @ x).sum()):.1f})")
elif getattr(torch.version, "hip", None):
    problems.append("ROCm torch is installed but sees no GPU: check your user is in the 'render' and "
                    "'video' groups, and try --hsa-override 11.0.0 (RDNA3 laptop GPUs like the RX 7700S)")

try:
    import torchaudio
    print(f"torchaudio   {torchaudio.__version__}")
    if "rocm" not in torchaudio.__version__:
        problems.append(f"torchaudio {torchaudio.__version__} has no '+rocm' tag - it came from PyPI")
except Exception as e:  # noqa: BLE001
    problems.append(f"torchaudio import failed: {e}")

if "rocm" not in torch.__version__:
    problems.append(f"torch {torch.__version__} has no '+rocm' tag - it came from PyPI")

baggage = sorted(d.metadata["Name"] for d in md.distributions()
                 if d.metadata["Name"] and (d.metadata["Name"].lower().startswith("nvidia-")
                                            or d.metadata["Name"].lower() in {"triton", "cuda-bindings"}))
if baggage:
    problems.append("CUDA packages installed: " + ", ".join(baggage))

print()
if problems:
    print("PROBLEMS:")
    for p in problems:
        print("  -", p)
    print("\nFix: run `uv sync --extra rocm`, then run this check as `uv run --extra rocm scripts/check_rocm.py`. Keep `--extra rocm` on subsequent `uv run` commands; otherwise uv syncs the default PyPI environment and replaces the ROCm wheels.")
    sys.exit(1)
print("OK: ROCm torch + torchaudio, no CUDA packages.")
