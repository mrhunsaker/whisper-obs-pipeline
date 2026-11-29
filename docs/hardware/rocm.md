# AMD GPU and ROCm

This project was built for an AMD GPU: a Framework Laptop with an additional discrete AMD graphics module next to the processor's integrated graphics. Everything works without a GPU too, only slower. This page covers getting the GPU used, and what to do when it is not.

## What uses the GPU

| Engine | GPU? | How |
|---|---|---|
| `whisper`, `qwen`, `granite`, `granite41`, `kyutai` | Yes | PyTorch ROCm build |
| The fusion model (Qwen3 / Granite) | Yes | PyTorch ROCm build |
| Standalone whisper.cpp Bash workflow | Depends on your whisper.cpp build | Build with HIP, CUDA or Vulkan for GPU inference ([Building whisper.cpp](../getting-started/whisper-cpp.md#3-build)) |
| `parakeet` | No | ONNX Runtime on the CPU; no ROCm execution provider is installed |

PyTorch exposes ROCm GPUs through its `cuda` API, so the logs say `cuda` even on an AMD card. The log line `GPU: <name> (ROCm/HIP <version>)` confirms that a ROCm build found your GPU.

## Prerequisites

- The `amdgpu` kernel driver loaded (standard on current Linux distributions).
- Your user in the `render` and `video` groups, then log out and in again:

  ```bash
  sudo usermod -aG render,video "$USER"
  ```
- Nothing else for the Python engines: the ROCm PyTorch wheels bring their own ROCm user-space libraries. A full ROCm SDK is needed only to build whisper.cpp with HIP.

See the AMD ROCm documentation for which GPUs and distributions are officially supported.

## Verify the installation

```bash
uv run scripts/check_rocm.py
```

It prints the torch version, whether it is a HIP build, whether a GPU is usable, each device's name and memory, and runs a small matrix multiplication on the GPU. It also lists any NVIDIA/CUDA packages that ended up installed. It exits 1 and explains the problem if:

- `torch` or `torchaudio` has no `+rocm` tag (it came from PyPI),
- torch was built against CUDA,
- ROCm torch is installed but sees no GPU,
- any `nvidia-*` package or `triton` is installed.

## When torch comes from PyPI

If you see `torch is not a ROCm build`, `uv` resolved `torch` from PyPI, where Linux wheels are built for NVIDIA CUDA. They install fine and then silently run on the CPU, which is why this project checks for it.

In `pyproject.toml`, three packages must be pinned to the ROCm index:

```toml
[tool.uv.sources]
torch = { index = "pytorch-rocm", marker = "sys_platform == 'linux'" }
torchaudio = { index = "pytorch-rocm", marker = "sys_platform == 'linux'" }
pytorch-triton-rocm = { index = "pytorch-rocm", marker = "sys_platform == 'linux'" }

[[tool.uv.index]]
name = "pytorch-rocm"
url = "https://download.pytorch.org/whl/rocm6.3"
explicit = true
```

Then re-resolve and verify:

```bash
uv lock --upgrade-package torch --upgrade-package torchaudio
uv sync
uv run scripts/check_rocm.py
```

If a stale environment persists, delete `.venv` and `uv.lock` and run `uv sync` again. Also make sure nothing you add later pulls in `torchvision` or another torch-family package from PyPI.

!!! note "Choosing a ROCm index"
    `rocm6.3` is what `pyproject.toml` uses. Newer PyTorch ROCm indexes exist (for example `rocm6.4`); check [pytorch.org](https://pytorch.org/get-started/locally/) for the current ones and change the URL to match the ROCm version your GPU supports.

## Choosing the discrete GPU

A laptop with both an integrated and a discrete GPU exposes two devices, and PyTorch uses device 0 unless told otherwise. Check what ROCm sees:

```bash
rocminfo | grep -E "Marketing Name|gfx"
```

Then select the one you want for the whole pipeline:

```bash
uv run translate DIR --gpu-index 0     # or 1
```

`--gpu-index` sets `HIP_VISIBLE_DEVICES` before PyTorch starts, so inside each script the chosen card is device 0. Each script logs the name of the GPU it picked; if it names the integrated GPU, try the other index.

## GPUs ROCm does not list officially

Some RDNA3 laptop and desktop GPUs, for example the `gfx1102` part used in the Radeon RX 7700S, are not on ROCm's official support list but run correctly when presented as a nearby supported architecture. If PyTorch reports no GPU, or a kernel fails with `HIP error: invalid device function`, tell ROCm to treat the GPU as `gfx1100`:

```bash
uv run translate DIR --hsa-override 11.0.0
```

This sets `HSA_OVERRIDE_GFX_VERSION=11.0.0`. It is a workaround: confirm your architecture with `rocminfo`, and drop the flag if your GPU is officially supported.

## Memory

An 8 GB GPU runs one of these models at a time but not several. The pipeline runs engines in separate processes, one after another, so each model has the GPU to itself. Approximate half-precision footprints (parameters times two bytes, so rough):

| Model | Approximate GPU memory |
|---|---|
| Whisper large-v3 | about 3 GB |
| Qwen3-ASR 1.7B | about 4 GB |
| Granite Speech 2B | about 5 GB |
| Kyutai STT 2.6B | about 5 GB |
| Fusion model Granite 4.0 micro (default) | about 6 GB |
| Fusion model Qwen3-1.7B (`--judge qwen`) | about 3.4 GB |
| Fusion model Qwen3-4B | about 8 GB (too large for 8 GB) |

If a model runs out of memory the script clears the cache, retries once, and then continues on the CPU automatically. To avoid slow CPU runs, choose a smaller model: `--model-id Qwen/Qwen3-ASR-0.6B`, `--model-id openai/whisper-large-v3-turbo`, or `--judge qwen`.

## Environment variables

| Variable | Set by | Effect |
|---|---|---|
| `HIP_VISIBLE_DEVICES` | `--gpu-index` | Which GPU PyTorch sees |
| `HSA_OVERRIDE_GFX_VERSION` | `--hsa-override` | Present the GPU as another architecture |
| `ROCR_VISIBLE_DEVICES`, `GGML_VK_VISIBLE_DEVICES` | you | Change which GPUs whisper.cpp sees; the shell script warns when they are set |

## Watching the GPU

In another terminal while a run is going:

```bash
watch -n 1 rocm-smi
```

(`amd-smi` on newer ROCm installs.) You should see GPU utilisation and memory use rise while a PyTorch engine is running, and drop to nothing during the Parakeet engine.

## Forcing the CPU

```bash
uv run translate DIR --device cpu
```

forces the CPU for every PyTorch ASR engine and the fusion model. The separate Bash workflow has its own `--no-gpu` option.
