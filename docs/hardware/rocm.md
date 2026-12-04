# AMD GPU and ROCm

This project can use an AMD GPU through a ROCm-enabled PyTorch installation. CPU and NVIDIA installations remain available; ROCm is no longer a mandatory project dependency.

## What uses the GPU

| Engine | GPU? | How |
|---|---|---|
| `whisper`, `granite`, `granite41`, `kyutai`, `qwen`, `qwen06`, `distil` | Yes | PyTorch ROCm build; Qwen uses BF16 + SDPA |
| The fusion model (Qwen3 / Granite) | Yes | PyTorch ROCm build |
| `parakeet`, `moonshine`, `sensevoice` | No | CPU-only ONNX runtimes; sherpa-onnx handles Moonshine and SenseVoice |

PyTorch exposes ROCm GPUs through its `cuda` API, so the logs say `cuda` even on an AMD card. The log line `GPU: <name> (ROCm/HIP <version>)` confirms that a ROCm build found your GPU.

## Prerequisites

- Linux x86-64 and a compatible ROCm 6.3 driver/runtime.
- The `amdgpu` kernel driver loaded (standard on current Linux distributions).
- Your user in the `render` and `video` groups, then log out and in again:

  ```bash
  sudo usermod -aG render,video "$USER"
  ```
- The ROCm PyTorch wheels bring their own ROCm user-space libraries. A full ROCm SDK is needed only to build whisper.cpp with HIP.

See the AMD ROCm documentation for which GPUs and distributions are officially supported.

## Install and verify

Install the ROCm-specific dependencies:

```bash
uv sync --extra rocm
uv run --extra rocm scripts/check_rocm.py
```

**Important:** uv syncs the project environment for each `uv run`. Keep `--extra rocm` on every `uv run` command in this environment (including `translate`), or use `--no-sync` after syncing. Omitting the extra causes uv to remove the ROCm packages and install the default PyPI PyTorch wheels.

The `rocm` extra selects PyTorch, torchaudio, and `pytorch-triton-rocm` from the ROCm 6.3 index. The Triton package is required for ROCm workloads that use Triton kernels; it must come from the ROCm index, not generic PyPI. The extra is mutually exclusive with the `cpu` extra. The default installation uses PyPI PyTorch; use `uv sync --extra cpu` for CPU-only wheels.

The check prints the torch version, whether it is a HIP build, whether a GPU is usable, each device's name and memory, and runs a small matrix multiplication on the GPU. It also lists any NVIDIA/CUDA packages that ended up installed. Its Triton dependency is constrained to `>=3.3,<3.6`, matching the known-compatible range in the prior ROCm configuration. It exits 1 and explains the problem if:

- `torch` or `torchaudio` has no `+rocm` tag (it came from PyPI),
- torch was built against CUDA,
- ROCm torch is installed but sees no GPU,
- any `nvidia-*` package or `triton` is installed.

## ROCm wheel source

The accelerator-specific package sources are declared in `pyproject.toml` and selected only by `uv sync --extra rocm`:

```toml
[project.optional-dependencies]
rocm = [
    "torch>=2.6.0",
    "torchaudio>=2.6.0",
    "pytorch-triton-rocm>=3.3,<3.6",
]

[tool.uv.sources]
torch = [{ index = "pytorch-rocm", extra = "rocm" }]
torchaudio = [{ index = "pytorch-rocm", extra = "rocm" }]
pytorch-triton-rocm = { index = "pytorch-rocm", extra = "rocm" }
```

Then resolve and verify:

```bash
uv lock --extra rocm
uv sync --extra rocm
uv run --extra rocm scripts/check_rocm.py
```

The configured index is ROCm 6.3. Change it only when your installed ROCm driver and the corresponding PyTorch wheel index support the same release.

## Choosing the discrete GPU

A laptop with both an integrated and a discrete GPU exposes two devices, and PyTorch uses device 0 unless told otherwise. Check what ROCm sees:

```bash
rocminfo | grep -E "Marketing Name|gfx"
```

Then select the one you want for the whole pipeline:

```bash
uv run --extra rocm translate DIR --gpu-index 0     # or 1
```

`--gpu-index` sets `HIP_VISIBLE_DEVICES` before PyTorch starts, so inside each script the chosen card is device 0. Each script logs the name of the GPU it picked; if it names the integrated GPU, try the other index.

## GPUs ROCm does not list officially

Some RDNA3 laptop and desktop GPUs, for example the `gfx1102` part used by the Radeon RX 7700S, are not on ROCm's official support list but run correctly when presented as a nearby supported architecture. If PyTorch reports no GPU, or a kernel fails with `HIP error: invalid device function`, tell ROCm to treat the GPU as `gfx1100`:

```bash
uv run --extra rocm translate DIR --hsa-override 11.0.0
```

This sets `HSA_OVERRIDE_GFX_VERSION=11.0.0`. It is a workaround: confirm your architecture with `rocminfo`, and drop the flag if your GPU is officially supported.

## Memory

An 8 GB GPU runs one model at a time, not several. The figures below are rough parameter-based estimates, not measured peak VRAM. Qwen3-ASR 0.6B has about 1.2 GB of BF16 weights (the published checkpoint is about 1.56 GB on disk), but activations, processor buffers and framework allocations increase peak use. Moonshine and SenseVoice are CPU-only and do not consume VRAM; their int8 ONNX model files are approximately 288 MB and 239 MB respectively, excluding small tokenizer/runtime overhead. It is a more plausible 8 GB candidate than Qwen3-ASR 1.7B, but actual RX 7700S peak VRAM and inference remain unvalidated. Models in [Future ASR candidates](../guide/future-engines.md) exceed the current 8 GB target. The pipeline runs engines in separate processes, one after another, so each model has the GPU to itself. Approximate half-precision weight footprints (parameters times two bytes, so rough; not measured peak VRAM):

| Model | Approximate GPU memory |
|---|---|
| Whisper large-v3 | about 3 GB |
| Qwen3-ASR 1.7B | about 3.4 GB |
| Qwen3-ASR 0.6B | about 1.2 GB (published checkpoint about 1.56 GB on disk) |
| Granite Speech 2B | about 5 GB |
| Kyutai STT 2.6B | about 5 GB |
| Fusion model Granite 4.0 micro (default) | about 6 GB |
| Fusion model Qwen3-1.7B (`--judge qwen`) | about 3.4 GB |
| Fusion model Qwen3-4B | about 8 GB (too large for 8 GB) |

If a model runs out of memory the script clears the cache, retries once, and then continues on the CPU automatically. To avoid slow CPU runs, choose a smaller model: `--model-id openai/whisper-large-v3-turbo`, or `--judge qwen`.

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

(`amd-smi` on newer ROCm installs.) You should see GPU utilisation and memory use rise while a PyTorch ASR engine is running, and drop to nothing during the Parakeet engine.

## Forcing the CPU

```bash
uv run --extra rocm translate DIR --device cpu
```

forces the CPU for every PyTorch ASR engine and the fusion model. The separate Bash workflow has its own `--no-gpu` option.
