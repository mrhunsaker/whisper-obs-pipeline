# Installation

This guide installs the Python `translate` application. The original whisper.cpp shell script is a separate optional program; it does not need to be installed to use the seven default Python ASR engines. See [The whisper.cpp shell script](../guide/shell-script.md) if that is the workflow you want.

## Requirements

| Requirement | Required? | Purpose |
|---|---|---|
| Windows 10/11 or Linux x86-64 | Supported for the Python pipeline | Python ASR pipeline and accelerator wheels |
| Python 3.12 or later | Yes | Runtime for the Python pipeline and current ASR engines |
| `uv` | Yes | Creates the virtual environment and resolves dependencies |
| `ffmpeg` | Yes | Extracts audio streams and optionally remuxes MKV to MP4 |
| AMD GPU with compatible ROCm driver | Optional, Linux only | Accelerates PyTorch engines when the ROCm extra is installed |
| NVIDIA GPU with compatible CUDA driver | Optional | Accelerates PyTorch engines with standard PyPI PyTorch wheels |
| Internet access on first use | Usually | Downloads model weights and tokenizer/processor files |
| Disk space | Yes | Python packages, model caches and extracted WAV files |

The Python `translate` application supports Windows 10/11 and Linux. The standalone whisper.cpp Bash script and its shell smoke test are Linux/WSL workflows, not native PowerShell commands. Parakeet is CPU-only in this implementation. The default PyTorch distribution comes from PyPI and can use NVIDIA CUDA where a compatible Windows/Linux build and driver are present; choose the `cpu` extra for CPU-only wheels or `rocm` for AMD ROCm on Linux. Native Windows AMD ROCm is not supported by this project. For AMD GPU permissions on Linux, the `amdgpu` driver and access to the `render` and `video` groups are typically required. See [AMD GPU and ROCm](../hardware/rocm.md).

## Install ffmpeg

=== "Windows 10/11 (PowerShell)"

    Install FFmpeg with WinGet:

    ```powershell
    winget install --id Gyan.FFmpeg.Shared --exact
    ```

    Open a new terminal and verify `ffmpeg -version` works.

=== "Debian / Ubuntu"

    ```bash
    sudo apt update
    sudo apt install ffmpeg
    ```

=== "Fedora"

    ```bash
    sudo dnf install ffmpeg
    ```

=== "Arch"

    ```bash
    sudo pacman -S ffmpeg
    ```

Verify:

```bash
ffmpeg -version | head -1
```

## Install uv

Follow the [official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/). On Windows PowerShell, use:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

On Linux, use `curl -LsSf https://astral.sh/uv/install.sh | sh`. Start a new terminal if necessary so `uv` is on your `PATH`.

## Clone and synchronize the project

Default PyPI PyTorch installation (NVIDIA CUDA where available, CPU fallback):

```bash
git clone https://github.com/mrhunsaker/whisper-obs-pipeline.git
cd whisper-obs-pipeline
uv sync
```

Choose an explicit accelerator build when needed (the ROCm option is Linux-only):

```bash
uv sync --extra cpu    # CPU-only PyTorch wheels
uv sync --extra rocm   # AMD ROCm 6.3 PyTorch wheels
```

The `cpu` and `rocm` extras are mutually exclusive. Do not combine them. The project keeps PyTorch and torchaudio as shared dependencies; the selected extra changes only the wheel source. The base install uses PyPI. The ROCm extra also installs `pytorch-triton-rocm` from the same ROCm index, which supplies the Triton compiler/runtime build compatible with ROCm PyTorch.

**Windows users:** use the default `uv sync` for NVIDIA CUDA/CPU support, or `uv sync --extra cpu` for CPU-only wheels. If you choose the `cpu` extra, also pass `--extra cpu` to later `uv run` commands (for example, `uv run --extra cpu translate "$HOME\Videos\recordings"`). Do not select the `rocm` extra on native Windows.

**Important for ROCm users:** uv syncs the project environment for each `uv run`. Pass `--extra rocm` to every `uv run` command, not just the initial `uv sync`; otherwise uv removes the ROCm wheels and restores the default PyPI PyTorch packages. Alternatively, use `uv run --no-sync` after a successful ROCm sync.

The shared Transformers engines require Transformers 5.17.0 or later, alongside Accelerate, librosa and the ONNX ASR runtime. Their minimums are lower-bounded rather than exactly pinned so newer compatible releases can resolve. NumPy is allowed across the supported 1.x and 2.x series (`>=1.26,<3`). Qwen3-ASR 1.7B and 0.6B use the same native Transformers adapter (supported upstream from 5.13.0); no `qwen-asr` wrapper dependency is installed. The 0.6B checkpoint is optional (`--engines qwen06`) and uses the same ROCm/HIP, BF16 and SDPA path. Optional `moonshine` and `sensevoice` engines use sherpa-onnx CPU inference with int8 ONNX checkpoints; they do not use ROCm.

Keep `pytorch-triton-rocm` on the ROCm index; do not replace it with the generic PyPI `triton` package.

## Verify the PyTorch / ROCm installation

Only run this check after installing the `rocm` extra:

```bash
uv run --extra rocm scripts/check_rocm.py
```

A correct installation ends with:

```text
OK: ROCm torch + torchaudio, no CUDA packages.
```

For CPU or NVIDIA installations, this ROCm-specific check is not applicable.

## Run the hardware-independent smoke test

```bash
uv run python tests/smoke-test-python.py
```

The test uses synthetic media and stub engines. It checks orchestration, output layout, merging, comparison and fusion without downloading ASR models or requiring a GPU.

## First model run

From the repository root, for a default PyPI install:

```bash
uv run translate ~/Videos/recordings --dry-run
uv run translate ~/Videos/recordings
```

For a ROCm install on Linux, retain the extra:

```bash
uv run --extra rocm translate ~/Videos/recordings --dry-run
uv run --extra rocm translate ~/Videos/recordings
```

For a Windows install, use a PowerShell path such as `$HOME\Videos\recordings` with the default `uv run translate` command.

The first inference for each checkpoint downloads model weights and supporting configuration/tokenizer/processor files into the Hugging Face cache (normally `~/.cache/huggingface` on Linux, or the Hugging Face cache under your Windows user profile). The default checkpoints are public and do not require a Hugging Face access token. Initial downloads can take substantial time and disk space.

For a planned offline deployment, complete dependency installation and install FFmpeg before disconnecting. Then pre-download all the models you intend to use:

```bash
uv run translate --download-models
```

That fetches the seven default ASR models and the default Granite fusion judge. To include all four optional models (Distil-Whisper, Qwen3-ASR 0.6B, Moonshine and SenseVoice), and use Qwen3-1.7B as the separate fusion judge:

```bash
uv run translate --download-models --engines all --judge qwen

# Compact Qwen ASR only, without downloading a fusion judge
uv run translate --download-models --engines qwen06 --no-judge

# CPU-only mobile/edge models only, no fusion judge
uv run translate --download-models --engines moonshine,sensevoice --no-judge
```

To put the cache on a secondary drive, use `--model-cache PATH` on the download command and every later inference command. For example:

```bash
uv run translate --download-models --model-cache /data/wop-models
uv run translate ~/Videos/recordings --offline --model-cache /data/wop-models
```

On Windows, use a Windows path such as `D:\ModelCache\whisper-obs-pipeline`. Once prefetching succeeds, `--offline` prevents Hugging Face Hub and Transformers from accessing the network. If a selected model or its supporting files are missing, loading fails instead of downloading them. This offline guarantee applies to model loading; `uv sync`, package installation, FFmpeg installation and OS-level dependencies must already be complete. See [Offline model setup](offline-models.md) and [Configuration and environment](../reference/configuration.md).

## Optional: original whisper.cpp shell pipeline

The standalone Bash workflow requires a built whisper.cpp checkout and its `whisper-cli` executable. It is independent of the Python `translate` command. Follow [Building whisper.cpp](whisper-cpp.md) and [The whisper.cpp shell script](../guide/shell-script.md) only if you intend to use that workflow.

## Update the project

```bash
git pull
uv sync
```

If the lockfile changes, `uv sync` updates the environment to match it. Re-run `uv run --extra rocm scripts/check_rocm.py` only when using the `rocm` extra.
