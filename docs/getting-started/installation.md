# Installation

This guide installs the Python `translate` application. The original whisper.cpp shell script is a separate optional program; it does not need to be installed to use the eight default Python ASR engines. See [The whisper.cpp shell script](../guide/shell-script.md) if that is the workflow you want.

## Requirements

| Requirement | Required? | Purpose |
|---|---|---|
| Linux x86-64 | Supported target of the pinned environment | The dependency set is configured for Linux and PyTorch ROCm wheels |
| Python 3.12 | Installed/managed by uv | Runtime for the Python pipeline |
| `uv` | Yes | Creates the virtual environment and installs the lockfile |
| `ffmpeg` | Yes | Extracts audio streams and optionally remuxes MKV to MP4 |
| AMD GPU with compatible ROCm driver | Optional | Accelerates PyTorch engines and the fusion judge |
| Internet access on first use | Usually | Downloads model weights and tokenizer/processor files |
| Disk space | Yes | Python packages, model caches and extracted WAV files |

The pipeline runs on CPU when no supported GPU is available. Parakeet is CPU-only in this implementation. For AMD GPU permissions, the `amdgpu` driver and access to the `render` and `video` groups are typically required. See [AMD GPU and ROCm](../hardware/rocm.md).

## Install ffmpeg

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

Follow the [official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/). On Linux, the installer is:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Start a new shell if necessary so `uv` is on your `PATH`.

## Clone and synchronize the project

```bash
git clone https://github.com/mrhunsaker/whisper-obs-pipeline.git
cd whisper-obs-pipeline
uv sync
```

`uv sync` creates the project environment and resolves the dependencies declared in `pyproject.toml`; it refreshes `uv.lock` when the declared constraints change. After a lock refresh is committed, `uv sync --locked` can be used for a strict reproducible install. The project uses a ROCm-specific PyTorch package index for `torch`, `torchaudio` and `pytorch-triton-rocm`; installing a generic PyPI build can silently remove AMD GPU support.

The shared Transformers engines require Transformers 5.17.0 or later, alongside Accelerate, librosa and the ONNX ASR runtime. Qwen ASR is intentionally not installed because its `qwen-asr` package pins Transformers to 4.57.6; the legacy wrapper remains in the repository but is not part of `translate`. Do not independently replace the ROCm PyTorch packages.

Two additional engines use optional toolkit dependencies. Install SeACo-Paraformer with `uv sync --extra seaco`; install Canary-Qwen with `uv sync --extra canary-qwen`. Canary-Qwen's NeMo Speech backend requires PyTorch 2.7 or later and is documented for NVIDIA GPUs; AMD ROCm support is not established. SeACo is Mandarin-only. Neither optional backend is included in the default engine run.

## Verify the PyTorch / ROCm installation

Run:

```bash
uv run scripts/check_rocm.py
```

A correct installation ends with:

```text
OK: ROCm torch + torchaudio, no CUDA packages.
```

If the script reports that PyTorch is not a ROCm build, follow [When torch comes from PyPI](../hardware/rocm.md#when-torch-comes-from-pypi). The application can still run on CPU, but it will not use the AMD GPU.

## Run the hardware-independent smoke test

```bash
uv run python tests/smoke-test-python.py
```

The test uses synthetic media and stub engines. It checks orchestration, output layout, merging, comparison and fusion without downloading ASR models or requiring a GPU.

## First model run

From the repository root:

```bash
uv run translate ~/Videos/recordings --dry-run
uv run translate ~/Videos/recordings
```

The first inference for each checkpoint downloads its model files into the Hugging Face cache (normally `~/.cache/huggingface`). The defaults are public checkpoints and do not require a Hugging Face access token. The first run can therefore take substantial time and disk space. Later runs reuse the cache.

To change the cache location, set `HF_HOME`. To run offline after all required checkpoints have been cached, set `HF_HUB_OFFLINE=1`. See [Configuration and environment](../reference/configuration.md).

## Optional: original whisper.cpp shell pipeline

The standalone Bash workflow requires a built whisper.cpp checkout and its `whisper-cli` executable. It is independent of the Python `translate` command. Follow [Building whisper.cpp](whisper-cpp.md) and [The whisper.cpp shell script](../guide/shell-script.md) only if you intend to use that workflow.

## Update the project

```bash
git pull
uv sync
uv run scripts/check_rocm.py
```

If the lockfile changes, `uv sync` updates the environment to match it. Re-run the ROCm check after synchronization.
