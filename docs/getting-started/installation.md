# Installation

This guide installs the Python `translate` application. The original whisper.cpp shell script is a separate optional program; it does not need to be installed to use the eight default Python ASR engines. See [The whisper.cpp shell script](../guide/shell-script.md) if that is the workflow you want.

## Requirements

| Requirement | Required? | Purpose |
|---|---|---|
| Linux x86-64 | Supported target of the configured environment | Python ASR pipeline and accelerator wheels |
| Python 3.12 or later | Yes | Runtime for the Python pipeline and current NeMo Speech |
| `uv` | Yes | Creates the virtual environment and resolves dependencies |
| `ffmpeg` | Yes | Extracts audio streams and optionally remuxes MKV to MP4 |
| AMD GPU with compatible ROCm driver | Optional | Accelerates PyTorch engines when the ROCm extra is installed |
| NVIDIA GPU with compatible CUDA driver | Optional | Accelerates PyTorch engines with standard PyPI PyTorch wheels |
| Internet access on first use | Usually | Downloads model weights and tokenizer/processor files |
| Disk space | Yes | Python packages, model caches and extracted WAV files |

Parakeet is CPU-only in this implementation. The default PyTorch distribution comes from PyPI; choose the `cpu` extra for CPU-only wheels or `rocm` for AMD ROCm wheels. For AMD GPU permissions, the `amdgpu` driver and access to the `render` and `video` groups are typically required. See [AMD GPU and ROCm](../hardware/rocm.md).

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

Default PyPI PyTorch installation (NVIDIA CUDA where available, CPU fallback):

```bash
git clone https://github.com/mrhunsaker/whisper-obs-pipeline.git
cd whisper-obs-pipeline
uv sync
```

Choose an explicit accelerator build when needed:

```bash
uv sync --extra cpu    # CPU-only PyTorch wheels
uv sync --extra rocm   # AMD ROCm 6.3 PyTorch wheels
```

The `cpu` and `rocm` extras are mutually exclusive. Do not combine them. The `canary-qwen` extra is also mutually exclusive with both `cpu` and `rocm`: NeMo Speech brings a CUDA-specific PyTorch index that cannot be resolved alongside either explicit accelerator wheel index. The project keeps PyTorch and torchaudio as shared dependencies so model/toolkit extras can reuse the same installation; the selected extra changes only the wheel source. The base install uses PyPI. The ROCm extra adds `pytorch-triton-rocm` from the ROCm index.

The shared Transformers engines require Transformers 5.17.0 or later, alongside Accelerate, librosa and the ONNX ASR runtime. Their minimums are lower-bounded rather than exactly pinned so newer compatible releases can resolve. NumPy is allowed across the supported 1.x and 2.x series (`>=1.26,<3`). Qwen ASR is intentionally not installed because its `qwen-asr` package pins Transformers to 4.57.6; the legacy wrapper remains in the repository but is not part of `translate`.

Toolkit engines are opt-in extras. SeACo can be combined with CPU, NVIDIA/PyPI or ROCm installations. Canary-Qwen must use the default PyPI PyTorch source; do not combine it with either explicit `cpu` or `rocm` extra:

- `uv sync --extra seaco`: SeACo-Paraformer through FunASR (Mandarin-only).
- `uv sync --extra canary-qwen`: Canary-Qwen through NVIDIA NeMo SpeechLM2 (PyTorch 2.7+; NVIDIA GPU recommended, CPU inference possible but slow, AMD not validated).

For example, an AMD install with SeACo is `uv sync --extra rocm --extra seaco`; install Canary-Qwen with `uv sync --extra canary-qwen` (optionally also `--extra seaco`) using the default PyPI PyTorch source. For an explicit CPU-only install, omit `--extra canary-qwen`. NeMo Speech's upstream requirements specify Python 3.12+ and PyTorch 2.7+; selecting Canary-Qwen raises the resolved PyTorch version to satisfy that minimum.

## Verify the PyTorch / ROCm installation

Only run this check after installing the `rocm` extra:

```bash
uv run scripts/check_rocm.py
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
```

If the lockfile changes, `uv sync` updates the environment to match it. Re-run `uv run scripts/check_rocm.py` only when using the `rocm` extra.
