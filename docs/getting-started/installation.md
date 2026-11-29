# Installation

This page installs the Python pipeline. If you only want the original whisper.cpp shell script, you need just whisper.cpp, ffmpeg and Python 3; see [The whisper.cpp shell script](../guide/shell-script.md).

## Requirements

| Requirement | Why | Notes |
|---|---|---|
| Linux (x86-64) | The dependency pins in `pyproject.toml` target Linux, where the ROCm builds of PyTorch exist | |
| An AMD GPU with ROCm support | Fast inference for the PyTorch engines | Optional. Everything also runs on the CPU, only slower |
| [uv](https://docs.astral.sh/uv/) | Creates the Python 3.12 environment and installs the pinned packages | Installs Python itself if needed |
| `ffmpeg` | Splits audio tracks and remuxes MKV to MP4 | A build with H.264 decoding is only needed to *play* video, not for this pipeline |
| [whisper.cpp](whisper-cpp.md), built | The `whispercpp` engine | Optional. Without `--whisper-home` that engine is skipped |
| Disk space | Model downloads and split audio | Several GB per model on first use; about 115 MB per hour per track of WAV audio |
| Internet, once per model | Models download from Hugging Face on first use | After that everything works offline |

The GPU driver side: you need the `amdgpu` kernel driver and permission to use the GPU (your user in the `render` and `video` groups). The PyTorch ROCm wheels bring their own ROCm user-space libraries, so a full ROCm SDK install is only needed if you also build whisper.cpp for the GPU. Details are in [AMD GPU and ROCm](../hardware/rocm.md).

## Install ffmpeg

=== "Debian / Ubuntu"

    ```bash
    sudo apt install ffmpeg
    ```

=== "Fedora"

    ```bash
    # Use a full ffmpeg build (typically from RPM Fusion) if you also want to play H.264 video.
    sudo dnf install ffmpeg
    ```

=== "Arch"

    ```bash
    sudo pacman -S ffmpeg
    ```

Check it:

```bash
ffmpeg -version | head -1
```

## Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new shell afterwards so `uv` is on your path, or follow the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/) for other methods.

## Get the code and the environment

```bash
git clone https://github.com/mrhunsaker/whisper-obs-pipeline.git
cd whisper-obs-pipeline
uv sync
```

`uv sync` creates `.venv` with Python 3.12 and installs the pinned packages. The important pins, from `pyproject.toml`:

| Package | Pin | Reason |
|---|---|---|
| `torch`, `torchaudio` | from the `pytorch-rocm` index (`rocm6.3`) | ROCm builds. Anything installed from PyPI would be a CUDA or CPU build |
| `pytorch-triton-rocm` | from the same index | torch's ROCm-only dependency |
| `transformers` | `==4.57.6` | The version the engines are written against |
| `accelerate` | `==1.12.0` | Pairs with the transformers pin |
| `qwen-asr` | `>=0.0.6` | The Qwen3-ASR runtime |
| `onnx-asr[cpu,hub]` | `>=0.9.0` | Runs Parakeet without PyTorch |
| `rapidfuzz`, `soundfile`, `numpy` | minimums | Alignment, WAV reading, arrays |

## Verify the GPU build

This is the most important check. It confirms that `uv` really installed ROCm builds and not CUDA or CPU ones:

```bash
uv run scripts/check_rocm.py
```

A good result ends with:

```text
OK: ROCm torch + torchaudio, no CUDA packages.
```

If it reports a problem (for example `torch is not a ROCm build`), see [AMD GPU and ROCm](../hardware/rocm.md#when-torch-comes-from-pypi). Do not skip this: a wrong build still runs, silently, on the CPU.

## Build whisper.cpp (optional)

Only the `whispercpp` engine needs it. See [Building whisper.cpp](whisper-cpp.md), then pass its location with `--whisper-home` or set the `WHISPER_HOME` environment variable.

## Check the whole install

The project's own test needs no GPU and no downloads. It builds a synthetic OBS-style recording and runs every stage with stub engines:

```bash
uv run python tests/smoke-test-python.py
```

You should see a list of `ok` lines and `all checks passed` at the end.

## First-run downloads

The first time an engine runs, its model is downloaded into the Hugging Face cache (`~/.cache/huggingface` unless you set `HF_HOME`). Nothing in this project requires an account or token: all the default models are openly downloadable. See [Configuration and environment](../reference/configuration.md) for cache and offline options.

## Updating

```bash
git pull
uv sync
uv run scripts/check_rocm.py
```
