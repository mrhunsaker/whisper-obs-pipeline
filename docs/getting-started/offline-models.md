# Offline model setup

This guide prepares the Python transcription pipeline to run without network access for model downloads. It covers model weights and their supporting tokenizer, configuration and processor files. It does not make Python package installation, FFmpeg installation, operating-system updates or the separate whisper.cpp workflow offline automatically.

## What is cached

The project uses the Hugging Face cache for Transformers models and supporting files. Parakeet is loaded through `onnx-asr`; Moonshine and SenseVoice use `sherpa-onnx` with quantized ONNX files fetched from Hugging Face. All three ONNX paths use the same Hugging Face cache root, and the `translate --download-models` command handles them.

The default prefetch includes:

- Seven default ASR engines: Whisper, Granite Speech 5.0, Granite Speech 4.1, Parakeet, Kyutai, Nemotron and native Qwen3-ASR.
- The default Granite 4.0 micro fusion judge.

Distil-Whisper, Qwen3-ASR 0.6B, Moonshine Base and SenseVoice Small are registered but optional. Use `--engines all` to include all four, or select an individual tag such as `--engines moonshine` or `--engines sensevoice`. The fusion judge is independent of the ASR engine selection and is included unless you request `--no-llm`.

## 1. Install the environment while online

Clone the repository, install FFmpeg and synchronize the Python environment before disconnecting:

```bash
git clone https://github.com/mrhunsaker/whisper-obs-pipeline.git
cd whisper-obs-pipeline
uv sync --extra rocm
```

Choose the appropriate PyTorch wheel source for your machine as described in [Installation](installation.md). For AMD ROCm on Linux, retain `--extra rocm` on subsequent `uv run` commands, or use `--no-sync` after the environment has been synchronized with that extra.

## 2. Prefetch the models you will use

For the standard seven-engine workflow and default fusion judge:

```bash
uv run --extra rocm translate --download-models
```

To include all optional engines, including the CPU-only Moonshine and SenseVoice models, and use Qwen3-1.7B as the fusion judge:

```bash
uv run --extra rocm translate --download-models --engines all --judge qwen

# Compact Qwen3-ASR 0.6B only, no fusion judge
uv run --extra rocm translate --download-models --engines qwen06 --no-judge

# CPU-only mobile-oriented models, no fusion judge
uv run --extra rocm translate --download-models --engines moonshine,sensevoice --no-judge
```

To fetch only a subset, including the compact Qwen variant when desired:

```bash
uv run --extra rocm translate --download-models --engines whisper,granite,parakeet,qwen,qwen06,moonshine,sensevoice --judge granite
```

If you will fuse by voting only, omit the judge:

```bash
uv run --extra rocm translate --download-models --no-llm
```

The downloader reports each model as cached or failed and returns a nonzero exit code if any requested asset could not be downloaded. Do not treat a partial download as a successful offline preparation.

## 3. Choose a persistent cache location (optional)

By default, the Hugging Face cache is under your user profile (typically `~/.cache/huggingface` on Linux). To use a larger or removable drive, supply `--model-cache` during both prefetch and inference:

```bash
uv run --extra rocm translate --download-models --model-cache /data/wop-models
uv run --extra rocm translate ~/Videos/recordings --offline --model-cache /data/wop-models
```

On Windows PowerShell:

```powershell
uv run translate --download-models --model-cache "D:\ModelCache\whisper-obs-pipeline"
uv run translate "$HOME\Videos\recordings" --offline --model-cache "D:\ModelCache\whisper-obs-pipeline"
```

The option sets `HF_HOME` to the chosen directory and `HF_HUB_CACHE` to its `hub` subdirectory. Use the exact same path for every command that needs those assets. If you move the cache, copy the complete directory tree, not isolated weight files.

## 4. Run with network access disabled

After prefetching succeeds, disconnect from the network and run:

```bash
uv run --extra rocm translate ~/Videos/recordings --offline
```

If you used a custom cache, include the same `--model-cache` path. If you selected a non-default engine set or judge during prefetch, select the same set at inference time:

```bash
uv run --extra rocm translate ~/Videos/recordings --engines all --judge qwen --offline
```

For a network-isolated execution where the Python environment is already installed, prevent `uv` from trying to synchronize packages:

```bash
uv run --no-sync translate ~/Videos/recordings --offline
```

For an AMD-only system, install and prefetch with `uv sync --extra rocm`, then keep `--extra rocm` on every `uv run` command. This prevents uv from replacing your ROCm PyTorch build with the default PyPI build. If the environment is already synchronized correctly, `uv run --no-sync` also preserves it.

```bash
uv run --extra rocm translate ~/Videos/recordings --offline
# or, after the environment is correctly synchronized:
uv run --no-sync translate ~/Videos/recordings --offline
```

The Qwen3-ASR 1.7B snapshot is included in the default prefetch. Qwen3-ASR 0.6B is optional; include it with `--engines qwen06` or `--engines all`. Each snapshot contains its model weights, processor, tokenizer and configuration files. At inference, both Qwen variants pass `local_files_only=True` when `--offline` is set. Moonshine and SenseVoice use `snapshot_download(local_files_only=True)` and require only their preselected int8 ONNX files and token tables; SenseVoice does not download the full-precision model. Its GPU path uses PyTorch ROCm/HIP with bfloat16 weights and PyTorch SDPA attention; it does not require FlashAttention or a CUDA-only extension. Actual RX 7700S inference still needs validation on the target machine.

Offline mode sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` before model subprocesses start. A missing model, tokenizer or processor file causes a load error; the application does not silently switch back to downloading.

## 5. Keep the prefetch and inference selections aligned

| Prefetch command | Inference requirement |
|---|---|
| `--engines default` (default) | Run the default seven ASR engines |
| `--engines all` | Run all eleven registered engines, including the four optional engines |
| `--engines whisper,granite,parakeet` | Run only the selected ASR engines |
| `--judge granite` (default) | Use `--judge granite` or the default judge |
| `--judge qwen` | Use `--judge qwen` |
| `--no-llm` | Also pass `--no-llm` during inference |

If the ASR models load but fusion fails offline, the fusion judge is likely missing. Prefetch the judge you intend to use or disable LLM adjudication on both commands.

## Scope and limitations

- Model prefetching does not cache Python wheels, FFmpeg binaries, GPU drivers, ROCm/CUDA runtimes or OS packages. Install and validate those separately while online.
- The separate whisper.cpp shell workflow has its own model files and configuration; `translate --download-models` does not prefetch whisper.cpp GGML models.
- A model's license and usage conditions remain those stated by its publisher. Downloading a checkpoint does not change those terms. See the [third-party component license inventory](../reference/licenses.md) for the current model-by-model license list.
- The cache can be large. Check available disk space before prefetching all engines and a fusion judge.

See [Configuration and environment](../reference/configuration.md#model-cache-and-offline-operation) for cache variables and [Troubleshooting](../help/troubleshooting.md#model-cache-and-offline-mode) for common offline errors.
