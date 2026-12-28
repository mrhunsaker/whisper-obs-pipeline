# whisper-obs-pipeline

[![CI](https://github.com/mrhunsaker/whisper-obs-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/mrhunsaker/whisper-obs-pipeline/actions/workflows/ci.yml)
[![Docs build](https://github.com/mrhunsaker/whisper-obs-pipeline/actions/workflows/docs.yml/badge.svg)](https://github.com/mrhunsaker/whisper-obs-pipeline/actions/workflows/docs.yml)
[![Documentation](https://img.shields.io/badge/docs-Zensical-blue)](https://mrhunsaker.github.io/whisper-obs-pipeline/)

[![License](https://img.shields.io/github/license/mrhunsaker/whisper-obs-pipeline)](LICENSE)
![GitHub top language](https://img.shields.io/github/languages/top/mrhunsaker/whisper-obs-pipeline)
[![Last commit](https://img.shields.io/github/last-commit/mrhunsaker/whisper-obs-pipeline)](https://github.com/mrhunsaker/whisper-obs-pipeline/commits/main)
[![Contributors](https://img.shields.io/github/contributors/mrhunsaker/whisper-obs-pipeline)](https://github.com/mrhunsaker/whisper-obs-pipeline/graphs/contributors)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

A local transcription pipeline for software demonstrations recorded with a microphone and a screen reader (such as NVDA) on separate OBS audio streams. It transcribes each source independently, compares seven default speech-recognition engines, with optional Distil-Whisper, Qwen3-ASR 0.6B, Moonshine and SenseVoice, and combines their readings into one time-ordered labelled transcript and SRT caption file.

```text
[MRH] Okay, I'm opening the worksheet now.
[NVDA] Heading level one, Beginning Worksheet.
[NVDA] Link, Question one.
[MRH] Let me open the first question.
```

**Full documentation:** https://mrhunsaker.github.io/whisper-obs-pipeline/  
**[Third-party component license inventory](docs/reference/licenses.md):** models, Python dependencies, system tools, and redistribution notes.

## Quick start

Requirements: Windows 10/11 or Linux x86-64, Python 3.12+, [uv](https://docs.astral.sh/uv/), and ffmpeg. The default PyTorch distribution is installed from PyPI; it supports NVIDIA CUDA where available and CPU fallback. Choose `cpu` for CPU-only wheels or `rocm` for AMD ROCm on Linux. Native Windows supports NVIDIA CUDA and CPU; AMD ROCm is Linux-only, including supported WSL2 Linux environments.

```bash
git clone https://github.com/mrhunsaker/whisper-obs-pipeline.git
cd whisper-obs-pipeline
uv sync                         # PyPI PyTorch (NVIDIA CUDA / CPU fallback)
# OR: uv sync --extra cpu       # CPU-only PyTorch wheels
# OR: uv sync --extra rocm      # AMD ROCm 6.3 PyTorch wheels
uv run --extra rocm scripts/check_rocm.py # Linux ROCm verification
# Linux ROCm runs must retain the extra:
uv run --extra rocm translate ~/Videos/recordings --dry-run
uv run --extra rocm translate ~/Videos/recordings
# For default Windows / NVIDIA / CPU installs, omit --extra rocm and use a Windows folder path.
```

Model files are normally downloaded from Hugging Face the first time an engine is loaded and then reused from the local cache. For a fully prepared offline workflow, install the Python environment first, prefetch every engine and the fusion judge you intend to use, then run with `--offline`. Use the same `--model-cache PATH` on both commands to keep the cache on a chosen drive. Model prefetching does not install Python packages or FFmpeg; those must already be installed before disconnecting from the network. See [Offline model setup](docs/getting-started/offline-models.md), [Installation](docs/getting-started/installation.md), and [Configuration](docs/reference/configuration.md).

## Required recording layout

The recommended OBS audio streams are zero-based:

| Stream | Content | Used |
|---:|---|---|
| 0 | Full playback mix | No; never decoded |
| 1 | Microphone | Yes; labelled `MRH` |
| 2 | Screen reader / desktop audio | Yes; labelled `NVDA` |

This program does not diarize a mixed waveform. The two sources must already be isolated. Change the mapping with `--mic-track` and `--nvda-track`.

## Four processing stages

1. **Preprocess:** ffmpeg extracts the selected tracks as mono 16 kHz WAV files and can remux MKV to MP4 without re-encoding.
2. **Transcribe:** seven default ASR engines process the same WAVs by default, sequentially in separate subprocesses. Optional Distil-Whisper, Qwen3-ASR 0.6B, Moonshine and SenseVoice can be selected explicitly.
3. **Compare:** calculate WER/CER against reference text when supplied; otherwise measure inter-engine disagreement.
4. **Fuse:** first filter suspicious engine segments deterministically, then align and vote; use a constrained language model only when no strict majority exists, and run a second deterministic check on the fused result.

The fusion judge can only select one of the candidate strings produced by the ASR engines. It cannot write new transcript text. All disagreement regions and decisions are saved in an audit JSON file. If one track fails during fusion, a successfully fused companion track is retained as a partial final; `final/decisions.json` records `track_errors`, and the run still exits non-zero.

## Python ASR engines (seven default, four optional)

| Tag | Default checkpoint | Runtime | Device |
|---|---|---|---|
| `whisper` | `openai/whisper-large-v3` | Transformers + PyTorch | CUDA/ROCm GPU, CPU fallback |
| `granite` | `ibm-granite/granite-speech-5.0-2b` | Transformers | CUDA/ROCm GPU, CPU fallback |
| `nemotron` | `nvidia/nemotron-3.5-asr-streaming-0.6b` | Transformers 5.13+ | ROCm/CPU not model-tested |
| `qwen` | `Qwen/Qwen3-ASR-1.7B-hf` | Transformers 5.13+ (native) | PyTorch ROCm/HIP + BF16 + SDPA; target GPU run not yet validated |
| `qwen06` (optional) | `Qwen/Qwen3-ASR-0.6B-hf` | Transformers 5.13+ (native) | Same ROCm/HIP + BF16 + SDPA path; target GPU run not yet validated |
| `granite41` | `ibm-granite/granite-speech-4.1-2b` | Transformers | CUDA/ROCm GPU, CPU fallback |
| `parakeet` | `nemo-parakeet-tdt-0.6b-v2` | ONNX Runtime | CPU only |
| `kyutai` | `kyutai/stt-2.6b-en-trfs` | Transformers + PyTorch | CUDA/ROCm GPU, CPU fallback |
| `distil` (optional) | `distil-whisper/distil-large-v3` | Transformers + PyTorch | CUDA/ROCm GPU, CPU fallback |
| `moonshine` (optional) | `csukuangfj/sherpa-onnx-moonshine-base-en-int8` | sherpa-onnx / int8 ONNX | CPU only; English |
| `sensevoice` (optional) | `csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` | sherpa-onnx / int8 ONNX | CPU only; English, Chinese, Cantonese, Japanese, Korean |


**Retired engine:** Fun-ASR-Nano was removed after it produced repetitive fragments in the target workload. Its 800M multilingual Nano sibling is not a larger replacement; the upstream 7.7B model is marked non-open-source and is estimated at about 15.4 GB of BF16 weights before runtime overhead. See [future ASR candidates](docs/guide/future-engines.md) for the memory-planning notes.

## Model downloads, cache and offline runs

On your AMD-only Linux system, first install with `uv sync --extra rocm`. Keep `--extra rocm` on each `uv run` below so uv does not replace the ROCm wheels. The optional Moonshine and SenseVoice engines use sherpa-onnx CPU inference and do not use the ROCm GPU. Run these commands once while online:

```bash
uv run --extra rocm translate --download-models
uv run --extra rocm translate --download-models --engines all --judge qwen
```

The first command prefetches the seven default ASR engines plus the default Granite fusion judge. The second also includes optional Distil-Whisper, Qwen3-ASR 0.6B, Moonshine and SenseVoice, and caches Qwen3-1.7B for fusion; the `qwen` ASR engine is a separate checkpoint. To prefetch only compact Qwen ASR without a fusion judge, use `uv run --extra rocm translate --download-models --engines qwen06 --no-judge`. To prefetch only the two CPU-oriented models, use `uv run --extra rocm translate --download-models --engines moonshine,sensevoice --no-judge`. Their downloader fetches only the required int8 ONNX model files and tokens. The selected cache is then reused on later runs. To use a separate drive, pass the same cache path to both commands:

```bash
uv run --extra rocm translate --download-models --model-cache /data/wop-models
uv run --extra rocm translate ~/Videos/recordings --offline --model-cache /data/wop-models
```

On Windows PowerShell, replace the Linux path with a Windows path, for example `D:\ModelCache\whisper-obs-pipeline`. If you omit `--model-cache`, the standard Hugging Face cache under your user profile is used. `--offline` makes Hugging Face model loading fail rather than reaching the network when a required file is missing. It does not install dependencies; complete `uv sync` and install FFmpeg before going offline. For an AMD ROCm environment, prefix each command with `uv run --extra rocm` (or use `uv run --no-sync` after syncing the ROCm environment).

## Common commands

```bash
uv run --extra rocm translate --download-models                        # pre-download default ASR models + fusion judge
uv run --extra rocm translate DIR --offline                            # run using cached models only
uv run --extra rocm translate DIR --model-cache /data/wop-models       # choose a reusable model cache root
uv run --extra rocm translate DIR                         # all stages and seven default engines
uv run --extra rocm translate DIR --engines distil                     # optional Distil-Whisper only
uv run --extra rocm translate DIR --engines qwen06                    # optional compact Qwen3-ASR
uv run --extra rocm translate DIR --engines moonshine                 # optional CPU-only Moonshine
uv run --extra rocm translate DIR --engines sensevoice                 # optional CPU-only SenseVoice
uv run --extra rocm translate DIR --engines all                        # all eleven registered engines
uv run --extra rocm translate DIR --engines sensevoice,granite41,parakeet  # choose a subset
uv run --extra rocm translate DIR --skip-engines whisper               # omit one engine
uv run --extra rocm translate DIR --steps preprocess                   # split tracks only
uv run --extra rocm translate DIR --steps compare,fuse                 # analyze existing engine output
uv run --extra rocm translate DIR --steps fuse --judge qwen --force    # re-fuse with another judge
uv run --extra rocm translate DIR --steps fuse --no-llm --force        # voting only
uv run --extra rocm translate DIR --device cpu                         # force CPU inference
uv run --extra rocm translate DIR --mic-track 0 --nvda-track 1 --force # custom stream mapping
uv run --extra rocm translate DIR --prompt "NVDA, JAWS, ARIA"           # vocabulary hint
```

The main command accepts a folder and scans it non-recursively. `qwen` is a native Transformers ASR engine using `Qwen/Qwen3-ASR-1.7B-hf`; it does not install the legacy `qwen-asr` wrapper. `--judge qwen` remains a separate fusion-LLM selection and uses `Qwen/Qwen3-1.7B`, not the ASR checkpoint. Engine scripts also accept individual recordings. Supported formats are MKV, MP4, MOV, WEBM, M4A, MP3, AAC, FLAC, OGG and OPUS.

## Output layout

For `demo.mkv`:

```text
demo.mkv
demo.mp4                 optional playback remux
demo.final.txt           final labelled transcript
demo.final.srt           matching timed captions
demo/
  audio/mic.wav          16 kHz mono microphone
  audio/nvda.wav         16 kHz mono screen reader
  whisper/ granite/ granite41/ parakeet/ kyutai/ nemotron/ qwen/ [optional: distil/, qwen06/, moonshine/, sensevoice/]
                         per-engine JSON, merged TXT and SRT
  final/                 fused per-track JSON and decisions.json
  compare.md              human-readable comparison
  compare.json            machine-readable comparison
  excluded_lines.json     deterministic pre-fusion exclusions and post-fusion findings
```

See [Output files](docs/guide/outputs.md) and [File formats](docs/reference/formats.md).

## Fusion and limitations

The two tracks are fused separately. Words are normalized, aligned to a medoid transcript, and grouped into disagreement regions. Each engine votes once per region. A strict majority wins. If no reading has more than half of the votes, the default judge (`ibm-granite/granite-4.0-micro`) scores the candidate readings. If its best option is below `--min-conf`, plurality and the configured engine priority resolve the region.

A deterministic hallucination filter runs independently of the LLM judge. Before alignment and voting, it removes high-confidence artifacts from each engine's candidate segments. After fusion, it scans fused segments again and removes remaining matches. Both stages are recorded in `<recording>/excluded_lines.json`; a post-fusion finding adds a manual-review warning to the top of the final TXT. The SRT is not prefixed with that warning. The detector uses the repository-root `.dictionary` and runs even with `--no-llm`.

**Filtering criteria:** a segment is excluded when it contains (1) the same character at least 12 times consecutively; (2) the same token at least four times consecutively; (3) the same 2–6-token phrase at least three times consecutively; or (4) a dense dictionary echo with at least 8 distinct dictionary terms, at least 65% dictionary-token coverage, and either at least 18 tokens or at least 3 commas/semicolons. A single dictionary term in normal speech is not enough. Checks are per segment and are pattern-based, not semantic. Review the audit because genuine repetitive speech can occasionally match a rule.

**Warning policy:** pre-fusion-only exclusions are listed in `excluded_lines.json` but do not add a transcript warning. If post-fusion validation removes one or more segments, the final `.txt` starts with: `[HALLUCINATION FILTER WARNING: post-fusion validation found suspicious transcript line(s). Review excluded_lines.json before relying on this transcript.]` The warning is TXT-only; excluded segments are not included in final TXT/SRT or fused track JSON.

Fusion cannot detect errors shared by every engine or subtle semantic hallucinations that do not match deterministic patterns. Two engines produce ties on every disagreement; three or more independent engines are more useful. Final timestamps are inherited from the engine with the most segments, not from a forced aligner. Review important output against the source recording.

## Dictionary support

Put one vocabulary term per line in the repository-root `.dictionary` file. The default pipeline converts it to a comma-separated prompt for Whisper (`prompt_ids`), Distil-Whisper, Granite Speech (keyword list). Qwen 1.7B and 0.6B receive the terms as free-form vocabulary context; Parakeet, Kyutai, Nemotron, Moonshine and SenseVoice skip the dictionary. Use `--prompt "NVDA, JAWS, ARIA"` to override the file for one run. Whisper-family prompts are capped at 224 tokens; long dictionaries are truncated, so put the most important terms first. A prompt biases spelling; it does not guarantee recognition.

## GPU memory planning

Qwen3-ASR 0.6B is the compact optional Qwen engine (about 1.2 GB of BF16 weights; approximately 1.56 GB for the published checkpoint on disk). This is a weight-size estimate, not a measured peak-VRAM figure; activations and runtime buffers add overhead, and actual RX 7700S inference remains unvalidated. Microsoft VibeVoice-ASR-HF (16.7 GB BF16 weights alone) and Voxtral Mini 3B (about 9.5 GB GPU memory per its model card) are documented as future higher-memory candidates, not supported engines. See [Future ASR candidates](docs/guide/future-engines.md).

## AMD GPU and tests

PyTorch engines use NVIDIA CUDA when a compatible NVIDIA driver and CUDA-enabled PyTorch build are available, or AMD ROCm on Linux when installed with `uv sync --extra rocm`. Native Windows supports NVIDIA CUDA and CPU; AMD ROCm is not supported natively on Windows. Recognized GPU/runtime failures can trigger CPU fallback; `--no-cpu-fallback` disables it. Parakeet, Moonshine and SenseVoice are CPU-only. Verify a Linux ROCm install with `uv run --extra rocm scripts/check_rocm.py`. See [AMD GPU and ROCm](docs/hardware/rocm.md).

The smoke tests need no GPU, real model weights or whisper.cpp:

```bash
uv run python tests/smoke-test-python.py
bash tests/smoke-test.sh
```

They exercise orchestration and output behavior with synthetic media and stubs, not real model inference. See [Contributing and tests](docs/development/contributing.md).

## Documentation

- [Installation](docs/getting-started/installation.md) · [Quick start](docs/getting-started/quickstart.md)
- [Pipeline internals](docs/guide/pipeline.md) · [Codebase tour](docs/guide/codebase.md)
- [Model-by-model guide](docs/guide/engines.md) · [Future ASR candidates (VibeVoice and Voxtral)](docs/guide/future-engines.md) · [Fusion algorithm](docs/guide/fusion.md)
- [Comparison](docs/guide/comparing.md) · [Output files](docs/guide/outputs.md)
- [Configuration](docs/reference/configuration.md) · [Troubleshooting](docs/help/troubleshooting.md)

## License

See [LICENSE](LICENSE). Each model has its own license and usage conditions; check the relevant model card before redistributing weights or outputs.


## Complete offline preparation (all registered models)

For a reproducible offline setup that includes **all eleven registered ASR engines** and the Qwen3-1.7B fusion judge, run this while connected to the network:

```bash
uv run --extra rocm translate --download-models --engines all --judge qwen
```

Use the same engine and judge selection during inference:

```bash
uv run --extra rocm translate RECORDING_DIR --engines all --judge qwen --offline
```

For non-ROCm systems, omit `--extra rocm`. The seven-engine default download is intentionally smaller; without `--engines all` the optional Distil-Whisper, Qwen3-ASR 0.6B, Moonshine Base and SenseVoice Small checkpoints are not all prefetched. The fusion judge is a separate model selection: `--judge qwen` fetches Qwen3-1.7B for adjudication and is not the same checkpoint as the `qwen` ASR engine. To use the default Granite 4.0 micro judge instead, omit `--judge qwen` and use the same default selection at inference.

The downloader must finish successfully before disconnecting. It reports cached and failed assets and exits non-zero if a requested model cannot be fetched. Install and validate Python dependencies, FFmpeg and GPU drivers/runtimes separately; they are not model-cache contents. See the [offline setup guide](docs/getting-started/offline-models.md).

## Workflow overview

```mermaid
flowchart TD
  A[OBS recording] --> B[Preprocess isolated mic and NVDA tracks]
  B --> C[Run selected ASR engines]
  C --> D[Write per-engine transcript JSON]
  D --> E[Deterministic pre-fusion scan per engine segment]
  E --> F{Matches a filter criterion?}
  F -->|Yes| G[Exclude segment and audit it]
  F -->|No| H[Keep candidate segment]
  G --> I[Build filtered engine candidates]
  H --> I
  I --> J[Align candidates and vote on disagreements]
  J --> K{No strict majority or judge-all?}
  K -->|Yes, judge enabled| L[LLM scores existing candidate options]
  K -->|No| M[Use majority or plurality/priority]
  L --> N[Construct fused mic and NVDA tracks]
  M --> N
  N --> O[Deterministic post-fusion scan]
  O --> P{Any suspicious fused segments?}
  P -->|Yes| Q[Remove and audit; prepend warning to final TXT]
  P -->|No| R[Keep output; no warning]
  Q --> S[Write final TXT/SRT, decisions.json and excluded_lines.json]
  R --> S
```

The diagram describes the normal application path. Preprocessing, transcription, comparison and fusion can also be selected independently with `--steps`; see [How the pipeline works](docs/guide/pipeline.md) and [Fusing transcripts](docs/guide/fusion.md).
