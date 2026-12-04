# Codebase tour: what every component does

This page explains the implementation as it exists in the repository. It is intended for readers who want to operate the program, inspect its outputs, modify it, or add another recognizer. The source files remain the definitive reference when behavior changes.

## Execution model

The main entry point is `run_all.py`, exposed as the `translate` command by `pyproject.toml`. It does not load all speech models into one Python process. Instead, it constructs a command for each engine and launches that engine script as a subprocess. This isolates dependency/runtime failures and allows GPU memory to be released between models.

The data flow is:

```mermaid
flowchart TD
  A[Recording file] --> B[preprocess.py and ffmpeg]
  B --> C[16 kHz mic.wav and nvda.wav]
  C --> D[Selected engine subprocesses, sequentially]
  D --> E[Per-engine transcript JSON]
  E --> F[compare_models.py]
  F --> G[Comparison reports]
  G --> H[fuse_transcripts.py]
  H --> I[Final TXT/SRT and decisions.json]
```

### Runtime and backend boundaries

```mermaid
flowchart LR
  A[run_all.py orchestrator] --> B[One engine subprocess at a time]
  B --> C[scripts/common.py shared audio and inference runtime]
  C --> D[PyTorch model adapter]
  D --> E[ROCm GPU when available]
  D --> F[CPU fallback]
  C --> G[sherpa-onnx adapter]
  G --> H[CPU inference: Moonshine / SenseVoice]
  C --> P[onnx-asr adapter]
  P --> R[CPU inference: Parakeet]
  B --> I[Per-engine output directory]
  I --> J[compare_models.py]
  I --> K[fuse_transcripts.py]
  J --> L[Comparison reports]
  K --> M[Final transcript and decision audit]
```

The subprocess boundary is intentional: model runtimes are loaded one at a time, while the shared audio contract and output format remain consistent. The CPU-only ONNX engines bypass the PyTorch/ROCm device path: Parakeet uses `onnx-asr`, while Moonshine and SenseVoice use `sherpa-onnx`.

## Top-level files

| Path | Responsibility |
|---|---|
| `main.py` | Minimal compatibility entry point that delegates to `run_all.main()`. |
| `run_all.py` | Main CLI and orchestration: environment defaults, input discovery, stage selection, subprocess construction, engine failure isolation, progress/status output and final summary. |
| `pyproject.toml` | Python project metadata, Python version, dependency declarations, package indexes and the `translate` / `transcribe` console commands. |
| `uv.lock` | Exact resolved dependency lock used by `uv sync`; do not edit by hand. |
| `mkdocs.yml` | Documentation site theme, plugins, Markdown extensions and navigation. |
| `tools/gen_cli_docs.py` | Reads the CLI parsers and engine option support to generate the command-line reference during the MkDocs build. |
| `.env` | Optional local defaults. The repository's example file is a template; do not put secrets in it. |
| `.dictionary` | Optional vocabulary terms, one per line, used as a prompt for engines that support vocabulary hints. |

## Shared Python modules

### `scripts/layout.py` — filesystem contract

This module centralizes all input and output paths so the orchestrator, engines, comparison and fusion agree on the same directory structure. It:

- defines supported media extensions;
- lists files directly inside a folder (not recursively);
- avoids processing an MP4 when a same-stem MKV exists;
- expands file and folder arguments;
- computes recording, audio, engine, JSON, merged transcript and final deliverable paths;
- reads legacy whisper.cpp JSON files written beside the recording.

When changing the output layout, update this module and the output-format documentation together.

### `scripts/preprocess.py` — media preparation

Uses ffmpeg to extract the selected microphone and screen-reader audio streams into mono 16 kHz WAV files. It can also remux MKV to MP4 without re-encoding. The default OBS mix stream is intentionally not decoded. A marker records the stream mapping and source freshness so extraction can be reused safely. The same extracted WAVs are shared by every ASR engine.

### `scripts/common.py` — shared engine runtime

This is the common implementation used by the Python ASR wrappers. It defines:

- `ModelSpec`, a data structure describing a model's ID, loader, inference function, supported options and chunk limit;
- common argument parsing for input paths, stream indexes, labels, device selection, decoding and segmentation;
- language-code/name conversion and Hugging Face generation-argument mapping;
- `.dictionary` parsing and prompt injection;
- one-time notices for unsupported options;
- GPU environment setup before importing PyTorch;
- WAV loading, speech segmentation and hard chunk splitting;
- ROCm device detection, GPU memory cleanup and classification of retryable device errors;
- the `Engine` lifecycle: load on GPU, retry a recognized device failure on CPU, and keep the CPU fallback sticky;
- whisper.cpp-compatible JSON, TXT and SRT output writers;
- per-recording orchestration, progress, skip logic and failure summaries.

The speech detector is energy-based, not a neural VAD. It calculates 30 ms frame energy, adapts a threshold using the lower-energy portion of the recording, merges nearby speech regions, pads their edges, and packs regions into target-sized chunks. A hard splitter cuts overlong regions near a low-energy 20 ms frame.

### `scripts/engines.py` — engine registry

Defines eleven registered engine tags, their script filenames, fixed extra arguments, descriptive notes, vocabulary-prompt support and whether each engine runs by default. `DEFAULT_TAGS` contains seven engines, including native Qwen3-ASR 1.7B; `ALL_TAGS` also includes optional Distil-Whisper, Qwen3-ASR 0.6B, Moonshine and SenseVoice. The priority list is used only when fusion must break a tie or fall back from an uncertain judge result. The priority is not allowed to override a strict majority.

### `scripts/textnorm.py` — word normalization

Converts transcript segments into comparable word units while retaining the original surface spelling and the source segment index. It normalizes case and punctuation, joins hyphenated forms, maps a small set of spelling variants, and spells out numbers from 0 through 99. The normalized token is used for alignment and voting; the original token is retained for final display.

### `scripts/whispercpp_runner.py` — legacy whisper.cpp helper

Contains Python helpers for constructing and running `whisper-cli` commands and writing results in the engine output layout. It is **not wired into the current `run_all.py` orchestrator or the nine-engine registry**. The active standalone workflow is `scripts/whisperCPPPipeline.sh`; the Python `translate` command does not invoke whisper.cpp. Treat this module as retained/legacy code unless a future change explicitly integrates it.

## ASR wrapper scripts

Each wrapper defines a model-specific `load()` and `infer()` function, a set of supported shared options, a `ModelSpec`, and calls `common.run(SPEC)` when executed directly.

| Script | Registry tag(s) | Key implementation details |
|---|---|---|
| `scripts/whisper_pipeline.py` | `whisper` | Transformers ASR pipeline; Whisper timestamp chunks; bounded initial prompt; optional translate-to-English task. |
| `scripts/distil_pipeline.py` | `distil` (optional) | English-only Distil-Whisper large-v3; reuses the Whisper wrapper and dictionary initial-prompt path. |
| `scripts/qwen_pipeline.py` | `qwen` | Native Transformers `AutoModelForMultimodalLM` and `AutoProcessor`; shared adapter for Qwen3-ASR, vocabulary context and parsed text/language output. |
| `scripts/qwen06_pipeline.py` | `qwen06` (optional) | Reuses the native Qwen adapter with the 0.6B checkpoint and a distinct output tag. |
| `scripts/moonshine_pipeline.py` | `moonshine` (optional) | sherpa-onnx CPU-only Moonshine Base int8 ONNX adapter. |
| `scripts/sensevoice_pipeline.py` | `sensevoice` (optional) | sherpa-onnx CPU-only SenseVoice Small int8 ONNX adapter. |
| `scripts/granite_pipeline.py` | `granite`, `granite41` | One wrapper for both checkpoints; builds transcription/translation prompts; processor plus speech seq2seq model. |
| `scripts/parakeet_pipeline.py` | `parakeet` | ONNX Runtime through `onnx-asr`; int8 by default; CPU-only; greedy recognition. |
| `scripts/kyutai_pipeline.py` | `kyutai` | Resamples 16 kHz chunks to 24 kHz; handles streaming flush silence and processor tensor dtype requirements. |

A wrapper is deliberately thin: model-specific preprocessing and inference live in that script, while file handling, segmentation, device fallback and output serialization are shared.

## Analysis and fusion scripts

### `scripts/compare_models.py`

Loads each engine's JSON for the microphone and screen-reader tracks. If a reference transcript exists, it computes WER, CER and substitution/deletion/insertion counts. It always can compute pairwise normalized disagreement when at least two engines have output. It records runtime/device metadata where available and writes both Markdown and JSON reports.

A low disagreement score means an engine resembles the others; it is not evidence of correctness. Only comparison against a checked reference estimates accuracy.

### `scripts/fuse_transcripts.py`

Fuses one track at a time. It loads candidate transcripts, normalizes words, chooses a medoid pivot by total pairwise Levenshtein distance, aligns each candidate to the pivot, groups differing spans into regions, and counts one vote per engine per region.

A strict majority wins without an LLM. Otherwise the optional judge is shown context and the candidate readings with vote counts. The judge scores option letters from next-token probabilities, twice with reversed option order; it never generates transcript text. If the top probability is below the configured confidence floor, plurality and the engine priority list decide. Formatting is taken from the best-formatted candidate and timestamps from the candidate with the most segments. The script writes per-track final JSON, merged TXT/SRT and `decisions.json`. Each track is isolated in its own error boundary: a failed track does not discard a successfully fused companion track. Partial final outputs are retained, `track_errors` is written to `decisions.json`, and the recording still causes a nonzero exit status.

The configured judge aliases are defined in this script: `granite` means `ibm-granite/granite-4.0-micro`, `qwen` means `Qwen/Qwen3-1.7B`, and `qwen-4b` means `Qwen/Qwen3-4B`. These are language models for adjudication, not ASR engines.

## Other scripts and assets

| Path | Responsibility |
|---|---|
| `scripts/check_rocm.py` | Checks that PyTorch and torchaudio are ROCm builds and detects conflicting NVIDIA/CUDA packages. |
| `scripts/backup_kyutai_pipeline.py` | A retained backup implementation; it is not registered as an engine. |
| `scripts/whisperCPPPipeline.sh` | Original standalone Bash/whisper.cpp pipeline. It has its own CLI and output workflow. |
| `examples/sample-merged.txt`, `examples/sample-merged.srt` | Small examples of the merged transcript and caption formats. |
| `tests/smoke-test-python.py` | Integration-style smoke test using synthetic media and stub engines; no real model or GPU required. |
| `tests/smoke-test.sh` | Smoke test for the Bash pipeline using a stub whisper executable. |
| `tests/stub_engine.py` | Deterministic test double used by the Python smoke test. |
| `.github/workflows/ci.yml` | Runs automated checks on GitHub Actions. |
| `.github/workflows/docs.yml` | Builds the MkDocs site and publishes it to GitHub Pages. |

## Follow the code while running the application

1. Start at `run_all.py:main()`: it loads `.env`, parses options, validates the folder and engine tags, discovers recordings and chooses stages.
2. For preprocessing, follow `step_preprocess()` into `preprocess.preprocess_folder()`.
3. For transcription, follow `step_transcribe()`, `python_engine_cmd()` and the selected wrapper's `common.run(SPEC)`.
4. Follow `common.run()` into `Engine`, `process_file()` and `transcribe_source()`.
5. Follow `step_compare()` into `compare_models.main()`.
6. Follow `step_fuse()` into `fuse_transcripts.run()`, `fuse_recording()` and `fuse_track()`.

Line numbers change as the code evolves; search for the function names rather than relying on fixed line references.

## Safe modification rules

- Keep the shared audio contract at mono 16 kHz unless every downstream wrapper is updated.
- Keep stream indexes zero-based and never accidentally decode the playback mix by default.
- Write completion markers last and use atomic replacement for outputs that may be read by later stages.
- Preserve the JSON fields consumed by comparison and fusion: `transcription[].text`, `offsets.from` and `offsets.to`.
- Update `engines.py`, model option support, generated CLI docs and `docs/guide/engines.md` together when adding or changing an engine.
- Add deterministic coverage to the smoke test. A stub test verifies orchestration and formats, but it cannot validate model loading or real inference; test each changed model on a short real recording too.
