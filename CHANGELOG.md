# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Independent deterministic hallucination filtering before candidate alignment/voting/LLM judging and after fusion, with repeated-character, repeated-word, repeated-phrase and dense dictionary-echo criteria; writes `excluded_lines.json` and adds a conditional manual-review warning to the final TXT.
- Documentation of the deterministic filter's criteria, two-pass flow, audit schema, and warning policy across the README, pipeline, fusion, output, configuration, FAQ and troubleshooting guides.
- Mermaid flow diagrams for end-to-end orchestration, runtime/backend boundaries, and independent transcript-fusion decisions.
- Optional CPU-only Moonshine Base English and SenseVoice Small engines through sherpa-onnx, using int8 ONNX checkpoints, selective model prefetch, and strict offline cache loading.
- Optional native Transformers Qwen3-ASR 0.6B (`Qwen/Qwen3-ASR-0.6B-hf`) using the shared ROCm/HIP BF16 + SDPA adapter; included in selective/all-engine model prefetch and strict offline loading.
- Documentation of higher-memory VibeVoice-ASR-HF and Voxtral Mini 3B candidates, with published memory estimates and hardware planning notes.
- Native Transformers Qwen3-ASR 1.7B (`Qwen/Qwen3-ASR-1.7B-hf`) as a default ASR engine; uses Transformers 5.13+ APIs without the legacy `qwen-asr` dependency.
- Native Windows support for the Python `translate` application, with NVIDIA CUDA or CPU execution; Linux retains NVIDIA CUDA, AMD ROCm and CPU options.

- The Python `translate` / `transcribe` application: preprocess OBS multitrack media, run selected ASR engines, compare their transcripts and fuse the results.
- Seven default ASR engines: OpenAI Whisper large-v3, IBM Granite Speech 5.0 2B, IBM Granite Speech 4.1 2B, NVIDIA Parakeet TDT 0.6B v2, Kyutai STT 2.6B English, NVIDIA Nemotron 3.5 ASR and native Qwen3-ASR 1.7B.
- Optional `distil` and `qwen06` engines, excluded from default votes to avoid overweighting the related Whisper and Qwen model families. Optional `moonshine` and `sensevoice` engines use CPU-only sherpa-onnx int8 ONNX models for mobile/edge-style inference.
- A shared `.dictionary` vocabulary file and `--prompt` override. Whisper and Distil-Whisper use initial-prompt token IDs, Qwen uses free-form context, Granite uses a keyword list; Parakeet, Kyutai, Nemotron, Moonshine and SenseVoice do not accept vocabulary hints.
- One shared set of decoding options on the Python engines and `translate`: `--language`, `--temperature`, `--beam-size`, `--prompt`, `--max-new-tokens`, `--threads`, `--seed`, `--no-speech-threshold`, `--logprob-threshold` and `--compression-ratio-threshold`. Each engine maps supported options to its native interface and reports unsupported options.
- Per-track agreement fusion with a constrained LLM tie-breaker, an auditable decision JSON, comparison reports, ROCm detection and CPU fallback.
- MkDocs documentation covering installation, usage, model runtimes, codebase internals, fusion, outputs, configuration, troubleshooting and development.

### Changed

- Qwen3-ASR loading uses PyTorch SDPA, BF16 on GPU, no remote code, no FlashAttention dependency, and `local_files_only=True` for processor/model loading in offline mode; AMD ROCm remains configured but real RX 7700S inference is not yet validated.
- `run_all.py` now forwards `--offline` and `--model-cache` to each engine subprocess, making cache selection and local-only loading explicit for Qwen, Moonshine and SenseVoice.
- Fusion now isolates microphone and screen-reader track failures. A successful companion track is retained as a partial final, `track_errors` is recorded in `final/decisions.json`, later recordings continue, and the overall command still returns a failure status.
- The default `translate` engine set includes seven core models, including native Qwen3-ASR. `--engines all` includes four optional engines: Distil-Whisper, Qwen3-ASR 0.6B, Moonshine and SenseVoice. Qwen ASR uses the native Transformers implementation, not the legacy `qwen-asr` wrapper.
- ASR engines run sequentially in separate subprocesses so each can release GPU memory before the next model loads.
- Outputs are stored under `<recording>/<engine>/`, with extracted audio under `<recording>/audio/`; final TXT/SRT deliverables sit beside the source recording.
- The original whisper.cpp Bash pipeline remains a separate standalone application and is not part of the Python `translate` registry.

### Fixed

- Added a bounds check for donor transcript surface mapping during fusion; when an alignment maps beyond the donor word list, the pivot surface is used instead of raising an index error.

### Removed

- Removed the `funasr` engine (`FunAudioLLM/Fun-ASR-Nano-2512-hf`) after it produced repetitive fragments in the target workload. The alternative 800M MLT Nano checkpoint is not a larger replacement; the upstream 7.7B model is marked non-open-source and has an estimated 15.4 GB BF16 weight footprint before overhead, so it is not a viable local replacement for this 8 GB system or a 16 GB card.
- Removed the Mandarin-only SeACo-Paraformer engine and its optional FunASR toolkit dependency; this project is focused on English transcription.
- Temporarily removed the Canary-Qwen NeMo integration and dependency because its CUDA-specific PyTorch index conflicts with ROCm resolution.


## [0.1.0] - 2026-10-24

First public release.

### Added

- Batch transcription of every WAV file in a folder with whisper.cpp, producing TXT, SRT, VTT, JSON, CSV, LRC and karaoke-script (`words`) outputs, selectable with `--outputs`.
- `--convert`: ffmpeg conversion of mp4, mkv, mov, webm, m4a, mp3, aac, flac, ogg and opus to 16 kHz mono WAV, run in parallel (`--jobs`), skipping WAVs that are already up to date, and written atomically.
- Interactive model menu that lists only the models actually downloaded, with a download hint when a model is missing.
- **Speaker-split mode** (`--split-speakers`) for OBS recordings:
  - Separates the microphone and desktop/screen-reader audio from separate audio tracks, or from the left and right channels of a single stereo stream.
  - Transcribes each source and merges the results by time into `name.merged.txt` and `name.merged.srt` with a label before each line (default `[MRH]` and `[NVDA]`).
  - `--mic-track`, `--nvda-track`, `--mic-label` and `--nvda-label` options.
  - Defaults to `ggml-large-v3.bin`.
  - Uses a Silero VAD model automatically when one is present, and warns when none is.
  - Remembers the track mapping, so changing it re-splits and re-transcribes.
- `--to-mp4` / `--no-mp4`: remux `.mkv` to `.mp4` without re-encoding, keeping all audio tracks (audio falls back to AAC when the codec cannot be stored in MP4). Implied by `--split-speakers`.
- `--prompt`: asks for an initial prompt after model selection and passes it to whisper, adding `--carry-initial-prompt` when the build supports it.
- Options for `--language`, `--device`, `--no-gpu`, `--threads`, `--beam-size`, `--vad-model` and `--force`.
- Skips files that are already transcribed, prints per-file timing and a final summary, and exits non-zero if any file fails to convert, remux or transcribe.
- Documentation (`README.md`, `docs/`), an end-to-end smoke test (`tests/smoke-test.sh`) and CI.

### Security

- Paths are expanded without `eval`, so file and folder names cannot inject commands.

[Unreleased]: https://github.com/mrhunsaker/whisper-obs-pipeline/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/mrhunsaker/whisper-obs-pipeline/releases/tag/v0.1.0
