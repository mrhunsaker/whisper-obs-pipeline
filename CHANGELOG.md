# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `uv run translate DIR` (alias `uv run transcribe`): the omnibus command, defined in `pyproject.toml` and backed by `run_all.py`. It preprocesses every recording, runs all seven engines, compares them and fuses the results. Defaults: every engine, Granite 4.0 micro as the decision-making model, English.
- Engines: `whisper` (PyTorch Whisper), `parakeet` (Parakeet TDT v2, English, ONNX), `kyutai` (Kyutai STT 2.6B) and `granite41` (Granite Speech 4.1 2B, a variant of `granite_pipeline.py`), alongside the Qwen, Granite 5.0 and whisper.cpp engines.
- One shared set of decoding options on every engine and on `translate`: `--language`, `--temperature`, `--beam-size`, `--prompt`, `--max-new-tokens`, `--threads`, `--seed`, `--no-speech-threshold`, `--logprob-threshold`, `--compression-ratio-threshold`. Each engine maps them to its own native terms (for example Whisper's `prompt_ids`, Qwen's `context`, whisper.cpp's `--entropy-thold`) and reports once any option it cannot apply.
- `scripts/fuse_transcripts.py`: per-track agreement vote across all engines, with a small LLM (Granite 4.0 micro by default, or Qwen3) choosing only among contested readings; writes `<name>.final.txt` / `.final.srt` beside the recording plus an audit trail.
- `scripts/compare_models.py`, `scripts/check_rocm.py`, `scripts/preprocess.py` (port of the shell script's split and remux steps), `scripts/whispercpp_runner.py`.
- MkDocs documentation site (`mkdocs.yml`, `docs/`) with a CLI reference generated from the code, published to GitHub Pages by `.github/workflows/docs.yml`.
- A Python job in CI running `tests/smoke-test-python.py`.

### Changed

- Outputs are now `<dir>/<name>/<engine>/` (whisper.cpp split-mode files), with split audio in `<dir>/<name>/audio/`. Only the mic and screen-reader streams are decoded; stream 0 (the mix) never is.
- Parakeet defaults to the English-only v2 model.
- `pyproject.toml`: build system and `translate`/`transcribe` commands; `pytorch-triton-rocm` pinned to the ROCm index; added `onnx-asr`, `rapidfuzz`, `soundfile`.
- The README is rewritten around the full pipeline; the documentation moved into `docs/` sections.

### Removed

- Nemotron pipeline (needs a newer `transformers` than the rest of the project).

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

[Unreleased]: https://github.com/<your-username>/whisper-obs-pipeline/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/<your-username>/whisper-obs-pipeline/releases/tag/v0.1.0
