# Contributing and tests

Bug reports, fixes, documentation improvements and well-scoped features are welcome. The repository's `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md` apply to every project space; this page adds what you need for the Python pipeline.

## Repository map

```text
run_all.py                     the `translate` command: preprocess, engines, compare, fuse
scripts/
    whisperCPPPipeline.sh      the original whisper.cpp shell pipeline
    common.py                  shared engine plumbing (chunking, device fallback, outputs, shared options)
    engines.py                 registry of engines and the accuracy prior
    layout.py                  where every file goes
    textnorm.py                word normalisation shared by compare and fuse
    preprocess.py              audio splitting and MP4 remux (port of the shell script's steps)
    whispercpp_runner.py       retained helper; not in the current translate engine registry
    qwen_pipeline.py, qwen06_pipeline.py, moonshine_pipeline.py,
    sensevoice_pipeline.py, granite_pipeline.py,
    whisper_pipeline.py, distil_pipeline.py, parakeet_pipeline.py,
    kyutai_pipeline.py
                                                one script per engine family
    compare_models.py          engine comparison
    fuse_transcripts.py        agreement voting and the LLM tie-breaker
    check_rocm.py              verifies the ROCm install
tests/
    smoke-test.sh              the shell script's end-to-end test
    smoke-test-python.py       the Python pipeline's end-to-end test
    stub_engine.py             a fake engine used by the tests
docs/, mkdocs.yml, tools/      this documentation site and its generators
```

## Design rules

- **Engine scripts stay thin.** They declare how to load a model and how to transcribe one chunk (a `ModelSpec`). Chunking, device handling, outputs, skipping and the command line live in `common.py` so all engines behave the same.
- **Heavy imports are lazy.** `torch`, `transformers`, `qwen_asr` and `onnx_asr` are imported inside functions, never at module level. That keeps `--help`, the tests and the documentation build working without a GPU or any models.
- **One command line.** Every engine accepts the same shared decoding options and either applies them in its own terms or reports that it cannot. Add new engines to the generated support matrix by filling in `supports`.
- **Never lose work.** Write outputs to a `.part` file and rename. Write the `merged.txt` marker last. A failure in one recording or one engine must not stop the rest, but must make the exit status non-zero. Fusion must isolate mic/NVDA track errors, preserve any successful companion track as a partial final, and record `track_errors` in `final/decisions.json`.
- **Be loud about silent failures.** A wrong torch build, a GPU-to-CPU fallback and an ignored option all print a message.
- **Shared files, not shared state.** Engines communicate only through files in `<name>/<engine>/`, so any step can be run, replaced or inspected on its own.

## Running the tests

No GPU, no models and no network are needed.

```bash
uv run python tests/smoke-test-python.py     # the Python pipeline, about a minute
bash tests/smoke-test.sh                     # the shell script
```

or without uv, using just the packages the test imports:

```bash
pip install numpy soundfile rapidfuzz
python tests/smoke-test-python.py
```

The Python test builds a synthetic OBS-style recording with ffmpeg (three audio streams: mix, microphone, screen reader) and checks, among other things:

- only the two requested streams are used and the mix never is,
- split audio, outputs and markers land in the documented places,
- the merged output is byte-identical to the shell script's own merge code,
- skipping, `--force`, and re-splitting when the track mapping changes,
- GPU failure falls back to the CPU, and `--no-cpu-fallback` reports it,
- fusion: majorities, language-model tie-breaks, low-confidence fallback, single-engine tracks, out-of-range donor alignment fallback, partial-track preservation, `--no-llm`,
- comparison with and without a reference,
- every engine script accepts every shared option, and each maps it to its own native term,
- the `translate` defaults (seven core engines; optional Distil-Whisper, Qwen3-ASR 0.6B, Moonshine and SenseVoice excluded unless selected, Granite judge, English) and option passthrough,
- the standalone shell script's transcript merge behavior,
- the whole pipeline end to end, in real subprocesses, with stub engines.

What the tests **cannot** cover is the loading and inference code of the real models, because that needs the models. If you change an engine script, run it once on a short real recording and say so in your pull request.

## Continuous integration

`.github/workflows/ci.yml` runs on every push and pull request: the shell checks (syntax, ShellCheck, smoke test) and, in a separate job, a byte-compile of the Python code plus `tests/smoke-test-python.py`. `.github/workflows/docs.yml` builds this site with `--strict` on pull requests and publishes it from `main`.

## Code style (Python)

- Python 3.12, type hints on public functions, `from __future__ import annotations`.
- Messages for people go to standard error with the module prefix (`log(...)`); only reports go to standard output.
- No `shell=True`; pass argument lists to `subprocess`.
- Keep `--help` text, the documentation and `CHANGELOG.md` in sync with any option you add, change or remove. The command-line reference is generated from the code, so it follows automatically.

## Documentation

See [Building and publishing these docs](docs-site.md). Docs are written for people using screen readers as well as sighted readers: descriptive headings and link text, tables with header rows, text equivalents for every diagram.

## Changelog

Add a line under `## [Unreleased]` in `CHANGELOG.md`, in the right section (Added, Changed, Fixed, Removed, Security), following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Reporting a problem

Include the exact command, the last 30 lines of output, your distribution and GPU, the output of `uv run scripts/check_rocm.py`, and for track problems the stream layout from `ffmpeg -i yourfile.mkv`. Please do not attach private audio; a short synthetic reproduction is better. Security issues go through `SECURITY.md`, not public issues.
