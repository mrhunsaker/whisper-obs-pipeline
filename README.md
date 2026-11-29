# whisper-obs-pipeline

[![CI](https://github.com/mrhunsaker/whisper-obs-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/mrhunsaker/whisper-obs-pipeline/actions/workflows/ci.yml)
[![Docs](https://github.com/mrhunsaker/whisper-obs-pipeline/actions/workflows/docs.yml/badge.svg)](https://mrhunsaker.github.io/whisper-obs-pipeline/)

I record software demos in which two voices are speaking at once: mine, and a screen reader (NVDA) announcing what is on screen. Both need to be in the transcripts and captions, and each needs to be labeled, so a reader can tell what I said from what the screen reader announced. A normal transcription tool produces one unlabeled stream of text, so I set this up to record the two voices on separate tracks in OBS, transcribe each one on its own, and merge them by time into a single labeled transcript and caption file.

The result is one transcript, plus matching SRT captions, with a label before every line:

```text
[MRH] Okay, I'm starting on the worksheet now.
[NVDA] Heading level one, Beginning Worksheet.
[NVDA] Link, Question one.
[MRH] Let me open the first question.
```

It began as a single Bash script around [whisper.cpp](https://github.com/ggml-org/whisper.cpp). It is now a pipeline that runs **seven speech-recognition engines** on an AMD GPU (with automatic CPU fallback), compares them, and produces one final transcript by **agreement voting**, with a small Granite language model deciding only the spots where the engines cannot agree. The original shell script still works on its own.

**Full documentation: <https://mrhunsaker.github.io/whisper-obs-pipeline/>**

## Contents

- [Quick start](#quick-start)
- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [The engines](#the-engines)
- [Shared decoding options](#shared-decoding-options)
- [Output files](#output-files)
- [How the final transcript is decided](#how-the-final-transcript-is-decided)
- [AMD GPU notes](#amd-gpu-notes)
- [Troubleshooting](#troubleshooting)
- [The original whisper.cpp script](#the-original-whispercpp-script)
- [Repository layout](#repository-layout)
- [Development and tests](#development-and-tests)
- [Contributing, security and license](#contributing-security-and-license)

## Quick start

```bash
git clone https://github.com/mrhunsaker/whisper-obs-pipeline.git
cd whisper-obs-pipeline
uv sync
uv run scripts/check_rocm.py                       # confirm a ROCm (AMD) build of PyTorch
uv run translate ~/Videos/recordings --whisper-home ~/whisper.cpp
```

`translate` is a command defined in `pyproject.toml` (`uv run transcribe` is an alias; `python run_all.py` works too). With no other options it runs **all seven engines** and uses **Granite 4.0 micro** as the decision-making model. For each recording it leaves a `.final.txt` and `.final.srt` beside the video, and puts everything else in a folder named after the recording.

Before a long run, see the plan without running anything:

```bash
uv run translate ~/Videos/recordings --whisper-home ~/whisper.cpp --dry-run
```

## What it does

- **Preprocesses OBS recordings.** Splits the microphone and screen-reader audio tracks into separate 16 kHz WAVs and remuxes `.mkv` to `.mp4` for playback. The OBS playback mix on track 1 is never decoded.
- **Transcribes with seven engines**, one at a time so each has the whole GPU: whisper.cpp, Whisper (PyTorch), Qwen3-ASR, Granite Speech 5.0, Granite Speech 4.1, Parakeet TDT v2 and Kyutai STT.
- **Sends only speech to the models.** A simple energy detector removes silence first, which saves time and prevents invented text on quiet tracks.
- **Compares the engines**, against each other or against a reference transcript you provide (WER and CER).
- **Fuses the results into one final transcript.** The engines vote word by word. A strict majority wins. Only genuine ties go to a small language model, which can only choose among the readings the engines produced and never writes text of its own.
- **Records every decision** in an audit file, so you can see exactly why a word is in the final transcript.
- **Runs on an AMD GPU** through ROCm builds of PyTorch, and **falls back to the CPU** on a load failure, a HIP error or repeated out-of-memory.
- **Skips finished work**, so re-running after a failure, or after adding an engine, only does what is missing.
- **Works with one command line.** Every engine accepts the same decoding options (`--temperature`, `--beam-size`, `--prompt`, `--threads`, ...) and applies them in its own terms.

## How it works

Each recording moves through four steps, and each step writes files that the next one reads:

1. **Preprocess** writes `<name>/audio/mic.wav` and `nvda.wav`.
2. **Transcribe** runs each engine on those two WAVs and writes `<name>/<engine>/`.
3. **Compare** reads all engine folders and writes `<name>/compare.md`.
4. **Fuse** reads all engine folders and writes `<name>.final.txt` and `.final.srt`.

```mermaid
flowchart LR
    R[Recording .mkv] --> P[1 Preprocess]
    P --> W[mic.wav and nvda.wav]
    W --> E[2 Seven engines, one at a time]
    E --> C[3 Compare]
    E --> F[4 Fuse]
    C --> CR[compare.md]
    F --> FT[name.final.txt and .srt]
```

*The diagram repeats the numbered list above.*

## Requirements

| Requirement | Why | Notes |
|---|---|---|
| Linux (x86-64) | The pinned dependencies target Linux, where ROCm builds of PyTorch exist | |
| [uv](https://docs.astral.sh/uv/) | Creates the Python 3.12 environment | Installs Python itself if needed |
| `ffmpeg` | Splits audio tracks and remuxes MKV to MP4 | |
| An AMD GPU with ROCm support | Fast inference for the PyTorch engines | Optional; everything also runs on the CPU, only slower |
| [whisper.cpp](docs/getting-started/whisper-cpp.md), built | The `whispercpp` engine | Optional; skipped without `--whisper-home` |
| Disk space and internet, once | Models download from Hugging Face on first use | Several GB per model. Afterwards everything works offline |

For GPU use you also need the `amdgpu` kernel driver and your user in the `render` and `video` groups. The PyTorch ROCm wheels bring their own ROCm user-space libraries.

## Installation

```bash
git clone https://github.com/mrhunsaker/whisper-obs-pipeline.git
cd whisper-obs-pipeline
uv sync
uv run scripts/check_rocm.py
```

`uv sync` installs Python 3.12 and the pinned packages. The torch family (`torch`, `torchaudio`, `pytorch-triton-rocm`) comes from the PyTorch **ROCm** index; anything from PyPI would be a CUDA or CPU build that silently runs on the CPU. `check_rocm.py` verifies this and must end with:

```text
OK: ROCm torch + torchaudio, no CUDA packages.
```

The project's own test needs no GPU and no downloads:

```bash
uv run python tests/smoke-test-python.py
```

Full instructions, including ffmpeg for each distribution and building whisper.cpp, are in the [Installation guide](https://mrhunsaker.github.io/whisper-obs-pipeline/getting-started/installation/).

## Usage

### Record the tracks in OBS

The pipeline expects the "mix plus split" layout. Audio streams are numbered from 0:

| Audio stream | Content | Used |
|---|---|---|
| 0 | Full mix (so the video sounds normal anywhere) | No, never decoded |
| 1 | Microphone only | Yes, labelled `MRH` |
| 2 | Screen reader (desktop audio) only | Yes, labelled `NVDA` |

See [Recording in OBS](docs/guide/obs-recording.md). If your file has only two streams, pass `--mic-track 0 --nvda-track 1`.

### Run it

```bash
uv run translate DIR --whisper-home ~/whisper.cpp               # everything, every engine
uv run translate DIR --engines qwen,granite41,parakeet,kyutai   # a subset of engines
uv run translate DIR --skip-engines whispercpp,whisper          # leave some out
uv run translate DIR --steps preprocess                         # only split the audio
uv run translate DIR --steps fuse --judge qwen --force          # re-fuse with another judge
uv run translate DIR --device cpu                               # no GPU
uv run translate DIR --gpu-index 0 --hsa-override 11.0.0        # pick the discrete GPU on a laptop
uv run translate DIR --dry-run                                  # show the plan only
```

`DIR` is processed non-recursively; `.mkv .mp4 .mov .webm .m4a .mp3 .aac .flac .ogg .opus` are accepted. Anything already finished is skipped; `--force` redoes it. One engine failing never stops the others.

### Main options

| Option | Default | Meaning |
|---|---|---|
| `--engines`, `--skip-engines` | all seven | Which engines run |
| `--steps` | all four | Any of `preprocess,transcribe,compare,fuse` |
| `--judge` | `granite` | Decision-making model: `granite`, `qwen`, `qwen-4b`, or a Hugging Face id |
| `--no-llm`, `--judge-all`, `--min-conf` | off, off, 0.5 | Fusion without a model, with the model reviewing every disagreement, confidence floor |
| `--mic-track`, `--nvda-track` | `1`, `2` | Which audio streams hold the microphone and the screen reader |
| `--mic-label`, `--nvda-label` | `MRH`, `NVDA` | Labels in the transcript |
| `--device`, `--gpu-index`, `--hsa-override`, `--no-cpu-fallback` | auto | GPU selection and fallback |
| `--whisper-home`, `--whisper-model`, `--vad-model` | `$WHISPER_HOME`, `ggml-large-v3.bin`, auto | The whisper.cpp engine |
| `--target-s` | 15 | Chunk length in seconds; smaller gives finer timestamps |
| `--language` | `en` | `auto` lets Whisper and Qwen detect the language |
| `--force`, `--dry-run`, `--stop-on-error`, `--no-mp4`, `--jobs` | | Housekeeping |

Every option of every script is in the generated [command-line reference](https://mrhunsaker.github.io/whisper-obs-pipeline/reference/cli/), and `uv run translate --help` prints the same.

### Run one engine

Each engine script works alone and writes to the same layout:

```bash
uv run scripts/qwen_pipeline.py DIR
uv run scripts/granite_pipeline.py DIR --tag granite41 --model-id ibm-granite/granite-speech-4.1-2b
uv run scripts/compare_models.py DIR --engines qwen,granite41,final
uv run scripts/fuse_transcripts.py DIR --judge qwen
```

## The engines

All recordings are English, so every engine is configured for English.

| Tag | Model | Runs on |
|---|---|---|
| `whispercpp` | Whisper large-v3 (ggml) via whisper.cpp | whisper.cpp (your build's GPU backend) |
| `whisper` | `openai/whisper-large-v3` | PyTorch, ROCm GPU, CPU fallback |
| `qwen` | `Qwen/Qwen3-ASR-1.7B` | PyTorch, ROCm GPU, CPU fallback |
| `granite` | `ibm-granite/granite-speech-5.0-2b` (October 2026) | PyTorch, ROCm GPU, CPU fallback |
| `granite41` | `ibm-granite/granite-speech-4.1-2b` | PyTorch, ROCm GPU, CPU fallback |
| `parakeet` | `nemo-parakeet-tdt-0.6b-v2` (English) | ONNX Runtime, CPU only |
| `kyutai` | `kyutai/stt-2.6b-en-trfs` | PyTorch, ROCm GPU, CPU fallback |

The engines are deliberately different, because fusion gets its strength from independent models making independent mistakes. A few strong models were left out because they need a newer `transformers` than this project pins or need NeMo, which would break the other engines: Cohere Transcribe, NVIDIA Nemotron 3.5 ASR and Canary-Qwen. Parakeet runs through ONNX for the same reason, which is why it is CPU-only. Details and reported accuracy are in [Speech engines](https://mrhunsaker.github.io/whisper-obs-pipeline/guide/engines/).

## Shared decoding options

Every engine script, and `translate` itself, accepts the same options. Each engine maps them onto its own native terms, because the models disagree on names (Whisper's "prompt" is Qwen's "context", and temperature is a `do_sample` plus `temperature` pair in Hugging Face). An option an engine cannot apply is reported once and ignored.

| Option | Meaning | Example native terms |
|---|---|---|
| `--temperature` | 0 = deterministic | whisper.cpp `--temperature`; Whisper `temperature`; others `do_sample` + `temperature` |
| `--beam-size` | beam width | `--beam-size`, `num_beams` |
| `--prompt` | vocabulary hint (names, jargon) | `--prompt`, `prompt_ids`, Qwen `context`, Granite keyword list |
| `--max-new-tokens` | generation limit | `max_new_tokens` |
| `--threads` | CPU threads | PyTorch threads, ONNX Runtime threads, `--threads` |
| `--seed` | reproducible sampling | `torch.manual_seed` |
| `--no-speech-threshold`, `--logprob-threshold`, `--compression-ratio-threshold` | Whisper-family hallucination guards | `--no-speech-thold`, `--logprob-thold`, `--entropy-thold` |
| `--language` | spoken language | per engine; `en` by default |

```bash
uv run translate DIR --temperature 0 --beam-size 5 --prompt "NVDA, JAWS, ARIA" --threads 8
```

The full mapping, and a matrix of which engine applies which option, is in the documentation.

## Output files

For `2026-10-24 12-25-06.mkv`:

```text
2026-10-24 12-25-06.mkv            your original, untouched
2026-10-24 12-25-06.mp4            playback remux
2026-10-24 12-25-06.final.txt      the fused final transcript
2026-10-24 12-25-06.final.srt      the same as captions
2026-10-24 12-25-06/
    audio/        mic.wav  nvda.wav  split-tracks
    whispercpp/   <name>.mic.json  <name>.nvda.json  <name>.merged.srt  <name>.merged.txt
    whisper/ qwen/ granite/ granite41/ parakeet/ kyutai/       (the same four files each)
    final/        the fused result per track, and decisions.json (every disagreement)
    compare.md    compare.json
```

Each engine folder holds whisper.cpp's split-mode files: JSON with `transcription[].offsets/timestamps/text` (plus an extra `pipeline` block recording device and speed), and merged `[LABEL] text` files. The merge is byte-identical to the shell script's, which a test checks. See [Output files](docs/guide/outputs.md) and [File formats](docs/reference/formats.md).

## How the final transcript is decided

The fusion step (`scripts/fuse_transcripts.py`) works per track, then re-merges the tracks by time:

1. Words are normalised (case, punctuation and hyphens ignored; `1` equals `one`) and every engine is aligned, word by word, to the engine closest to all the others.
2. Where all engines agree, the text is accepted as it is. Each stretch where any engine differs is a *region*.
3. In each region every engine casts one vote. **A reading with a strict majority wins; no language model is involved.**
4. Only contested regions go to the decision-making model (Granite 4.0 micro by default). It sees the agreed text before and after the region and the competing readings with their vote counts, and **it can only choose one of them**: its choice is read from next-token probabilities over the option letters, averaged over two option orders to cancel position bias. If it is not confident (below `--min-conf`), the plurality reading wins, with ties broken by an accuracy prior.
5. Punctuation comes from the best-formatted engine and timing from the engine with the finest segments.

Every decision is written to `<name>/final/decisions.json`. Fusion cannot see a mistake that all engines share, and it works best with three or more independent engines. See [Fusing transcripts](docs/guide/fusion.md) for the full algorithm, a worked example, tuning and limits.

## AMD GPU notes

- Run `uv run scripts/check_rocm.py` after every `uv sync`. A wrong torch build still runs, silently, on the CPU.
- A laptop with an integrated and a discrete GPU exposes two devices. Choose with `--gpu-index`; each script logs the GPU it picked.
- If ROCm sees no GPU or reports `HIP error: invalid device function`, try `--hsa-override 11.0.0` (for RDNA3 parts ROCm does not list, such as the Radeon RX 7700S). Confirm your architecture with `rocminfo`.
- Models run one at a time, in separate processes, so each has the whole GPU. On 8 GB of VRAM a model that does not fit drops to the CPU by itself; choose a smaller one with `--model-id` (for example `Qwen/Qwen3-ASR-0.6B`) or `--judge qwen`.

See [AMD GPU and ROCm](docs/hardware/rocm.md).

## Troubleshooting

| Symptom | First thing to try |
|---|---|
| `WARNING: torch X is NOT a ROCm build` | torch came from PyPI. See [When torch comes from PyPI](docs/hardware/rocm.md#when-torch-comes-from-pypi) |
| `falling back to CPU` | Not an error. Fix the cause (memory, architecture) or pick a smaller model |
| `track index out of range` | The file has fewer audio streams than expected; check with `ffmpeg -i file.mkv` |
| Labels swapped | Re-run with `--mic-track 2 --nvda-track 1 --force` |
| `... is ignored: this engine has no equivalent setting` | Informational: that engine cannot apply that shared option |
| An engine fails, others continue | By design. Run it alone to see the traceback: `uv run scripts/<engine>_pipeline.py DIR` |
| Nothing happens on re-run | Everything is up to date; use `--force` |

More in [Troubleshooting](docs/help/troubleshooting.md) and the [FAQ](docs/help/faq.md).

## The original whisper.cpp script

`scripts/whisperCPPPipeline.sh` is the original pipeline, and it still works on its own if all you want is whisper.cpp output:

```bash
./scripts/whisperCPPPipeline.sh --split-speakers \
  --folder-home ~/Videos/recordings \
  --whisper-home ~/whisper.cpp \
  --mic-track 1 --nvda-track 2
```

It writes beside each recording (`name.mic.json`, `name.merged.txt`, and so on). Its options, modes and tips are in [The whisper.cpp shell script](docs/guide/shell-script.md). It needs only bash, ffmpeg, whisper.cpp and the standard-library `python3`.

## Repository layout

```text
whisper-obs-pipeline/
├── run_all.py                     the `translate` command (omnibus pipeline)
├── pyproject.toml                 dependencies (ROCm torch), `translate`/`transcribe` commands
├── mkdocs.yml                     documentation site configuration
├── README.md  CHANGELOG.md  CONTRIBUTING.md  CODE_OF_CONDUCT.md  SECURITY.md  LICENSE
├── scripts/
│   ├── whisperCPPPipeline.sh      the original whisper.cpp pipeline
│   ├── common.py                  shared engine plumbing and decoding options
│   ├── engines.py                 engine registry and accuracy prior
│   ├── layout.py  textnorm.py     file locations; word normalisation
│   ├── preprocess.py              audio splitting and MP4 remux
│   ├── whispercpp_runner.py       the whisper.cpp stage
│   ├── qwen_pipeline.py  granite_pipeline.py  whisper_pipeline.py
│   ├── parakeet_pipeline.py  kyutai_pipeline.py      the engines
│   ├── compare_models.py          engine comparison
│   ├── fuse_transcripts.py        agreement voting and the LLM tie-breaker
│   └── check_rocm.py              verifies the ROCm install
├── tests/
│   ├── smoke-test.sh              shell script test (stub whisper-cli)
│   ├── smoke-test-python.py       Python pipeline test (stub engines, no GPU)
│   └── stub_engine.py
├── docs/                          the documentation site (MkDocs)
├── tools/gen_cli_docs.py          generates the CLI reference at build time
├── examples/                      sample merged output
└── .github/workflows/             ci.yml (tests), docs.yml (build and publish the docs)
```

## Development and tests

Neither test needs a GPU, a model or whisper.cpp:

```bash
uv run python tests/smoke-test-python.py     # the Python pipeline: preprocessing, engines, fusion, comparison, translate
bash tests/smoke-test.sh                     # the shell script
```

The Python test builds a synthetic three-track OBS recording and uses stub engines, so it covers everything except the real models' loading and inference code. If you change an engine script, run it once on a short real recording. To preview the documentation:

```bash
uv run --no-project --with-requirements docs/requirements.txt mkdocs serve
```

The docs are published to GitHub Pages by `.github/workflows/docs.yml` on every push to `main` that touches them (set **Settings, Pages, Source** to **GitHub Actions** once). See [Contributing and tests](docs/development/contributing.md), [Adding an engine](docs/development/adding-an-engine.md) and [Building and publishing these docs](docs/development/docs-site.md).

## Contributing, security and license

Bug reports, fixes and documentation improvements are welcome; read [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md) first. Report security problems as described in [SECURITY.md](SECURITY.md), not in public issues. For the license, see [LICENSE](LICENSE).

The models used here have their own licenses; check each model's page before redistributing anything made with it. This project is not affiliated with OpenAI, Alibaba Cloud, IBM, NVIDIA, Kyutai or the whisper.cpp project.
