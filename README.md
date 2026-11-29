# whisper-obs-pipeline

[![CI](https://github.com/mrhunsaker/whisper-obs-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/mrhunsaker/whisper-obs-pipeline/actions/workflows/ci.yml)
[![Docs](https://github.com/mrhunsaker/whisper-obs-pipeline/actions/workflows/docs.yml/badge.svg)](https://mrhunsaker.github.io/whisper-obs-pipeline/)

A local transcription pipeline for software demonstrations recorded with a microphone and a screen reader (such as NVDA) on separate OBS audio streams. It transcribes each source independently, compares six core speech-recognition engines by default, with an optional seventh Distil-Whisper engine, and combines their readings into one time-ordered labelled transcript and SRT caption file.

```text
[MRH] Okay, I'm opening the worksheet now.
[NVDA] Heading level one, Beginning Worksheet.
[NVDA] Link, Question one.
[MRH] Let me open the first question.
```

**Full documentation:** https://mrhunsaker.github.io/whisper-obs-pipeline/

## Quick start

Requirements: Linux x86-64, [uv](https://docs.astral.sh/uv/), ffmpeg, and optionally an AMD GPU with a compatible ROCm driver. CPU inference is supported but slower.

```bash
git clone https://github.com/mrhunsaker/whisper-obs-pipeline.git
cd whisper-obs-pipeline
uv sync
uv run scripts/check_rocm.py
uv run translate ~/Videos/recordings --dry-run
uv run translate ~/Videos/recordings
```

The first run downloads model files from Hugging Face. Later runs reuse the local cache. See [Installation](docs/getting-started/installation.md) and [Quick start](docs/getting-started/quickstart.md).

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
2. **Transcribe:** six core ASR engines process the same WAVs by default, sequentially in separate subprocesses. Optional Distil-Whisper can be selected explicitly.
3. **Compare:** calculate WER/CER against reference text when supplied; otherwise measure inter-engine disagreement.
4. **Fuse:** align words, accept consensus and strict-majority readings, and use a constrained language model when no strict majority exists.

The fusion judge can only select one of the candidate strings produced by the ASR engines. It cannot write new transcript text. All disagreement regions and decisions are saved in an audit JSON file.

## The six default Python ASR engines

| Tag | Default checkpoint | Runtime | Device |
|---|---|---|---|
| `whisper` | `openai/whisper-large-v3` | Transformers + PyTorch | ROCm GPU, CPU fallback |
| `qwen` | `Qwen/Qwen3-ASR-1.7B` | `qwen-asr` Transformers backend | ROCm GPU, CPU fallback |
| `granite` | `ibm-granite/granite-speech-5.0-2b` | Transformers | ROCm GPU, CPU fallback |
| `granite41` | `ibm-granite/granite-speech-4.1-2b` | Transformers | ROCm GPU, CPU fallback |
| `parakeet` | `nemo-parakeet-tdt-0.6b-v2` | ONNX Runtime | CPU only |
| `kyutai` | `kyutai/stt-2.6b-en-trfs` | Transformers + PyTorch | ROCm GPU, CPU fallback |
| `distil` (optional) | `distil-whisper/distil-large-v3` | Transformers + PyTorch | ROCm GPU, CPU fallback |

`distil` is an optional seventh registered engine. It is English-only, accepts the same dictionary prompt as Whisper, and is excluded from the default set because it is a Whisper-family sibling rather than an independent model family. Use `--engines distil` to run it alone or `--engines all` to run all seven registered engines. The original `scripts/whisperCPPPipeline.sh` is a separate standalone workflow, not an engine in `translate`. Read [Speech engines](docs/guide/engines.md) for each model's behavior, supported options and constraints.

## Common commands

```bash
uv run translate DIR                                      # all stages and six core engines
uv run translate DIR --engines distil                     # optional Distil-Whisper only
uv run translate DIR --engines all                        # all seven registered engines
uv run translate DIR --engines qwen,granite41,parakeet    # choose a subset
uv run translate DIR --skip-engines whisper               # omit one engine
uv run translate DIR --steps preprocess                   # split tracks only
uv run translate DIR --steps compare,fuse                 # analyze existing engine output
uv run translate DIR --steps fuse --judge qwen --force    # re-fuse with another judge
uv run translate DIR --steps fuse --no-llm --force        # voting only
uv run translate DIR --device cpu                         # force CPU inference
uv run translate DIR --mic-track 0 --nvda-track 1 --force # custom stream mapping
uv run translate DIR --prompt "NVDA, JAWS, ARIA"           # vocabulary hint
```

The main command accepts a folder and scans it non-recursively. Engine scripts also accept individual recordings. Supported formats are MKV, MP4, MOV, WEBM, M4A, MP3, AAC, FLAC, OGG and OPUS.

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
  whisper/ qwen/ granite/ granite41/ parakeet/ kyutai/ [distil/ when selected]
                         per-engine JSON, merged TXT and SRT
  final/                 fused per-track JSON and decisions.json
  compare.md             human-readable comparison
  compare.json           machine-readable comparison
```

See [Output files](docs/guide/outputs.md) and [File formats](docs/reference/formats.md).

## Fusion and limitations

The two tracks are fused separately. Words are normalized, aligned to a medoid transcript, and grouped into disagreement regions. Each engine votes once per region. A strict majority wins. If no reading has more than half of the votes, the default judge (`ibm-granite/granite-4.0-micro`) scores the candidate readings. If its best option is below `--min-conf`, plurality and the configured engine priority resolve the region.

Fusion cannot detect errors shared by every engine. Two engines produce ties on every disagreement; three or more independent engines are more useful. Final timestamps are inherited from the engine with the most segments, not from a forced aligner. Review important output against the source recording.

## Dictionary support

Put one vocabulary term per line in the repository-root `.dictionary` file. The default pipeline converts it to a comma-separated prompt for Whisper (`prompt_ids`), Distil-Whisper (the same Whisper initial-prompt path), Qwen3-ASR (`context`) and Granite Speech (a keyword list). Parakeet and Kyutai have no vocabulary input and skip the dictionary. Use `--prompt "NVDA, JAWS, ARIA"` to override the file for one run. Whisper-family prompts are capped at 224 tokens; long dictionaries are truncated, so put the most important terms first. A prompt biases spelling; it does not guarantee recognition.

## AMD GPU and tests

PyTorch engines use ROCm when a usable AMD GPU is detected. Recognized GPU/runtime failures can trigger CPU fallback; `--no-cpu-fallback` disables it. Parakeet is CPU-only. Verify the installation with `uv run scripts/check_rocm.py`. See [AMD GPU and ROCm](docs/hardware/rocm.md).

The smoke tests need no GPU, real model weights or whisper.cpp:

```bash
uv run python tests/smoke-test-python.py
bash tests/smoke-test.sh
```

They exercise orchestration and output behavior with synthetic media and stubs, not real model inference. See [Contributing and tests](docs/development/contributing.md).

## Documentation

- [Installation](docs/getting-started/installation.md) · [Quick start](docs/getting-started/quickstart.md)
- [Pipeline internals](docs/guide/pipeline.md) · [Codebase tour](docs/guide/codebase.md)
- [Model-by-model guide](docs/guide/engines.md) · [Fusion algorithm](docs/guide/fusion.md)
- [Comparison](docs/guide/comparing.md) · [Output files](docs/guide/outputs.md)
- [Configuration](docs/reference/configuration.md) · [Troubleshooting](docs/help/troubleshooting.md)

## License

See [LICENSE](LICENSE). Each model has its own license and usage conditions; check the relevant model card before redistributing weights or outputs.
