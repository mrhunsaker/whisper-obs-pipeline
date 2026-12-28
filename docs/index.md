# whisper-obs-pipeline

**A local, multi-engine transcription pipeline for recordings with separate microphone and screen-reader audio.**

This project is designed for software demonstrations in which a person speaks while a screen reader such as NVDA reads interface content aloud. It preserves the two sources as separate labelled transcript streams, then merges them by timestamp into one transcript and one SubRip caption file.

```text
[MRH] I am opening the settings page.
[NVDA] Heading level one, Settings.
[NVDA] Button, Save.
[MRH] I will change the first option.
```

The Python application registers eleven speech-recognition engines: seven core engines run by default, with optional Distil-Whisper, Qwen3-ASR 0.6B, Moonshine and SenseVoice available. Distil-Whisper and Qwen3-ASR 0.6B are related to default Whisper and Qwen checkpoints and are excluded from default fusion votes; Moonshine and SenseVoice are optional CPU-only ONNX models for edge/mobile-style inference. The engines are run independently, compared, and fused by word-level agreement. A small language model is used only to choose between competing engine-produced readings when voting cannot decide. The original whisper.cpp Bash pipeline remains available as a separate, standalone workflow.

## Start here

1. [Installation](getting-started/installation.md) — install Python, dependencies and ffmpeg.
2. [Quick start](getting-started/quickstart.md) — record correctly in OBS and run your first folder.
3. [Offline model setup](getting-started/offline-models.md) — prefetch model assets and run without network access.
4. [Recording in OBS](guide/obs-recording.md) — understand stream numbering and verify track isolation.
5. [How the pipeline works](guide/pipeline.md) — follow a recording through every stage.
6. [Speech engines](guide/engines.md) — understand every ASR model, its runtime and its limitations.
7. [Fusing transcripts](guide/fusion.md) — understand how the final words are selected.
8. [Output files](guide/outputs.md) and [file formats](reference/formats.md) — inspect every generated artifact.

## What the application does

| Stage | Purpose | Main output |
|---|---|---|
| Preprocess | Extract the microphone and screen-reader streams as 16 kHz mono WAV files; optionally remux MKV to MP4 without re-encoding | `<recording>/audio/mic.wav`, `nvda.wav` |
| Transcribe | Run selected engines sequentially, one process per engine | `<recording>/<engine>/` |
| Compare | Calculate reference accuracy when ground truth exists, otherwise inter-engine disagreement | `compare.md`, `compare.json` |
| Fuse | Deterministically filter suspicious segments before alignment, vote on disagreements, optionally invoke the constrained LLM judge, then validate fused segments again | `<name>.final.txt`, `<name>.final.srt`, `final/decisions.json`, `excluded_lines.json` |

The default OBS mapping is zero-based: stream 0 is the playback mix and is not decoded; stream 1 is the microphone; stream 2 is desktop/screen-reader audio. If your recording has a different layout, change `--mic-track` and `--nvda-track`.

## The seven default Python ASR engines

| Output tag | Model | Runtime | GPU support in this project |
|---|---|---|---|
| `whisper` | OpenAI Whisper large-v3 | Transformers + PyTorch | ROCm GPU, CPU fallback |
| `granite` | IBM Granite Speech 5.0 2B | Transformers | ROCm GPU, CPU fallback |
| `nemotron` | NVIDIA Nemotron 3.5 ASR 0.6B | Transformers 5.13+ | ROCm/CPU (not model-tested) |
| `qwen` | Qwen3-ASR 1.7B HF | Transformers 5.13+ (native) | PyTorch ROCm/HIP, BF16 + SDPA; target unvalidated |
| `qwen06` (optional) | Qwen3-ASR 0.6B HF | Transformers 5.13+ (native) | Same ROCm/HIP + BF16 + SDPA path; target unvalidated |
| `granite41` | IBM Granite Speech 4.1 2B | Transformers | ROCm GPU, CPU fallback |
| `parakeet` | NVIDIA Parakeet TDT 0.6B v2 | `onnx-asr` / ONNX Runtime | CPU only |
| `kyutai` | Kyutai STT 2.6B English | Transformers + PyTorch | ROCm GPU, CPU fallback |
| `distil` (optional) | Distil-Whisper large-v3, English-only | Transformers + PyTorch | ROCm GPU, CPU fallback |
| `moonshine` (optional) | Moonshine Base English, int8 ONNX | sherpa-onnx | CPU only |
| `sensevoice` (optional) | SenseVoice Small, int8 ONNX; English, Chinese, Cantonese, Japanese, Korean | sherpa-onnx | CPU only |

These are the seven default engines registered for `translate`. Four additional engines are optional: `distil` and `qwen06` are related to default Whisper and Qwen checkpoints; `moonshine` and `sensevoice` are compact CPU-only ONNX models intended for edge/mobile use. Select them with `--engines distil`, `--engines qwen06`, `--engines moonshine` or `--engines sensevoice`, or run all eleven with `--engines all`. Fun-ASR-Nano was removed after the configured checkpoint produced repetitive output in the target workload; its 800M MLT sibling is not a larger replacement. Qwen uses the native Transformers implementation and does not depend on the `qwen-asr` package. Moonshine and SenseVoice use the separate `sherpa-onnx` CPU runtime and are not loaded onto the AMD GPU. The original whisper.cpp implementation is not one of the eleven registered Python engines; it is a separate shell program documented in [The whisper.cpp shell script](guide/shell-script.md).

## Important characteristics

- **Local processing.** Audio is processed on your machine. Model weights are downloaded from Hugging Face on first use and cached; no remote transcription service is part of the pipeline. Use `--download-models` to prefetch the selected ASR engines and fusion judge, then `--offline` to prohibit model downloads during inference.
- **Track isolation.** Both source tracks are extracted once and reused, so every engine receives the same WAV samples.
- **Speech-focused chunks.** An energy-based detector removes long quiet regions and packs speech into model-sized chunks.
- **Fault isolation.** Engines run in separate processes. A failed engine normally does not prevent later engines from running.
- **Resume support.** Completed outputs are skipped when their completion marker is newer than the source. Use `--force` to redo work.
- **Auditable fusion and filtering.** Every disagreement, candidate reading, vote and decision is recorded in JSON. Deterministic pre-fusion and post-fusion exclusions are recorded in `excluded_lines.json`.
- **Independent hallucination filter.** Fixed text-pattern checks run before LLM judging and again after fusion; they do not load or call an LLM.
- **No invented fusion text.** The judge can select an engine's candidate reading; it cannot author a new transcript passage.

## Choose a guide by task

- [Installation](getting-started/installation.md) and [Quick start](getting-started/quickstart.md)
- [Model-by-model guide](guide/engines.md)
- [Pipeline internals](guide/pipeline.md) and [Codebase tour](guide/codebase.md)
- [Comparison and accuracy evaluation](guide/comparing.md)
- [Fusion algorithm and tuning](guide/fusion.md)
- [Configuration and environment variables](reference/configuration.md)
- [Command-line reference](reference/cli.md)
- [Troubleshooting](help/troubleshooting.md) and [FAQ](help/faq.md)
- [AMD GPU / ROCm setup](hardware/rocm.md)
- [Development, tests and extension points](development/contributing.md)

## Project scope and limitations

The application does not perform speaker diarization inside a single mixed track. It relies on the recording having separate audio streams for the microphone and screen reader. It does not guarantee a correct transcript: ASR systems can share errors, synthetic speech can be difficult, and the energy detector can omit quiet speech. The comparison report is a measure of agreement unless a reference transcript is supplied. Always review important output against the recording.

For a complete walkthrough, begin with [Installation](getting-started/installation.md).


## Complete model and workflow references

For a complete offline installation, prefetch every registered ASR model and the chosen fusion judge while online:

```bash
uv run translate --download-models --engines all --judge qwen
```

On AMD ROCm, prefix the command with `uv run --extra rocm`. At inference, keep the same engine and judge selection and add `--offline`. The default downloader selection is intentionally limited to the seven default engines; `--engines all` adds Distil-Whisper, Qwen3-ASR 0.6B, Moonshine Base and SenseVoice Small. See [Offline model setup](getting-started/offline-models.md).

The complete reference set includes:

- [Model-by-model descriptions and runtime map](guide/engines.md)
- [End-to-end pipeline and artifact lifecycle](guide/pipeline.md)
- [Fusion decision flow and audit trail](guide/fusion.md)
- [Model, dependency and external-tool licenses](reference/licenses.md)
