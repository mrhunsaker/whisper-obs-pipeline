# Quick start

This guide takes one OBS recording through the Python application, from isolated audio tracks to the final labelled transcript. It assumes you have completed [Installation](installation.md).

## 1. Record separate audio streams

The program expects the microphone and screen-reader audio to be recorded separately. The recommended OBS layout is "mix plus split":

| Audio stream (0-based) | Content | Used by the pipeline |
|---|---|---|
| 0 | Full mix, so the video sounds normal in any player | No. Never decoded |
| 1 | Microphone only | Yes, labelled `MRH` |
| 2 | Screen reader / desktop audio only | Yes, labelled `NVDA` |

See [Recording in OBS](../guide/obs-recording.md) for the complete setup and a short validation test. If your streams are ordered differently, pass `--mic-track` and `--nvda-track`.

## 2. Put recordings in a folder

```text
Windows:  C:\Users\you\Videos\recordings\
Linux:    ~/Videos/recordings/

    demo-one.mkv
    demo-two.mkv
```

The folder is processed non-recursively. Supported formats are MKV, MP4, MOV, WEBM, M4A, MP3, AAC, FLAC, OGG and OPUS.

## 3. See the plan first

```powershell
uv run translate "$HOME\Videos\recordings" --dry-run
```

On Linux, use `uv run translate ~/Videos/recordings --dry-run`.

The dry run prints the commands and stages without changing files or downloading models.

## 4. Run the pipeline

```powershell
uv run translate "$HOME\Videos\recordings"
```

On Linux, use `uv run translate ~/Videos/recordings`.

`translate` is defined in `pyproject.toml`; `uv run transcribe` is an alias. The default run uses seven core ASR engines: Whisper, Granite Speech 5.0, Granite Speech 4.1, Parakeet, Kyutai, Nemotron and native Qwen3-ASR. It then compares the outputs and fuses them using agreement voting, with Granite 4.0 micro as the default tie-break judge.

Distil-Whisper and Qwen3-ASR 0.6B are optional because they are closely related to default Whisper and Qwen checkpoints. Moonshine Base and SenseVoice Small are additional CPU-only optional engines using quantized ONNX models. Select any with `--engines distil`, `--engines qwen06`, `--engines moonshine` or `--engines sensevoice`, or include all with `--engines all`:

```bash
uv run translate ~/Videos/recordings --engines all
```

The first inference normally downloads each model's weights, configuration, tokenizer and processor assets into the Hugging Face cache. Later runs reuse those files. To prepare a machine for offline use, first complete `uv sync` (and install FFmpeg), then prefetch the exact ASR engines and fusion judge you plan to run while the machine is online:

```bash
# Seven default ASR engines + the default Granite fusion judge
uv run translate --download-models

# All eleven registered engines, including the four optional engines, + Qwen3-1.7B fusion judge
uv run translate --download-models --engines all --judge qwen

# Compact Qwen3-ASR 0.6B only, without a fusion judge
uv run translate --download-models --engines qwen06 --no-judge

# CPU-only mobile/edge models only, without a fusion judge
uv run translate --download-models --engines moonshine,sensevoice --no-judge
```

After the downloads complete, disconnect from the network and run:

```bash
uv run translate ~/Videos/recordings --offline
```

`--offline` sets Hugging Face offline environment flags before model subprocesses start. It will not download missing files: model loading fails if the selected checkpoint, tokenizer or processor is absent from the cache. The download command covers Parakeet through `onnx-asr`; Moonshine and SenseVoice download only the int8 ONNX model files and tokens needed by sherpa-onnx.

To store models on a secondary drive, use the same cache path for both prefetch and inference:

```bash
uv run translate --download-models --model-cache /data/wop-models
uv run translate ~/Videos/recordings --offline --model-cache /data/wop-models
```

On PowerShell, use a Windows path such as `D:\ModelCache\whisper-obs-pipeline`. If omitted, the Hugging Face cache under your user profile is used. Keep the entire cache directory, including its `hub` subdirectory and metadata, when backing it up or moving it. `--no-llm` during prefetch skips the fusion judge; do this only if you will also run inference with `--no-llm`. Completed recording outputs are skipped on later runs; use `--force` to regenerate.

## 5. Understand the output

For `demo-one.mkv`:

```text
demo-one.mkv
demo-one.mp4                 optional playback remux
demo-one.final.txt           final labelled transcript
demo-one.final.srt           matching timed captions
demo-one/
  audio/mic.wav              16 kHz mono microphone audio
  audio/nvda.wav             16 kHz mono screen-reader audio
  whisper/ granite/ granite41/ parakeet/ kyutai/ nemotron/ qwen/
                             per-engine JSON, TXT and SRT
  distil/                     present only when selected
  qwen06/                     present only when selected
  moonshine/                  present only when selected
  sensevoice/                 present only when selected
  final/decisions.json        audit of disagreement decisions
  compare.md                  human-readable comparison
  compare.json                machine-readable comparison
  excluded_lines.json         deterministic hallucination-filter audit
```

Fusion runs a deterministic hallucination filter before voting/judging and again after fusion, even when `--no-llm` is used. It excludes segments with long repeated-character runs, repeated words or phrases, or dense dictionary echoes. Review `excluded_lines.json` for every exclusion. If the post-fusion pass removes a segment, the final TXT begins with a manual-review warning; the SRT does not. See [Fusing transcripts](../guide/fusion.md) for exact thresholds and warning behavior.

Read [Output files](../guide/outputs.md) for the full directory tree and [Fusing transcripts](../guide/fusion.md) to understand how final words are selected.

## Dictionary / vocabulary hints

Create a repository-root `.dictionary` file with one term per line:

```text
# Product names, screen-reader terms and specialist vocabulary
NVDA
JAWS
ARIA
WebAIM
```

Whisper and Distil-Whisper encode these terms as Whisper initial-prompt IDs; Qwen 1.7B and 0.6B receive free-form vocabulary context; Granite inserts them into its keyword list. Whisper-family prompts are limited to 224 tokens, so put the most important entries first. Parakeet, Kyutai, Nemotron, Moonshine and SenseVoice do not accept a vocabulary prompt and skip the dictionary.

Override the file for one run with `--prompt`, or choose another file with `--dictionary`:

```bash
uv run translate ~/Videos/recordings --prompt "NVDA, JAWS, ARIA"
uv run translate ~/Videos/recordings --dictionary ~/terms/project-vocabulary.txt
uv run translate ~/Videos/recordings --engines distil
```

A dictionary is a spelling/context hint, not a guarantee that a model will recognize every term. The root `.dictionary` also supplies terms to the independent fusion filter's dense dictionary-echo rule; a custom `--dictionary` or `--prompt` override changes the ASR hint, not the filter's root dictionary.

## Common variations

Run a subset of the core engines:

```bash
uv run translate ~/Videos/recordings --engines sensevoice,granite41,parakeet,kyutai
```

Only split the audio, so you can verify track isolation before a long inference run:

```bash
uv run translate ~/Videos/recordings --steps preprocess
```

Re-fuse existing transcripts with a different decision-making model:

```bash
uv run translate ~/Videos/recordings --steps fuse --judge qwen --force
```

Run on CPU only:

```bash
uv run translate ~/Videos/recordings --device cpu
```

Choose a GPU on a hybrid laptop:

```bash
uv run translate ~/Videos/recordings --gpu-index 0 --hsa-override 11.0.0
```

Use `--hsa-override` only when ROCm does not recognize your GPU architecture; see [AMD GPU and ROCm](../hardware/rocm.md).

## If the labels are swapped

If `[MRH]` text is actually the screen reader, swap the stream indexes. The audio is re-split when the mapping changes:

```bash
uv run translate ~/Videos/recordings --mic-track 2 --nvda-track 1 --force
```

## Next steps

- [Offline model setup](offline-models.md): prefetch model assets and run without network access
- [How the pipeline works](../guide/pipeline.md)
- [Speech engines](../guide/engines.md): model architecture, dictionary support and compatibility
- [Comparing engines](../guide/comparing.md): measure accuracy on your own audio with a reference transcript
- [Configuration](../reference/configuration.md): environment variables and model cache
