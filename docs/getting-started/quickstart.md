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

`translate` is defined in `pyproject.toml`; `uv run transcribe` is an alias. The default run uses seven core ASR engines: Whisper, Granite Speech 5.0, Granite Speech 4.1, Parakeet, Kyutai, Fun-ASR-Nano and Nemotron. It then compares the outputs and fuses them using agreement voting, with Granite 4.0 micro as the default tie-break judge.

Distil-Whisper large-v3 is registered as an optional eighth engine. It is derived from Whisper large-v3, so it is not enabled by default: counting it as another routine vote would give the Whisper family disproportionate weight. Include it with:

```bash
uv run translate ~/Videos/recordings --engines all
```

The first run downloads model weights and processor files. Subsequent runs reuse the Hugging Face cache. You can pre-download the selected engines and the fusion judge before taking the machine offline:

```bash
uv run translate --download-models
uv run translate --download-models --engines all --judge qwen
```

Then run without network access:

```bash
uv run translate ~/Videos/recordings --offline
```

Use `--model-cache /path/to/model-cache` with both commands to keep the shared cache on a drive with sufficient space. The default is the Hugging Face cache under your user profile. The download command includes the default fusion judge; `--no-llm` omits it. Parakeet is warmed through its ONNX-ASR loader so its assets are cached too. Completed outputs are skipped; use `--force` to regenerate.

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
  whisper/ granite/ granite41/ parakeet/ kyutai/ funasr/ nemotron/
                             per-engine JSON, TXT and SRT
  distil/                     present only when selected
  final/decisions.json        audit of disagreement decisions
  compare.md                  human-readable comparison
  compare.json                machine-readable comparison
```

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

Whisper and Distil-Whisper encode these terms as Whisper initial-prompt IDs; Fun-ASR passes them as contextual prompt text and keywords; Granite inserts them into its keyword list. Whisper-family prompts are limited to 224 tokens, so put the most important entries first. Parakeet and Kyutai do not accept a vocabulary prompt and skip the dictionary.

Override the file for one run with `--prompt`, or choose another file with `--dictionary`:

```bash
uv run translate ~/Videos/recordings --prompt "NVDA, JAWS, ARIA"
uv run translate ~/Videos/recordings --dictionary ~/terms/project-vocabulary.txt
uv run translate ~/Videos/recordings --engines distil
```

A dictionary is a spelling/context hint, not a guarantee that a model will recognize every term.

## Common variations

Run a subset of the core engines:

```bash
uv run translate ~/Videos/recordings --engines funasr,granite41,parakeet,kyutai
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

- [How the pipeline works](../guide/pipeline.md)
- [Speech engines](../guide/engines.md): model architecture, dictionary support and compatibility
- [Comparing engines](../guide/comparing.md): measure accuracy on your own audio with a reference transcript
- [Configuration](../reference/configuration.md): environment variables and model cache
