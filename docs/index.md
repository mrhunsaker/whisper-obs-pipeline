# whisper-obs-pipeline

I record software demos in which two voices speak at once: mine, and a screen reader (NVDA) announcing what is on screen. Both need to be in the transcripts and captions, and each needs a label, so a reader can tell what I said from what the screen reader announced. This project records the two voices on separate tracks in OBS, transcribes each track on its own, and merges them by time into one labelled transcript and caption file:

```text
[MRH] Okay, I'm starting on the worksheet now.
[NVDA] Heading level one, Beginning Worksheet.
[NVDA] Link, Question one.
[MRH] Let me open the first question.
```

It started as a single Bash script around [whisper.cpp](https://github.com/ggml-org/whisper.cpp). It has since grown into a pipeline that runs **seven speech-recognition engines** on an AMD GPU, compares them, and produces one final transcript by **agreement voting**, with a small Qwen or Granite language model deciding only the spots where the engines genuinely cannot agree.

## What you get

For a recording named `2026-10-24 12-25-06.mkv`:

| File or folder | What it is |
|---|---|
| `2026-10-24 12-25-06.final.txt` | The fused final transcript, one `[LABEL] text` line per segment |
| `2026-10-24 12-25-06.final.srt` | The same lines as timed captions |
| `2026-10-24 12-25-06.mp4` | A playback copy of the recording (no re-encode, all audio tracks kept) |
| `2026-10-24 12-25-06/` | Everything else: the split audio, one sub folder of results per engine, the comparison report, and the audit trail of every decision the fusion made |

## The pipeline in four steps

1. **Preprocess.** Split the recording's audio tracks into one WAV for the microphone and one for the screen reader. The OBS playback mix on track 1 is never decoded.
2. **Transcribe.** Run every engine on both WAVs. Each engine writes to its own sub folder, in the same file formats whisper.cpp produces.
3. **Compare.** Score the engines against each other, or against a reference text if you supply one.
4. **Fuse.** Align all engines word by word, accept what they agree on, take a majority vote where they differ, and ask a small LLM to choose between the readings only when there is no majority.

One command does all of it:

```bash
uv run translate ~/Videos/recordings --whisper-home ~/whisper.cpp
```

## Where to go next

- New here? Start with [Installation](getting-started/installation.md), then the [Quick start](getting-started/quickstart.md).
- Setting up OBS? See [Recording in OBS](guide/obs-recording.md).
- Want to know why the final transcript says what it says? Read [Fusing transcripts](guide/fusion.md).
- Looking for a flag? See the [Command-line options](reference/cli.md).
- Something broke? See [Troubleshooting](help/troubleshooting.md).
- Using an AMD GPU (this project's main target)? See [AMD GPU and ROCm](hardware/rocm.md).

## Design principles

- **Everything runs locally.** No audio or text leaves your machine. Models are downloaded once from Hugging Face and cached.
- **AMD first, with a safety net.** Every PyTorch engine uses the ROCm GPU and falls back to the CPU automatically on a load failure, a HIP error or repeated out-of-memory.
- **Never waste work.** Finished steps are skipped on re-runs. Only speech is sent to the models. Only the two tracks that matter are decoded.
- **Show your reasoning.** The fusion step writes down every disagreement, who voted for what, and what decided it.
- **Plain, accessible output.** Plain text and SRT files, a documented JSON format, and a documentation site written to work well with screen readers.

## Project status

The preprocessing, engine orchestration, comparison and fusion logic are covered by an automated test that runs without a GPU or any model downloads. The model-specific loading code was written from the models' published documentation; the [Changelog](development/changelog.md) and [Troubleshooting](help/troubleshooting.md) pages list known limits. See the repository's `LICENSE` file for the licence.
