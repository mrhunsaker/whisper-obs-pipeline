# How the pipeline works

`translate` (the command defined in `pyproject.toml`; it runs `run_all.py`, and `uv run transcribe` is an alias) is a thin conductor. Each step is also a standalone script, so you can run, debug or replace any part on its own.

## Overview

The data flows in one direction, and every box writes files that the next box reads:

1. The **recording** (an OBS multitrack file) goes into **preprocess**.
2. Preprocess writes `mic.wav` and `nvda.wav`.
3. Each **engine** reads those two WAVs and writes its own sub folder of results.
4. **Compare** reads all engine folders and writes a report.
5. **Fuse** reads all engine folders and writes the final transcript beside the recording.

```mermaid
flowchart LR
    R[Recording .mkv] --> P[1 Preprocess]
    P --> W[audio/mic.wav and nvda.wav]
    W --> E1[whispercpp]
    W --> E2[whisper]
    W --> E3[qwen]
    W --> E4[granite / granite41]
    W --> E5[parakeet]
    W --> E6[kyutai]
    E1 & E2 & E3 & E4 & E5 & E6 --> C[3 Compare]
    E1 & E2 & E3 & E4 & E5 & E6 --> F[4 Fuse]
    C --> CR[compare.md]
    F --> FT[name.final.txt and .srt]
```

*The diagram repeats the numbered list above; nothing in it is missing from the text.*

## Step 1: Preprocess

Implemented in `scripts/preprocess.py`, a Python port of the conversion steps in `whisperCPPPipeline.sh`.

**Finding the tracks.** The script counts audio streams using ffmpeg only (a stream "exists" if mapping it works). It does not use `ffprobe`, which can fail on files whose video decoder is unavailable.

**Splitting.** Depending on what it finds:

| File has | What happens |
|---|---|
| Two or more audio streams (OBS tracks) | `--mic-track` and `--nvda-track` select streams. Only those two are mapped, so ffmpeg never decodes the others. With the recommended layout, stream 0 (the mix) is not touched |
| One multi-channel stream | The two numbers select channels instead (0 = left, 1 = right), as in the shell script |
| One mono stream, or no audio | An error: the sources cannot be separated |

Both outputs are 16 kHz mono 16-bit PCM WAV, written in one ffmpeg pass to `<name>/audio/mic.wav` and `nvda.wav`. A small file `<name>/audio/split-tracks` records which tracks were used, for example `mic=1 nvda=2`.

**Skipping.** The split is skipped when both WAVs exist, are newer than the recording, and the marker file matches the requested tracks. Changing `--mic-track` or `--nvda-track` therefore re-splits automatically.

**Remuxing.** `.mkv` files are copied to `.mp4` without re-encoding, keeping every video and audio track, with the index moved to the front for easy playback. If an audio codec cannot live in MP4 (PCM, for example), the audio is re-encoded to AAC at 192 kb/s and the video is still copied untouched. The `.mkv` is always kept. Disable with `--no-mp4`.

**Media types.** `.mp4 .mkv .mov .webm .m4a .mp3 .aac .flac .ogg .opus`. An `.mp4` that sits next to an `.mkv` of the same name is treated as that file's remux and skipped.

## Step 2: Transcribe

Each engine runs as a separate process, one after the other. That frees GPU memory completely between models, and a crash in one engine cannot affect the others.

### Only speech goes to the model

Before any model sees audio, `common.segment_speech` finds the speech with a simple energy detector. This matters because each track is silent while the other speaker talks, and speech models tend to invent text on silence.

1. The audio is cut into 30 ms frames and the energy of each is computed.
2. A frame counts as speech if it is louder than `max(--silence-db, noise floor + 10 dB)`. The noise floor is the 10th percentile of frame energies, so a noisy microphone adapts automatically. `--silence-db` defaults to −50 dBFS.
3. Speech runs separated by pauses shorter than `--min-gap-s` (0.5 s) are joined. Runs shorter than 0.2 s are dropped as clicks. Each region gets 0.15 s of padding.
4. Neighbouring regions are packed into chunks of about `--target-s` seconds (default 15), always cutting at a pause. A region longer than the model's hard limit (`--chunk-s`) is split at its quietest point.

The result: the models receive only chunks that contain speech, and each chunk's start and end give the transcript its timestamps.

!!! tip "Timestamp precision"
    Most engines return one text per chunk, so the merged transcript can be no finer than the chunk length. A smaller `--target-s` (for example 8) gives finer interleaving of `[MRH]` and `[NVDA]` lines. A larger one gives the model more context per call. Whisper returns its own sub-segment timestamps, and the fusion step borrows the timing of whichever engine has the finest segments.

### Device selection and fallback

For PyTorch engines, `common.Engine`:

1. Picks the GPU if PyTorch can see one (ROCm builds report GPUs through the `cuda` API) and the model supports it; otherwise the CPU. It logs the GPU name and warns loudly if the installed PyTorch is not a ROCm build.
2. Loads the model. If loading fails, it falls back to the CPU.
3. Runs each chunk. On an "out of memory" error it clears the cache and retries once. On any other GPU error, or a second out-of-memory, it reloads the model on the CPU and retries the same chunk. The fallback is sticky for the rest of that run.

The result files record the final device and whether a fallback happened (`pipeline.device`, `pipeline.fell_back_to_cpu`). Pass `--no-cpu-fallback` to get an exception instead.

Parakeet runs through ONNX Runtime and is always on the CPU. The whisper.cpp engine uses whichever GPU backend your whisper.cpp build has.

### Outputs

Each engine writes four files into `<name>/<engine>/` in whisper.cpp's split-mode shapes. See [Output files](outputs.md) and [File formats](../reference/formats.md).

### Skipping and forcing

An engine skips a recording when `<name>/<engine>/<name>.merged.txt` exists, is not empty, and is newer than the recording. That file is written last, so it doubles as a "finished" marker: an interrupted run leaves no marker and is redone. `--force` redoes everything, including the audio split.

## Step 3: Compare

`scripts/compare_models.py` loads every engine folder of a recording, normalises the text, and writes `<name>/compare.md` and `compare.json`. See [Comparing engines](comparing.md).

## Step 4: Fuse

`scripts/fuse_transcripts.py` aligns all engines word by word, votes, and uses a small LLM only for contested spots. See [Fusing transcripts](fusion.md).

## Running the steps individually

| To do this | Run |
|---|---|
| Split audio only | `uv run translate DIR --steps preprocess` |
| One engine | `uv run scripts/qwen_pipeline.py DIR` (see [Command-line options](../reference/cli.md)) |
| One engine, tagged differently | `uv run scripts/granite_pipeline.py DIR --tag granite41 --model-id ibm-granite/granite-speech-4.1-2b` |
| Compare only | `uv run scripts/compare_models.py DIR` |
| Fuse only | `uv run scripts/fuse_transcripts.py DIR` |

Every engine script preprocesses what it needs, so you can run one without running `translate` first.

## Error handling

- A failing recording does not stop the others in the same engine run; the script prints a summary and exits with status 1 if anything failed.
- A failing engine does not stop the other engines in `translate`. Use `--stop-on-error` to change that.
- `translate` exits 0 on success, 1 if any step reported a problem, and 2 for a usage error (unknown engine, bad folder).
