# The whisper.cpp shell script

`scripts/whisperCPPPipeline.sh` is the original pipeline: a single Bash script that batch-converts and transcribes media with [whisper.cpp](https://github.com/ggml-org/whisper.cpp). It still works on its own, and the Python `whispercpp` engine reproduces its speaker-split mode. Use the script directly if all you want is whisper.cpp output and have no use for the other engines.

!!! info "How it relates to the Python pipeline"
    `translate` (`run_all.py`) ports the script's conversion and merge steps to Python and calls `whisper-cli` itself, writing into `<name>/whispercpp/`. The shell script keeps its own behaviour: it writes beside the recording (`<name>.mic.wav`, `<name>.merged.txt`, and so on) and its track defaults are `--mic-track 0 --nvda-track 1`. With the recommended "mix plus split" OBS layout use `--mic-track 1 --nvda-track 2`, which are the Python pipeline's defaults.

## Requirements

| Tool | Used for |
|---|---|
| [whisper.cpp](../getting-started/whisper-cpp.md), built | transcription (`build/bin/whisper-cli`) |
| a Whisper model (`ggml-*.bin`) | split mode defaults to `ggml-large-v3.bin` |
| `ffmpeg` | audio extraction and MKV to MP4 remux |
| `python3` (standard library only) | merging the two transcripts in split mode |
| `bash` 4.4+, `find`, `xargs`, `realpath` | the script itself |

## Normal mode

One transcript per file. Convert video to WAV first if needed:

```bash
./scripts/whisperCPPPipeline.sh --convert \
  --folder-home ~/Videos/recordings \
  --whisper-home ~/whisper.cpp \
  --model ggml-medium.en.bin
```

Files that are already WAV are used as they are. Outputs are written next to each input (`name.txt`, `name.srt`, and so on).

## Speaker-split mode

For OBS recordings with the microphone and the desktop audio on separate tracks:

```bash
./scripts/whisperCPPPipeline.sh --split-speakers \
  --folder-home ~/Videos/recordings \
  --whisper-home ~/whisper.cpp \
  --mic-track 1 --nvda-track 2
```

For each recording:

1. ffmpeg writes `name.mic.wav` and `name.nvda.wav` in one pass.
2. whisper.cpp transcribes each separately (large-v3 unless you pass `--model`).
3. The transcripts are merged by start time into `name.merged.txt` and `name.merged.srt` with a label before each line.
4. The `.mkv` is remuxed to `.mp4` (turn off with `--no-mp4`).

| File | Contents |
|---|---|
| `name.merged.txt` | labelled lines, no timestamps |
| `name.merged.srt` | the same lines with timestamps |
| `name.mic.json`, `name.nvda.json` | per-channel transcripts with timestamps |
| `name.mic.wav`, `name.nvda.wav` | the separated audio |
| `name.split-tracks` | remembers which tracks were used, so changing them re-splits |
| `name.mp4` | remuxed copy of an `.mkv` (all audio tracks kept) |

`--outputs` is ignored in split mode, and bracketed annotations such as `[BLANK_AUDIO]` are dropped when merging.

**Which track is which.** `--mic-track` and `--nvda-track` are 0-based. With two or more audio streams (OBS tracks) they pick streams; with one stereo stream they pick channels (0 = left, 1 = right).

## Options

| Option | Description |
|---|---|
| `--folder-home PATH` | Folder containing the media or WAV files |
| `--whisper-home PATH` | whisper.cpp directory (must contain `build/bin/whisper-cli`) |
| `--model NAME` | Model filename in `<whisper-home>/models`, or a full path |
| `--convert` | Convert mp4, mkv, mov, webm, m4a, mp3, aac, flac, ogg and opus to 16 kHz mono WAV |
| `--split-speakers` | Speaker-split mode (implies `--convert` and `--to-mp4`) |
| `--mic-track N` / `--nvda-track N` | Which stream or channel is the mic / the desktop audio (default 0 / 1) |
| `--mic-label TEXT` / `--nvda-label TEXT` | Labels in the merged transcript (default `MRH` / `NVDA`) |
| `--to-mp4` / `--no-mp4` | Remux `.mkv` to `.mp4` without re-encoding / turn that off |
| `--prompt` | After model selection, ask for an initial prompt to pass to whisper |
| `--language LANG` | Language code, or `auto` (default `en`) |
| `--device N` | GPU device index (default: whisper.cpp's default) |
| `--no-gpu` | Force CPU-only inference |
| `--threads N` | CPU threads |
| `--beam-size N` | Beam size; `1` is much faster and lighter than the default 5 |
| `--vad-model PATH` | Enable voice activity detection with this model |
| `--outputs LIST` | Normal mode only: any of `txt,srt,vtt,json,json-full,csv,lrc,words` |
| `--font-path PATH` | Font for the `words` output |
| `--jobs N` | Parallel ffmpeg conversions (default: up to 4) |
| `--force` | Redo conversions and transcripts even if outputs exist |
| `-h`, `--help` | Show help |

The `words` output is whisper.cpp's karaoke-script feature (`.wts`). It needs a font, and the script skips it with a warning if the font file is not found.

If you leave out `--folder-home` or `--whisper-home`, the script asks for them. Without `--split-speakers` and `--model`, it shows a menu of the models you have downloaded.

## Tips

- **Use a VAD model in split mode.** Each channel is silent while the other speaker talks, and Whisper tends to invent text on silence. If a Silero model such as `ggml-silero-v5.1.2.bin` is in `<whisper-home>/models`, the script uses it automatically.
- **The prompt is a vocabulary hint, not an instruction.** `--prompt` is good for names and jargon (`NVDA, JAWS, ARIA`). It will not reliably make Whisper insert speaker labels; that is what split mode is for.
- **Faster runs:** use `ggml-large-v3-turbo.bin` and/or `--beam-size 1`.
- **Re-runs are cheap.** Finished conversions and transcripts are skipped unless the input is newer, the track mapping changed, or you pass `--force`.
- **One failed file does not stop the batch.** The script prints a summary and exits non-zero if anything failed.

## Limitations

- Split mode needs the sources on **separate tracks or channels** at recording time. A recording mixed into one track cannot be separated afterward.
- If the desktop audio leaks into the mic (speakers instead of headphones), the same speech appears under both labels.
- Anything else you put on the mic or desktop track is transcribed under that label.
- Timestamps are segment-level. Overlapping speech from both sources is interleaved by start time.
