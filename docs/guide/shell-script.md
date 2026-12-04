# The whisper.cpp shell script

`scripts/whisperCPPPipeline.sh` is the original standalone Bash application. It uses an installed [whisper.cpp](https://github.com/ggml-org/whisper.cpp) build to convert and transcribe media. It remains useful when you want a lightweight whisper.cpp-only workflow.

**This script is separate from the Python `translate` application.** It is not one of the eleven registered Python engines, and `translate` does not invoke it. The Python pipeline has its own engine wrappers and does not require whisper.cpp.

## Requirements

| Tool | Purpose |
|---|---|
| Bash 4.4+ and standard command-line utilities | Run the script |
| ffmpeg | Extract streams, convert audio and optionally remux MKV to MP4 |
| Python 3 | Merge speaker-split JSON into labelled TXT/SRT; standard library only |
| Built whisper.cpp checkout | Provides `build/bin/whisper-cli` |
| Downloaded ggml model | Model weights, for example `ggml-large-v3.bin` |

See [Building whisper.cpp](../getting-started/whisper-cpp.md).

## Normal mode

Normal mode transcribes media files individually. Example:

```bash
./scripts/whisperCPPPipeline.sh --convert \
  --folder-home ~/Videos/recordings \
  --whisper-home ~/whisper.cpp \
  --model ggml-medium.en.bin
```

Outputs are written beside each input. Use `--outputs` to select whisper.cpp output formats.

## Speaker-split mode

For OBS recordings with microphone and desktop audio on separate streams:

```bash
./scripts/whisperCPPPipeline.sh --split-speakers \
  --folder-home ~/Videos/recordings \
  --whisper-home ~/whisper.cpp \
  --mic-track 1 --nvda-track 2
```

The script extracts both tracks, transcribes them separately, merges segments by start time, and writes labelled transcript/caption files. It also remuxes MKV to MP4 unless disabled.

| Output | Meaning |
|---|---|
| `name.mic.wav`, `name.nvda.wav` | Extracted mono WAV tracks |
| `name.mic.json`, `name.nvda.json` | Per-track whisper.cpp JSON |
| `name.merged.txt` | Labelled transcript, no timestamps |
| `name.merged.srt` | Labelled SRT captions |
| `name.split-tracks` | Stream/channel mapping marker |
| `name.mp4` | Optional remuxed playback copy |

Track indexes are zero-based. When the source has multiple audio streams, the options select streams; for one stereo stream they select channels (0 left, 1 right). The standalone script's default indexes are 0 and 1. For the recommended mix-plus-split OBS layout, pass 1 and 2.

## Options

Run `./scripts/whisperCPPPipeline.sh --help` for the authoritative list. Common options include:

| Option | Purpose |
|---|---|
| `--folder-home PATH` | Folder containing media |
| `--whisper-home PATH` | whisper.cpp checkout containing `build/bin/whisper-cli` |
| `--model NAME` | ggml model filename or full path |
| `--convert` | Convert supported media to 16 kHz mono WAV |
| `--split-speakers` | Split microphone and desktop sources and merge their outputs |
| `--mic-track N`, `--nvda-track N` | Select source stream or channel |
| `--mic-label TEXT`, `--nvda-label TEXT` | Labels in merged output |
| `--to-mp4`, `--no-mp4` | Enable/disable MKV remux |
| `--language LANG` | Language code or `auto` |
| `--device N`, `--no-gpu` | whisper.cpp device selection |
| `--threads N`, `--beam-size N` | Inference controls |
| `--vad-model PATH` | Voice activity detection model |
| `--force` | Reprocess completed outputs |

The `--outputs` option applies to normal mode; split mode writes the fixed JSON/TXT/SRT set. See the script help for all flags and defaults.

## Tips and limitations

- Use a Silero VAD model in split mode to avoid transcribing silence on the inactive channel.
- A prompt is a vocabulary/spelling hint, not a reliable instruction channel.
- The script cannot separate sources that were already mixed into one mono stream.
- Microphone bleed duplicates screen-reader speech across labels.
- Segment timestamps are not word-level forced alignment.
- Existing outputs are skipped unless stale, the track mapping changes or `--force` is supplied.
