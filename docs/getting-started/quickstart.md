# Quick start

This walks through one recording, from OBS to a final transcript. It assumes you finished [Installation](installation.md).

## 1. Record with separate tracks

OBS must store the microphone and the screen reader on separate audio tracks. The pipeline expects the layout this project recommends, "mix plus split":

| Audio stream (0-based) | Content | Used by the pipeline |
|---|---|---|
| 0 | Full mix, so the video sounds normal in any player | No. Never decoded |
| 1 | Microphone only | Yes, labelled `MRH` |
| 2 | Screen reader (desktop audio) only | Yes, labelled `NVDA` |

[Recording in OBS](../guide/obs-recording.md) shows how to set this up and how to test it in ten seconds.

## 2. Put recordings in a folder

```text
~/Videos/recordings/
    2026-10-24 12-25-06.mkv
    2026-10-25 09-02-41.mkv
```

The folder is processed non-recursively. Besides `.mkv`, these are also accepted: `.mp4 .mov .webm .m4a .mp3 .aac .flac .ogg .opus`.

## 3. See the plan first (optional)

```bash
uv run translate ~/Videos/recordings --whisper-home ~/whisper.cpp --dry-run
```

`--dry-run` prints every command it would run and changes nothing.

## 4. Run everything

```bash
uv run translate ~/Videos/recordings --whisper-home ~/whisper.cpp
```

`translate` is the command defined in the project's `pyproject.toml` (`uv run transcribe` is an alias). With no other options it runs **all seven engines** and uses **Granite 4.0 micro** as the decision-making model for the fusion step.

You will see progress like this. It is abbreviated, and the device name, timings and counts are illustrative, not measured:

```text
[run_all] 2 recording(s) in /home/you/Videos/recordings: 2026-10-24 12-25-06.mkv, 2026-10-25 09-02-41.mkv
[run_all] == 1/4 preprocess: split audio tracks + remux mkv to mp4
[preprocess] splitting 2026-10-24 12-25-06.mkv (3 audio streams: mic=a:1, nvda=a:2)
[run_all] == 2/4 transcribe: whispercpp, whisper, qwen, granite, granite41, parakeet, kyutai
[run_all] -- qwen: Qwen3-ASR 1.7B
[pipeline] GPU: AMD Radeon RX 7700S (ROCm/HIP 6.3...)
[pipeline] loaded Qwen/Qwen3-ASR-1.7B on cuda in 9.4s
[pipeline] [MRH] 612s of audio, 301s speech in 24 chunk(s)
...
[run_all] == 3/4 compare engines
[run_all] == 4/4 fuse: agreement vote + LLM tie-breaks -> <name>.final.txt
[fuse] 2026-10-24 12-25-06.mkv [MRH]: fusing 7 engine(s): granite41, qwen, ...
[fuse] 2026-10-24 12-25-06.mkv [MRH]: 38 disagreement region(s) {'majority': 31, 'llm': 5, 'fallback-plurality': 2}
[run_all] == summary
```

The first run is the slowest because every model downloads once. Re-running is cheap: finished work is skipped.

## 5. Read the results

Beside each recording you now have:

```text
2026-10-24 12-25-06.final.txt     the transcript you want
2026-10-24 12-25-06.final.srt     the same, as captions
2026-10-24 12-25-06.mp4           playback copy
2026-10-24 12-25-06/              everything else
```

Open the transcript:

```bash
less "$HOME/Videos/recordings/2026-10-24 12-25-06.final.txt"
```

To see what each engine heard, or why the fusion chose a word, look inside the recording's folder: [Output files](../guide/outputs.md) describes every file.

## Common variations

Run a subset of engines (faster, and it needs less disk):

```bash
uv run translate ~/Videos/recordings --engines qwen,granite41,parakeet,kyutai
```

Only split the audio (useful to check that the tracks are right before a long run):

```bash
uv run translate ~/Videos/recordings --steps preprocess
```

Re-fuse with a different decision-making model (the default is Granite 4.0 micro), without re-transcribing anything:

```bash
uv run translate ~/Videos/recordings --steps fuse --judge qwen --force
```

Run on the CPU only:

```bash
uv run translate ~/Videos/recordings --device cpu
```

Use the discrete GPU on a laptop that also has an integrated one:

```bash
uv run translate ~/Videos/recordings --gpu-index 0 --hsa-override 11.0.0
```

(`--hsa-override` is only needed if ROCm does not list your GPU; see [AMD GPU and ROCm](../hardware/rocm.md).)

## If the labels are swapped

If `[MRH]` text is really the screen reader, your track numbers are reversed for this file. Re-run with the numbers swapped; the audio is re-split automatically because the track mapping changed:

```bash
uv run translate ~/Videos/recordings --mic-track 2 --nvda-track 1 --force
```

## Next steps

- [How the pipeline works](../guide/pipeline.md)
- [Speech engines](../guide/engines.md): what each one is and when it might fail
- [Comparing engines](../guide/comparing.md): measure them on your own audio with a reference transcript
