# File formats

Every engine, and the fusion step, writes the same shapes. They follow whisper.cpp's split-mode output so existing tooling keeps working.

## Engine JSON (`<name>.mic.json`, `<name>.nvda.json`)

whisper.cpp's `--output-json` layout, with one extra block. Fields marked *(pipeline)* are written by the Python engines; whisper.cpp's own files do not have them.

```json
{
  "model": {"type": "qwen", "id": "Qwen/Qwen3-ASR-1.7B"},
  "params": {"language": "en"},
  "result": {"language": "en"},
  "transcription": [
    {
      "timestamps": {"from": "00:00:03,120", "to": "00:00:09,840"},
      "offsets": {"from": 3120, "to": 9840},
      "text": " Okay, I'm starting on the worksheet now."
    }
  ],
  "pipeline": {
    "audio_s": 612.4,
    "speech_s": 301.2,
    "proc_s": 28.7,
    "rtf": 0.0469,
    "source_file": "2026-10-24 12-25-06.mkv",
    "audio_stream": 1,
    "label": "MRH",
    "device": "cuda",
    "fell_back_to_cpu": false
  }
}
```

| Field | Meaning |
|---|---|
| `transcription[].offsets.from` / `.to` | Segment start and end in **milliseconds** from the start of the recording. This is what the merge reads |
| `transcription[].timestamps` | The same times as `HH:MM:SS,mmm` strings |
| `transcription[].text` | The text, with a leading space as whisper.cpp writes it |
| `model.type`, `model.id` | The engine tag and model identifier *(pipeline)* |
| `pipeline.audio_s` | Length of the track in seconds *(pipeline)* |
| `pipeline.speech_s` | Seconds of audio that were actually sent to the model *(pipeline)* |
| `pipeline.proc_s`, `pipeline.rtf` | Processing time and real-time factor (`proc_s / audio_s`) *(pipeline)* |
| `pipeline.audio_stream` | Which audio stream of the recording this track came from *(pipeline)* |
| `pipeline.label` | The speaker label used in merged files *(pipeline)* |
| `pipeline.device` | `cuda` (the ROCm GPU) or `cpu`, at the end of the run *(pipeline)* |
| `pipeline.fell_back_to_cpu` | `true` if the GPU failed and the run continued on the CPU *(pipeline)* |

For the final result in `<name>/final/`, `pipeline` instead holds `label`, `fused_from` (the engines used), `judge` (the model id, or `null` with `--no-llm`) and `counts` (decisions per method).

Segments that are only an annotation, such as `[BLANK_AUDIO]`, are tolerated in whisper.cpp's files and dropped when merging or comparing.

## Merged text (`<name>.merged.txt`)

One line per segment, ordered by start time, the microphone first on ties:

```text
[MRH] Okay, I'm starting on the worksheet now.
[NVDA] Heading level one, Beginning Worksheet.
```

Whitespace inside a segment is collapsed to single spaces. The label is `--mic-label` / `--nvda-label` (default `MRH` and `NVDA`).

## Merged captions (`<name>.merged.srt`)

Standard SRT: a number, a time range, the labelled line, a blank line.

```text
1
00:00:03,120 --> 00:00:09,840
[MRH] Okay, I'm starting on the worksheet now.

2
00:00:10,500 --> 00:00:13,200
[NVDA] Heading level one, Beginning Worksheet.
```

## `split-tracks`

A one-line marker in `<name>/audio/` recording which tracks the WAVs were made from:

```text
mic=1 nvda=2
```

The split is redone when this no longer matches the requested `--mic-track` / `--nvda-track`.

## decisions.json

Written to `<name>/final/decisions.json` by the fusion step.

```json
{
  "recording": "2026-10-24 12-25-06.mkv",
  "judge": "Qwen/Qwen3-1.7B",
  "min_conf": 0.5,
  "tracks": {
    "mic": {
      "engines": ["granite41", "qwen", "whisper", "parakeet", "kyutai"],
      "pivot": "granite41",
      "surface_from": "granite41",
      "units": 1480,
      "counts": {"majority": 31, "llm": 5, "fallback-plurality": 2},
      "regions": [ ... ]
    },
    "nvda": { ... }
  }
}
```

| Field | Meaning |
|---|---|
| `judge` | The decision-making model, or `null` when run with `--no-llm` |
| `tracks.<kind>.engines` | The engines that had output for this track |
| `pivot` | The engine used as the alignment reference |
| `surface_from` | The engine whose punctuation and capitalisation were used for agreed text |
| `units` | Number of words in the fused track |
| `counts` | Number of regions decided by each method |
| `note` | Present instead of the fields above when only one engine had output and its text was copied unchanged |

Each entry of `regions`:

| Field | Meaning |
|---|---|
| `t_ms` | Where the region starts, in milliseconds, according to the pivot's timestamps |
| `left`, `right` | The agreed words just before and after the region |
| `variants` | The competing readings: `text`, `votes` and the `engines` that produced each, most votes first. An empty `text` means "nothing here" |
| `chosen` | The reading that was used |
| `method` | `unanimous`, `majority`, `llm`, `fallback-plurality`, `plurality` or `priority` (see [Fusing transcripts](../guide/fusion.md#decision-methods-in-the-audit)) |
| `llm_probs` | When a language model was consulted: its probability for each variant, in the order of `variants` |

## compare.json

Written to `<name>/compare.json`.

```json
{
  "recording": "2026-10-24 12-25-06.mkv",
  "sources": {
    "mic": {
      "engines": ["granite41", "parakeet", "qwen"],
      "reference": "ref.mic.txt",
      "scores": {
        "qwen": {
          "words": 1475, "rtf": 0.0412, "device": "cuda", "fell_back_to_cpu": false,
          "ref_words": 1490, "wer": 0.038, "subs": 36, "dels": 12, "ins": 8, "cer": 0.015,
          "consensus_disagreement": 0.049
        }
      },
      "pairwise": {"granite41|qwen": 0.036},
      "closest_to_consensus": "granite41",
      "best_vs_reference": "granite41"
    }
  }
}
```

`reference` is `null` and the `wer`, `cer` and count fields are absent when there is no reference text. `consensus_disagreement` and `pairwise` need at least two engines. All ratios are fractions (0.038 means 3.8 %).
