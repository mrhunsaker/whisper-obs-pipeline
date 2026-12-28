# How the pipeline works

The main application is `run_all.py`, installed as `translate`. It coordinates four optional stages: preprocessing, transcription, comparison and fusion. Stages can be selected independently with `--steps`.

## End-to-end flow

```mermaid
flowchart TD
  A[Input recording folder] --> B[Discover recordings]
  B --> C[Preprocess with ffmpeg]
  C --> D[Write mic.wav and nvda.wav]
  D --> E[Launch selected ASR engine subprocess]
  E --> F{Engine runtime}
  F -->|PyTorch models| G[ROCm GPU or CPU fallback]
  F -->|ONNX models| H[CPU: Parakeet, Moonshine, SenseVoice]
  G --> I[Write per-engine JSON and TXT/SRT]
  H --> I
  I --> J{More selected engines?}
  J -->|Yes| E
  J -->|No| K[Compare outputs]
  K --> L[Write compare.md and compare.json]
  L --> M[Pre-fusion deterministic filter on each engine segment]
  M --> N[Align, vote and optionally judge filtered candidates]
  N --> O[Post-fusion deterministic filter]
  O --> P[Write final TXT/SRT, decisions.json and excluded_lines.json]
  P --> Q{Post-fusion exclusion?}
  Q -->|Yes| R[Add manual-review warning to final TXT]
  Q -->|No| S[Final TXT without warning]
```

The default stages are `preprocess,transcribe,compare,fuse`. A folder is scanned non-recursively. Supported inputs are MKV, MP4, MOV, WEBM, M4A, MP3, AAC, FLAC, OGG and OPUS. A same-stem MP4 next to an MKV is treated as the MKV playback remux and skipped as a duplicate.

## Stage 1 — preprocessing

`scripts/preprocess.py` uses ffmpeg to extract the selected audio streams as mono, 16 kHz WAV files:

- `<name>/audio/mic.wav`
- `<name>/audio/nvda.wav`

By default the source is OBS stream 1 for the microphone and stream 2 for desktop/screen-reader audio. Stream 0, the full playback mix, is deliberately not decoded. The selected indexes are zero-based audio-stream indexes. If the source has only two streams, specify the appropriate mapping explicitly.

The preprocessing stage can also remux MKV to MP4 without re-encoding. This is a playback convenience; it is not required for ASR. A marker file records the source and stream mapping so that existing WAVs can be reused when valid. Use `--force` to regenerate them.

Run this stage alone to validate the extracted tracks before downloading or loading models:

```bash
uv run translate DIR --steps preprocess
```

## Stage 2 — transcription

The orchestrator gets engine definitions from `scripts/engines.py`. The seven default registered tags are `whisper`, `granite`, `granite41`, `parakeet`, `kyutai`, `nemotron` and `qwen`. Optional tags are `distil`, `qwen06`, `moonshine` and `sensevoice`. Distil and Qwen 0.6B are related to default model families; Moonshine and SenseVoice are CPU-only mobile/edge ONNX models.

Each selected engine is launched as a separate Python process. This keeps model dependencies isolated at process level and allows GPU memory to be released between models. A single engine processes both WAV tracks for each recording and writes results into its own directory, such as `<name>/whisper/` or `<name>/sensevoice/`. PyTorch engines use ROCm when available and can fall back to CPU; Moonshine and SenseVoice use sherpa-onnx on CPU by design.

The wrappers share `scripts/common.py`:

1. Read the preprocessed WAV as float32 and verify its 16 kHz sample rate.
2. Detect speech using an energy-based detector on 30 ms frames.
3. Merge speech regions separated by less than `--min-gap-s`, pad region edges and pack nearby speech into chunks around `--target-s`.
4. Split any remaining chunk that exceeds the model's hard `--chunk-s` limit, preferring a low-energy cut point.
5. Load the model once for that engine process.
6. Infer each chunk, retaining model-provided segment timestamps when available; otherwise assign the enclosing chunk's time range.
7. Write per-track JSON and merged labelled TXT/SRT files.

### Speech detection is intentionally simple

This is an energy-based voice activity detector, not a neural speech classifier. The code calculates mean-square energy for each 30 ms frame and converts it to dB. The effective threshold is the greater of `--silence-db` and the tenth-percentile frame energy plus 10 dB. Frames above the threshold are grouped; short gaps are merged; regions shorter than the minimum speech duration are discarded; and a small pad is added around retained speech.

Consequences:

- Quiet speech may be missed if it falls below the threshold.
- Background noise can be mistaken for speech.
- A speech region can include a little silence at its edges.
- Use a less negative `--silence-db` only when you deliberately want a higher threshold; use a more negative value to retain quieter material.
- `--target-s` controls packing and timestamp granularity; `--chunk-s` is the engine-specific hard maximum.

### Device selection and fallback

PyTorch wrappers check whether PyTorch sees a GPU. ROCm builds expose AMD devices through PyTorch's `torch.cuda` API; the log identifies ROCm/HIP when `torch.version.hip` is present. If no usable GPU is detected, inference runs on CPU.

For recognized GPU/runtime failures (including out-of-memory, HIP runtime, invalid device function and device-lost errors), the shared `Engine` can retry. An out-of-memory failure gets one cache-clear and retry on GPU; if it fails again, or another recognized device failure occurs, the model is released, loaded on CPU and the chunk is retried. CPU fallback remains active for the rest of that engine process. Non-device input/configuration errors are not silently converted into CPU retries.

Use `--no-cpu-fallback` to make recognized GPU failures fatal. Parakeet, Moonshine and SenseVoice use CPU ONNX runtimes. See [AMD GPU and ROCm](../hardware/rocm.md).

### Shared options

All wrappers expose a common option vocabulary for language, temperature, beam size, prompt, token limit, threads, seed and Whisper-family thresholds. Each wrapper declares what it can actually apply. Unsupported explicitly supplied settings are reported once and ignored. See [Speech engines](engines.md) for the per-model mapping.

## Stage 3 — comparison

`scripts/compare_models.py` loads the engine JSON and compares each track separately. With a reference transcript, it calculates WER, CER and substitution/deletion/insertion counts. Without a reference, it reports pairwise normalized disagreement and each engine's average distance from the others.

Outputs:

- `<name>/compare.md` — human-readable tables.
- `<name>/compare.json` — machine-readable scores and metadata.

A reference for each track can be placed at `<name>/ref.mic.txt` and `<name>/ref.nvda.txt`. Comparison is meaningful only when at least two engines have output. Agreement is not accuracy; a shared mistake remains invisible without ground truth. See [Comparing engines](comparing.md).

## Stage 4 — fusion

`scripts/fuse_transcripts.py` processes the microphone and screen-reader tracks separately because their word streams are independent. It normalizes each transcript, chooses a medoid pivot, aligns other engines to it, groups disagreements into regions, and counts one vote per engine. A strict majority wins. A small causal language model is loaded lazily only when a contested region needs a decision, unless `--judge-all` is set.

The judge is constrained to score the candidate option letters; it cannot create new transcript words. If its winning probability is below `--min-conf`, plurality and then the priority order resolve the region. The output is reassembled using the best-formatted engine for punctuation/capitalization and the engine with the most segments for timing.

Before fusion alignment, every selected engine segment is checked by the deterministic hallucination filter. Segments matching a high-confidence pattern are excluded and cannot vote or be shown to the judge. After voting/judging, the fused segments are checked again; matches are removed before output. Both passes are independent of the LLM and run with `--no-llm`.

Outputs:

- `<name>.final.txt` — final labelled transcript.
- `<name>.final.srt` — matching SubRip captions.
- `<name>/final/<name>.mic.json` and `<name>.nvda.json` — per-track fused JSON.
- `<name>/final/decisions.json` — audit trail of disagreement regions and decisions.
- `<name>/excluded_lines.json` — audit trail of filter exclusions and reasons, beside the comparison reports.

Read [Fusing transcripts](fusion.md) for the algorithm and its limitations.

## Skipping, resuming and forcing

Each engine uses its merged TXT file as a completion marker. A non-empty marker newer than the source means that engine can be skipped. The final transcript is also skipped when it is newer than the source and the selected engine inputs. Preprocessing uses its own marker and source/track metadata. This makes interrupted runs restartable.

Use `--force` when you change stream mapping, labels, segmentation settings, model IDs or any upstream behavior and want to guarantee regenerated output. If you only change the fusion judge or voting options, run `--steps fuse --force`; ASR does not need to be repeated.

## Run stages independently

```bash
uv run translate DIR --steps preprocess
uv run translate DIR --steps transcribe
uv run translate DIR --steps compare
uv run translate DIR --steps fuse --force
```

You can select multiple stages, for example `--steps compare,fuse`. The order in the orchestrator is always preprocess, transcribe, compare, fuse, regardless of the order in the comma-separated argument.

## Failure behavior and exit codes

A failed engine is recorded and later engines continue unless `--stop-on-error` is set. During fusion, microphone and screen-reader tracks are handled independently: if one track fails, a successfully fused companion track is still written as a partial final transcript. `final/decisions.json` records `track_errors`; the recording still contributes a failure and the overall command exits non-zero. If neither track succeeds, the error is recorded and later recordings continue. A stage-level failure is included in the final summary. Exit code 0 means all requested stages reported success; 1 means one or more processing failures or no input media; 2 indicates a command-line or input-folder validation error. Partial outputs can remain after a failure and are useful for resuming or debugging.


## Detailed execution and artifact lifecycle

This expanded view separates orchestration from work performed by each stage. The orchestrator discovers inputs, resolves the requested stages, runs them in a stable order, and records failures without silently treating partial work as a complete success.

```mermaid
flowchart TD
  A[translate DIR] --> B[Validate CLI options and input directory]
  B --> C[Discover supported media non-recursively]
  C --> D{Requested stages}
  D -->|preprocess| E[Probe streams and track mapping]
  E --> F[FFmpeg extract mic and screen-reader tracks]
  F --> G[16 kHz mono WAV artifacts]
  D -->|transcribe| H[Load selected engine registry entries]
  G --> H
  H --> I[Speech segmentation and chunk preparation]
  I --> J[Launch one engine subprocess at a time]
  J --> K[Engine-specific model loader and inference]
  K --> L[Per-engine JSON, TXT and SRT]
  L --> M[Compare stage]
  M --> N{Reference transcript available?}
  N -->|Yes| O[WER and CER against reference]
  N -->|No| P[Inter-engine disagreement report]
  O --> Q[compare.md and compare.json]
  P --> Q
  Q --> R[Fusion stage]
  L --> R
  R --> S[Independent mic and screen-reader fusion]
  S --> T[Final labelled TXT, SRT and decisions.json]
  T --> U[Completion markers and run summary]
  J --> V{Engine failed?}
  V -->|Yes| W[Record failure; continue unless stop-on-error]
  W --> U
  T --> X{One track failed?}
  X -->|Yes| Y[Keep successful track; mark partial; non-zero exit]
  X -->|No| U
```

### Stage-by-stage contract

| Stage | Reads | Does | Writes / failure behavior |
|---|---|---|---|
| Discovery and validation | Input folder, CLI options | Validates paths and options; finds supported recordings | Invalid arguments/input return exit code 2 |
| Preprocess | Source media and configured stream indices | Probes streams; extracts mic and screen-reader audio; optional remux | Reusable audio WAVs and media metadata |
| Transcribe | WAVs, engine selection, model cache | Segments speech; runs each selected engine in its own subprocess | Engine-specific JSON/TXT/SRT; one engine failure is recorded and later engines continue unless stopped |
| Compare | Engine outputs and optional reference text | Computes WER/CER with reference or disagreement without one | `compare.md` and `compare.json` |
| Fuse | Per-engine word/timing outputs and judge configuration | Filters suspicious segments before alignment/judging, fuses each track, then filters fused segments again | Final TXT/SRT, `final/decisions.json`, and `excluded_lines.json`; post-fusion findings add a warning to final TXT |
| Resume | Existing completion markers and source metadata | Skips outputs that are current | Use `--force` after changing upstream inputs or processing behavior |

The diagram is a control-flow overview, not a promise that every optional stage runs for every invocation. `--steps` can select stages; omitted stages do not get implicitly re-run. The orchestrator's stage order remains preprocess, transcribe, compare, fuse.
