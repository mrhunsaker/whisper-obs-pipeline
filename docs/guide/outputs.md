# Output files

The pipeline stores final deliverables beside the original recording and intermediate artifacts in a directory named after the recording's stem.

For `demo.mkv`:

```text
demo.mkv                         original recording; never modified
demo.mp4                         optional playback remux (unless --no-mp4)
demo.final.txt                   final labelled transcript
demo.final.srt                   matching timed captions
demo/
  audio/
    mic.wav                      16 kHz mono microphone audio
    nvda.wav                     16 kHz mono screen-reader audio
    split-tracks                 preprocessing completion/mapping marker
  whisper/
    demo.mic.json
    demo.nvda.json
    demo.merged.txt
    demo.merged.srt
  qwen/                           same four output types
  qwen06/                         optional compact Qwen3-ASR 0.6B
  distil/                         optional Distil-Whisper
  moonshine/                      optional CPU-only Moonshine
  sensevoice/                     optional CPU-only SenseVoice
  granite/
  granite41/
  parakeet/
  kyutai/
  final/
    demo.mic.json                fused microphone transcript
    demo.nvda.json               fused screen-reader transcript
    demo.merged.txt
    demo.merged.srt
    decisions.json               audit of every disagreement region
  compare.md                     readable comparison report
  compare.json                   machine-readable comparison report
  excluded_lines.json            deterministic hallucination-filter audit
```

Only the engine directories for which output was requested and successfully written will exist. The Python `translate` command registers eleven ASR engines: seven default engines and four optional engines (`distil`, `qwen06`, `moonshine` and `sensevoice`). The separate whisper.cpp Bash script has a different output layout; see [The whisper.cpp shell script](shell-script.md).

## Final deliverables

| File | Meaning |
|---|---|
| `<name>.final.txt` | Plain text, one line per timed segment: `[MRH] words` or `[NVDA] words`. |
| `<name>.final.srt` | Same labelled text in numbered SubRip cues with `HH:MM:SS,mmm` timestamps. |

When post-fusion validation removes a suspicious segment, `<name>.final.txt` begins with a `[HALLUCINATION FILTER WARNING: ...]` manual-review notice. The notice is TXT-only; it is not part of the SRT or fused per-track JSON.

The final TXT and SRT contain both sources interleaved by cue start time. If two segments begin at the same time, the microphone stream is ordered before the screen-reader stream, matching the shared merge rule.

## Per-engine outputs

Every Python engine directory contains:

- `<name>.mic.json` — microphone transcript in a whisper.cpp-compatible JSON structure;
- `<name>.nvda.json` — screen-reader transcript in the same structure;
- `<name>.merged.txt` — both tracks merged by time as labelled plain text;
- `<name>.merged.srt` — both tracks merged by time as SRT.

The JSON includes `model`, `params`, `result`, and `transcription`. Each transcription segment contains `timestamps.from/to`, `offsets.from/to` in milliseconds, and `text`. The pipeline adds a `pipeline` metadata object with source file, audio stream, label, device, fallback status and processing statistics where available. See [File formats](../reference/formats.md).

The merged TXT is written last and serves as the engine's completion marker. An empty or stale marker causes the engine to be run again.

## Preprocessed audio

`audio/mic.wav` and `audio/nvda.wav` are mono 16 kHz PCM WAV files. All ASR engines consume these same samples, so engine comparisons are not affected by different extraction paths. The `split-tracks` marker records which stream indexes were extracted and allows the preprocessing step to determine whether existing WAVs can be reused.

## Fused outputs and decision audit

The `final/` directory contains per-track fused JSON and merged TXT/SRT files. `decisions.json` is the most important diagnostic artifact: it records which engines participated, the pivot transcript, the formatting source, the number of regions handled by each method, each region's surrounding context, candidate readings, vote counts, selected reading and optional judge probabilities.

The audit is intended to make human review targeted. Pay particular attention to `llm` and `fallback-plurality` decisions, and to any regions where the candidate strings are long or semantically important.

If one track fails during fusion but the other succeeds, the successful track's JSON and merged output are preserved. `decisions.json` then includes a top-level `track_errors` object keyed by `mic` or `nvda`, with the exception type and message. The top-level final TXT/SRT contain only the successfully fused track and are therefore partial. The pipeline logs this explicitly and returns a nonzero status; do not treat a partial final as a complete two-track transcript. If neither track succeeds, the error record is still written to `final/decisions.json` when possible, but no final merged transcript is produced.

## Deterministic filter audit

`excluded_lines.json` is written beside `compare.json` and `compare.md`. It records each removed segment with its `stage` (`pre_fusion` or `post_fusion`), `track`, `engine` when the source was an individual engine, `start_ms`, `end_ms`, original `text`, and `reasons`. It is written even when the exclusion list is empty. Pre-fusion exclusions cannot contribute to alignment, voting or LLM judging. Post-fusion exclusions are removed from the final fused output. Only post-fusion exclusions trigger the warning at the top of the final TXT.

The detector uses fixed text patterns and the repository-root `.dictionary`; it is independent of the LLM judge and still runs with `--no-llm`. It is not a semantic truth detector. Review exclusions in this file and manually restore genuine speech if a repetitive or dictionary-heavy utterance was incorrectly flagged.

## Comparison outputs

- `compare.md` is a readable report with word counts, WER/CER when a reference is available, pairwise disagreement, runtime factor and device metadata.
- `compare.json` stores the same information for programmatic use.

Without a reference, the report measures consensus rather than accuracy. See [Comparing engines](comparing.md).

## Re-running and cleanup

Completed engine outputs are reused when the non-empty merged TXT marker is newer than the source recording. The final transcript is reused when it is newer than the source and the selected engine JSON inputs. Use `--force` to regenerate a stage.

You may remove an individual engine directory to make that engine run again, or remove `final/` and the top-level final TXT/SRT to regenerate fusion. Do not delete the audio directory if you want to preserve the preprocessing work. For a completely clean run, remove the recording's generated folder and final files, then run the pipeline again.
