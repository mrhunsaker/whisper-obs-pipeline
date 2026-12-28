# Fusing transcripts

The fusion stage turns the available engine outputs into one final transcript. Its governing rule is **agreement first, constrained model adjudication only when there is no strict majority**. The model cannot write transcript text; it can only select one of the candidate readings produced by the ASR engines.

Implementation: `scripts/fuse_transcripts.py`. The `translate` command runs it as the fourth stage.

## What fusion reads and writes

For each recording, fusion looks for per-engine JSON files under the engine folders. It fuses microphone and screen-reader transcripts independently, then merges the two labelled tracks by start time.

It writes:

- `<name>.final.txt` and `<name>.final.srt` beside the source recording;
- `<name>/final/<name>.mic.json` and `<name>.nvda.json`;
- `<name>/final/decisions.json`, which records each disagreement region and the decision method;
- `<name>/excluded_lines.json`, which audits deterministic pre-fusion and post-fusion exclusions.

Only engines named by `--engines` participate. Missing engine output is ignored; a track with only one available candidate is copied unchanged. Microphone and screen-reader fusion are isolated: an exception while processing one track does not discard a successful result from the other track.

## Deterministic hallucination filter

Fusion runs a deterministic text-artifact detector independently of the LLM judge. It is always active, including when `--no-llm` is selected. It has two passes:

1. **Pre-fusion:** inspect every selected engine's individual transcript segments before word alignment, pivot selection, voting, or judge adjudication. A flagged segment is removed from that engine's candidate input, so it cannot influence the fused reading or the LLM.
2. **Post-fusion:** inspect each fused segment after the voting/judge decision. A flagged segment is removed from the final fused track before final JSON, TXT and SRT are written.

The detector is deterministic and does not load a model, call an API, or depend on `--judge`. It uses the repository-root `.dictionary` file when present. The current rules are deliberately high-confidence pattern checks:

| Rule / audit reason | Current trigger |
|---|---|
| `long_repeated_character_run` | The same character occurs at least 12 times consecutively (for example, an extended `aaaa...` run). |
| `repeated_word` | The same token is repeated at least four times in sequence, allowing whitespace and common punctuation separators. |
| `repeated_phrase` | The same phrase of 2–6 tokens is repeated at least three times in sequence, allowing whitespace and common punctuation separators. |
| `dictionary_echo` | At least 8 distinct tokens from the root `.dictionary` appear in a dense list-like segment, at least 65% of its tokens match dictionary terms, and the segment has either at least 18 tokens or at least 3 commas/semicolons. |

A dictionary term appearing once in ordinary speech is not sufficient to trigger `dictionary_echo`. The checks are applied per transcript segment; they are not semantic or acoustic hallucination detection. They may miss subtler invented text and can flag unusual but genuine repetitive speech. Review the saved text and timestamps before treating an exclusion as an error.

Every removed segment is recorded in `<recording>/excluded_lines.json` with its stage (`pre_fusion` or `post_fusion`), track, engine when applicable, start/end milliseconds, original text, and one or more reason codes. The file is written even when no segments are excluded. The final `.txt` receives this exact warning at its top only when the **post-fusion** pass removes at least one segment:

```text
[HALLUCINATION FILTER WARNING: post-fusion validation found suspicious transcript line(s). Review excluded_lines.json before relying on this transcript.]
```

The warning is not added for pre-fusion-only exclusions, and it is not inserted into the SRT or fused per-track JSON. The post-fusion flagged segments themselves are removed; use `excluded_lines.json` to inspect and manually recover any genuine speech that was caught.

### Filter and fusion flow

```mermaid
flowchart TD
  A[Per-engine transcript JSON] --> B[Read each track and its segments]
  B --> C[Deterministic pre-fusion scan]
  C --> D{Segment matches a rule?}
  D -->|Yes| E[Exclude segment and record reason, engine, track and timestamps]
  D -->|No| F[Keep segment as candidate input]
  E --> G[Build filtered candidate transcripts]
  F --> G
  G --> H[Normalize, align and select medoid]
  H --> I[Vote on disagreement regions]
  I --> J{Strict majority or judge decision?}
  J --> K[Construct fused track]
  K --> L[Deterministic post-fusion scan]
  L --> M{Fused segment matches a rule?}
  M -->|Yes| N[Remove segment and add post_fusion audit entry]
  M -->|No| O[Keep fused segment]
  N --> P[Write final JSON, TXT, SRT and excluded_lines.json]
  O --> P
  P --> Q{Any post-fusion exclusions?}
  Q -->|Yes| R[Prepend manual-review warning to final TXT]
  Q -->|No| S[Write final TXT without warning]
```

## Fusion decision flow

The microphone and screen-reader tracks follow the same algorithm in separate error boundaries. One track can fail without discarding a successful result from the other.

```mermaid
flowchart TD
  A[Load engine transcript JSON] --> B[Split mic and NVDA tracks]
  B --> C[Normalize words and choose medoid pivot]
  C --> D[Align candidates and group disagreement regions]
  D --> E{Strict majority?}
  E -->|Yes| X{--judge-all enabled?}
  X -->|No| F[Accept majority reading]
  X -->|Yes| H[Score candidate option letters]
  E -->|No| G{LLM judge enabled?}
  G -->|Yes| H
  H --> I{Confidence at least min-conf?}
  I -->|Yes| J[Accept judge-selected candidate]
  I -->|No| K[Plurality, then priority tie-break]
  G -->|No| K
  F --> L[Restore formatting and timing]
  J --> L
  K --> L
  L --> M{Track succeeded?}
  M -->|Yes| N[Preserve fused track output]
  M -->|No| O[Record track_errors]
  N --> P[Merge successful tracks by time]
  O --> P
  P --> Q[Write final files; nonzero status if any track failed]
```

## Algorithm

1. Load the JSON transcript for each engine and track.
2. Drop annotation-only segments and split text into word units while retaining original spelling, punctuation and segment references.
3. Normalize each word for comparison (case, punctuation, hyphens and selected number/spelling variants).
4. Choose a pivot transcript: the candidate with the smallest total word-level Levenshtein distance to all other candidates. This is a medoid, not an authority.
5. Align every other candidate to the pivot.
6. Combine overlapping or touching mismatch intervals into disagreement regions. Text outside these regions is accepted because the candidates align there.
7. Within each region, each engine contributes one reading and one vote.
8. If one reading has strictly more than half of the available votes, accept it without invoking the language model.
9. Otherwise, when an LLM judge is enabled, show it the surrounding context and up to `--max-options` candidate readings. It scores option letters from next-token probabilities; it does not generate a free-form answer.
10. If the judge's winning probability is below `--min-conf`, fall back to plurality; a tie in vote count is broken by the configured priority list.
11. Use the best-formatted candidate for punctuation/capitalization, and the candidate with the most segments for final timing.
12. Run the deterministic post-fusion filter on each fused segment, remove flagged artifacts, and add those exclusions to the audit.
13. Merge microphone and screen-reader segments by start time and write TXT/SRT plus the decision audit and filter audit.

A strict majority means **more than half**, not merely the largest number of votes. For example, with five engines, three votes are a majority; two votes out of five are only a plurality.

## Decision methods in the audit

| Method | Meaning |
|---|---|
| `unanimous` | All available engines supplied the same normalized reading for the region. |
| `majority` | One candidate has more than half of the votes; no LLM call is needed. |
| `llm` | No strict majority; the judge selected a candidate and met the confidence threshold. |
| `fallback-plurality` | No strict majority; the judge was used but did not meet `--min-conf`, so the most-voted reading won (ties use priority). |
| `plurality` | No strict majority and no judge was used; one reading had more votes than the others. |
| `priority` | No strict majority and no judge was used; top readings tied, so engine priority decided. |

When the LLM is disabled with `--no-llm`, the most-voted candidate wins; if the top count is tied, the first engine in `--priority` wins. The priority is also used after an uncertain LLM decision. It never overrides a strict majority.

## How the LLM judge works

The built-in aliases map to these Hugging Face causal language models:

| `--judge` value | Model ID |
|---|---|
| `granite` (default) | `ibm-granite/granite-4.0-micro` |
| `qwen` | `Qwen/Qwen3-1.7B` |
| `qwen-4b` | `Qwen/Qwen3-4B` |
| Any other value | Treated as a Hugging Face model ID |

These are **decision-making language models**, not the ASR engines. The judge is loaded lazily, only when the first region needs adjudication. It uses ROCm/PyTorch where available and supports CPU fallback unless disabled.

For a contested region, the prompt contains:

- a description of the source track (editable with `--hint-mic` and `--hint-nvda`);
- up to `--context-words` agreed words on either side;
- up to `--max-options` candidate readings, with each candidate's vote count;
- an instruction to choose the most plausible reading in context.

The model's next-token logits are restricted to the option letters. The implementation scores the letters twice, with the option order reversed the second time, then averages the probabilities to reduce positional bias. The top candidate is accepted only when its probability is at least `--min-conf` (default 0.5). The model never produces a new word sequence.

## Worked voting example

Five engines return these readings for one region:

| Reading | Votes |
|---|---:|
| `red` | 2 |
| `read` | 2 |
| `reed` | 1 |

There is no strict majority. The judge can choose among those three strings. If it chooses `red` with probability at least the confidence floor, the audit records `llm`. If it is uncertain, the 2–2 tie is resolved by the priority of the engines that voted for each candidate.

With five engines, a 3–1–1 split has a strict majority and the judge is not called by default. With `--judge-all`, the judge is also asked to review disagreement regions that already have a majority and may overrule the vote.

## Formatting and timestamps

The normalized words determine agreement, but the original surface text is preserved for display. The implementation estimates each candidate's formatting score from the proportion of words with punctuation or capitalization. It uses the best-formatted engine for agreed text and, among voters for a winning region, chooses the best-formatted representative.

Timing comes from the candidate with the greatest number of transcript segments. Fused words are aligned to that candidate and grouped into its original segment boundaries. This does not create new forced-alignment timestamps; the final timing resolution cannot exceed the chosen engine's segmentation quality.

## Audit trail

The sibling `excluded_lines.json` contains the deterministic filter's exclusions, including stage, track, engine (for pre-fusion entries), time offsets, original segment text and reason codes. A `pre_fusion` entry means that segment was removed before it could vote or be shown to the judge. A `post_fusion` entry means it was removed from the fused output. The final TXT warning is emitted only for the latter.

Each track's entry in `decisions.json` includes the participating engines, pivot, formatting source, method counts, and a list of regions. Region records include approximate time, left/right context, selected normalized reading, all candidate variants, vote counts, voter tags and, when the LLM was called, its averaged option probabilities.

Inspect `llm` and `fallback-plurality` regions first when reviewing a transcript. Those are the locations where model judgment was used or requested but did not meet the confidence floor.

## Tuning and commands

| Option | Default | Effect |
|---|---|---|
| `--judge` | `granite` | Judge model alias or Hugging Face model ID |
| `--no-llm` | off | Use plurality and priority only |
| `--judge-all` | off | Also ask the judge to review majority regions |
| `--min-conf` | `0.5` | Minimum option probability required to accept the judge's choice |
| `--context-words` | `14` | Context words shown on each side |
| `--max-options` | `5` | Maximum candidate readings shown to the judge |
| `--priority` | engine registry priority | Order used for vote ties and fallbacks |
| `--engines` | all registered engines | Engine folders to include |

Re-fuse without running the ASR engines:

```bash
uv run translate DIR --steps fuse --judge qwen --force
uv run translate DIR --steps fuse --no-llm --force
```

## Track failure handling

Each track is fused in its own error boundary. If one fails, the other track continues. Any successfully fused track is written to the final output, and `final/decisions.json` contains a top-level `track_errors` map for failed tracks. The merged TXT/SRT are explicitly partial in this case, and the pipeline returns a nonzero exit status so automation can detect the failure. If neither track succeeds, no merged final is emitted; the error details are still recorded when possible.

A defensive boundary check also protects surface-form selection: if an alignment maps a pivot word to an index outside the donor transcript, fusion uses the pivot's original word surface rather than indexing beyond the donor word list.

## Limitations

- If every engine makes the same mistake, agreement cannot reveal it.
- With only two engines, every disagreement is a tie. Three or more independent engines make majority voting more useful.
- Engine errors are not statistically independent; related models may share biases.
- Word alignment can group several adjacent errors into one larger region.
- A judge can only select among candidates that exist. If all candidates are wrong, it cannot repair the transcript.
- The judge's probability is a model score over option letters, not a calibrated probability that the selected words are objectively correct.
- Final timestamps are inherited from one engine; they are not word-level forced alignment.
- Track bleed or incorrect stream mapping undermines the premise that microphone and screen-reader tracks are independent.


## Decision flow: from aligned words to an auditable final transcript

Each track is fused independently. The pipeline first aligns candidate transcripts, then groups disagreements into regions so that a vote is cast over a coherent phrase rather than treating every token as an unrelated ballot.

```mermaid
flowchart TD
  A[Load successful engine transcript JSON] --> B[Separate microphone and screen-reader tracks]
  B --> C[Normalize tokens and select medoid pivot]
  C --> D[Align donor transcripts to pivot words]
  D --> E[Build contiguous disagreement regions]
  E --> F[Collect candidate readings and one vote per engine]
  F --> G{Any strict majority?}
  G -->|Yes| H[Select majority candidate]
  G -->|No| I{LLM judge enabled and available?}
  I -->|Yes| J[Constrained judge scores candidate options]
  J --> K{Best score meets min confidence?}
  K -->|Yes| L[Select highest-scoring existing candidate]
  K -->|No| M[Fallback to plurality then engine priority]
  I -->|No| M
  H --> N[Restore selected surface forms and timing]
  L --> N
  M --> N
  N --> O[Record candidate votes, scores and decision]
  O --> P[Merge labelled tracks into TXT and SRT]
  P --> Q[Write decisions.json and completion metadata]
  Q --> R{Track error?}
  R -->|Yes| S[Retain successful companion track and mark partial]
  R -->|No| T[Complete final output]
```

### What each decision branch means

1. **Strict majority:** a candidate must receive more than half of the available engine votes for that region. A plurality alone is not a strict majority.
2. **LLM adjudication:** when enabled and required, the judge receives the existing candidate options and selects among them. It is not permitted to invent replacement transcript text.
3. **Confidence fallback:** if the judge cannot produce an acceptable selection or its best option falls below `--min-conf`, the configured fallback uses plurality and then engine priority.
4. **Audit record:** the decision output retains the region, candidate readings, votes, judge result where applicable, and the selected reading. Review this record when investigating surprising final text.

The judge model is not an ASR engine and is downloaded separately. The default Granite 4.0 micro judge and `--judge qwen` (Qwen3-1.7B) are distinct from Granite Speech and Qwen3-ASR checkpoints. Prefetch the exact judge selected for offline fusion.
