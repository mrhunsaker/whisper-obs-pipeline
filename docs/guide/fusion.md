# Fusing transcripts

The fusion step turns the engines' transcripts into one final transcript. Its rule is simple: **the engines vote, and a language model only breaks ties it cannot otherwise resolve.** Majorities are decided by counting. The model never writes text; it can only pick one of the readings the engines produced.

The script is `scripts/fuse_transcripts.py`. `translate` runs it as step 4.

## The algorithm in one page

The steps run for each track separately (microphone, then screen reader), then the two results are merged by time:

1. **Load** every engine's transcript for the track.
2. **Normalise** the text into comparable words.
3. **Pick a pivot**: the engine that is closest to all the others.
4. **Align** every other engine to the pivot, word by word.
5. **Find regions**: the stretches where any engine differs from the pivot. Everywhere else, all engines agree and the text is accepted as it is.
6. **Vote** in each region: every engine casts one vote for the reading it produced.
7. **Decide**: a strict majority wins. Otherwise the language model chooses among the readings.
8. **Assemble** the text, with punctuation from the best-formatted engine.
9. **Time** the result using the engine with the finest segments.
10. **Merge** the two tracks by time and write the files.

```mermaid
flowchart TD
    A[Load all engines for one track] --> B[Normalise words]
    B --> C[Choose pivot engine]
    C --> D[Align every engine to the pivot]
    D --> E[Find regions where engines differ]
    E --> F{Strict majority for one reading?}
    F -- yes --> G[Majority wins, no LLM]
    F -- no --> H[LLM picks among the readings]
    H --> I{LLM confident enough?}
    I -- yes --> J[LLM choice wins]
    I -- no --> K[Plurality wins, ties by accuracy prior]
    G --> L[Assemble and time the text]
    J --> L
    K --> L
```

*The diagram restates steps 6 and 7 of the numbered list above.*

## Why per track

The two tracks are different recordings of different sources. Interleaved transcripts cannot be aligned word by word, because the microphone and the screen reader take turns and every engine splits them into different segments. Each track on its own is a single stream of words that can be aligned cleanly. So the fusion works on tracks and re-merges them with the same rule the shell script uses.

## Normalising

Two engines **agree** on a word when their normalised forms are equal. Normalisation (`scripts/textnorm.py`) does this to each whitespace-separated token:

| Rule | Example |
|---|---|
| Lower-case | `Okay` = `okay` |
| Strip punctuation | `worksheet.` = `worksheet` |
| Join hyphenated words | `well-known` = `wellknown` |
| Spell out numbers 0 to 99 | `1` = `one`, `21` = `twentyone` |
| Fold a few spellings | `ok` = `okay` |
| Ignore bare punctuation | a lone `—` is glued onto the neighbouring word |

Larger numbers are left as they are, so `150` and `one hundred fifty` count as a disagreement.

## Pivot, alignment and regions

The **pivot** is the engine with the smallest total edit distance to all the others (a medoid), with ties broken by the accuracy prior. It is a reference frame, not an authority: where the pivot is outvoted, it loses.

Every other engine is aligned to the pivot with a word-level Levenshtein alignment. Each stretch where an engine differs becomes an interval in pivot coordinates; overlapping or touching intervals are merged into one **region**. By construction every engine agrees on everything outside the regions, and every engine's alignment can be cut cleanly at a region's edges, so each engine contributes exactly one reading per region (possibly an empty one, if it heard nothing there).

## Voting

Each engine's reading of a region is one vote. The readings are compared in normalised form, so `work sheet` and `worksheet` are different readings but `Worksheet.` and `worksheet` are the same.

| Situation | Method recorded | Who decides |
|---|---|---|
| Only one reading | `unanimous` | Nobody needed |
| One reading has **more than half** of all votes | `majority` | The count. No LLM is involved |
| No majority, LLM available and confident | `llm` | The language model |
| No majority, LLM not confident enough | `fallback-plurality` | The reading with the most votes; ties go to the engine ranked highest by the accuracy prior |
| No majority, LLM disabled (`--no-llm`) | `plurality` or `priority` | The most votes; `priority` when the top readings tie |

!!! note "The accuracy prior"
    A fixed ranking used **only** to break ties and as a fallback, never to overrule a majority: `granite41`, `qwen`, `granite`, `parakeet`, `kyutai`, `whisper`, `whispercpp`. It follows the public leaderboard order and can be changed with `--priority`.

## The language model as decision maker

For a contested region the model is shown:

- a one-line description of the audio (a person speaking, or a screen reader reading interface text; configurable with `--hint-mic` and `--hint-nvda`),
- the agreed words just before the region and just after it (14 words each by default, `--context-words`),
- up to five competing readings, each labelled with a letter and with how many engines produced it ("2 of 5 transcripts"),
- an instruction to pick the reading the speaker most likely said, using the context, while noting that agreement is evidence but that a majority reading can still be wrong if it makes no sense there.

Three design choices keep a small model reliable:

1. **It cannot write.** The model is not asked to generate an answer. The code reads the model's probability for each option letter at the next-token position and picks the best. Whatever the model "wants to say", the output is always one of the engines' own readings. It cannot paraphrase, fix grammar by its own taste, or invent words.
2. **Two orders.** Each decision is scored twice, with the options in the original order and in reverse, and the probabilities are averaged. This cancels the common bias of small models for the first (or last) option.
3. **A confidence floor.** If the winning probability is below `--min-conf` (default 0.5), the model's pick is ignored and the plurality reading wins.

By default only contested regions reach the model, so a typical recording needs only a handful of model calls, and none at all if the engines mostly agree. With `--judge-all`, every disagreement is shown to the model, with its vote counts, and it may overrule a majority.

### Choosing the decision maker

| `--judge` | Model | Approximate memory | Notes |
|---|---|---|---|
| `granite` (default) | `ibm-granite/granite-4.0-micro` | about 6 GB in bf16 | IBM's dense 3B model, no special runtime needed |
| `qwen` | `Qwen/Qwen3-1.7B` | about 3.4 GB in bf16 | Smaller and faster; fits comfortably on an 8 GB GPU |
| `qwen-4b` | `Qwen/Qwen3-4B` | about 8 GB in bf16 | Stronger; will not fit an 8 GB GPU and will fall back to the CPU |
| any Hugging Face id | a causal language model with a chat template | | Must work with `transformers==4.57.6` |

The memory figures are rough (parameters times two bytes). The model runs on the ROCm GPU first and falls back to the CPU like the engines do. It is loaded lazily, only when the first contested region is reached.

!!! info "Why not a bigger model, or generation?"
    Rewriting text with a language model risks fluent errors that cannot be traced. Constraining it to choose among real engine outputs keeps every word in the final transcript attributable to at least one engine that actually heard it, and keeps the decision auditable.

## Assembling the final text

- **Agreed text** takes its punctuation and capitalisation from the best-formatted engine (the one with the highest share of punctuated or capitalised words). Engines that output little punctuation or capitalisation rarely win this.
- **A decided region** takes its surface text from the best-formatted engine among those that voted for the winning reading.
- **Timing** comes from the engine with the most segments, usually Whisper or whisper.cpp. The fused words are aligned to that engine, and each fused word lands in the segment its counterpart came from. The final transcript therefore has that engine's segment boundaries and timestamps.

## A worked example

Five engines transcribe one microphone sentence:

| Engine | Text |
|---|---|
| granite41 | Okay I'm opening the worksheet now and reading the first question. |
| qwen | Okay I'm opening the worksheet now and reading the first question |
| whisper | Okay, I'm opening the worksheet now and reading the first question. |
| parakeet | okay I'm opening the work sheet now and reading the first question |
| kyutai | okay i'm opening the worksheet now and reading the first questions |

There are two regions. In the first, `worksheet` has four votes and `work sheet` one. In the second, `question` has four votes and `questions` one. Both are majorities, so the model is never loaded, and the result is the sentence with `worksheet` and `question`, punctuated from the best-formatted engine.

A contested case: five engines hear `we saw a red car`, `we saw a read car` and `we saw a reed car` as follows:

| Reading | Votes | Engines |
|---|---|---|
| red | 2 of 5 | granite41, qwen |
| read | 2 of 5 | parakeet, whisper |
| reed | 1 of 5 | kyutai |

No reading has more than half, so the model is shown "…we saw a" before, "car…" after, and the three options with their vote counts. It prefers `red`, with a confidence above 0.5, so `red` wins and the decision is recorded with method `llm`. Had it been unsure, the tie between `red` and `read` would have gone to `granite41`, the higher-ranked engine, with method `fallback-plurality`.

## The audit trail

`<name>/final/decisions.json` records every region. An excerpt (illustrative values):

```json
{
  "t_ms": 41200,
  "left": "we saw a",
  "right": "car and drove on",
  "method": "llm",
  "chosen": "red",
  "variants": [
    {"text": "red",  "votes": 2, "engines": ["granite41", "qwen"]},
    {"text": "read", "votes": 2, "engines": ["whisper", "parakeet"]},
    {"text": "reed", "votes": 1, "engines": ["kyutai"]}
  ],
  "llm_probs": [0.71, 0.24, 0.05]
}
```

The top of each track's entry names the pivot, the engine that supplied the formatting, and counts per method, for example `{"majority": 31, "llm": 5, "fallback-plurality": 2}`. Skim the `fallback-plurality` and `llm` regions to find the places most worth a human ear. The field list is in [File formats](../reference/formats.md#decisionsjson).

## Tuning

| Option | Default | Effect |
|---|---|---|
| `--judge` | `granite` | The decision-making model |
| `--no-llm` | off | Never load a model: majority, then plurality, then the prior |
| `--judge-all` | off | Let the model review every disagreement and possibly overrule a majority |
| `--min-conf` | 0.5 | Minimum model probability to accept its pick |
| `--context-words` | 14 | Agreed words shown on each side |
| `--max-options` | 5 | Most readings shown to the model |
| `--priority` | see above | The accuracy prior used for ties and fallbacks |
| `--engines` | all | Which engine folders take part |

Re-fusing is cheap and does not repeat any transcription:

```bash
uv run translate DIR --steps fuse --judge granite --force
```

## Limits

- **Shared mistakes are invisible.** If every engine makes the same error, they agree, and the fusion keeps it. A screen reader that mispronounces a word the same way for every engine will be transcribed consistently wrong.
- **You need at least three engines for majorities.** With two engines, every disagreement is a tie, so the model or the prior decides all of them. Three or more works much better, and independent engine families (not seven copies of Whisper) matter more than the count.
- **Alignment is not perfect.** Heavy disagreement can make the alignment choose a different but equally cheap path. This shows up as a larger region, not as a wrong word, and the region is still decided by votes.
- **Small models make small-model mistakes.** That is why the model sees only genuine ties and has a confidence floor.
- **Timing is only as fine as the finest engine.** If no engine has fine segments, the final transcript has coarse timestamps.
- **Bleed counts twice.** If the desktop audio leaks into the microphone, the same words appear in both tracks, and the fusion treats each track independently.
