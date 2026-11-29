# Comparing engines

`scripts/compare_models.py` answers two questions: *which engine is most accurate on my recordings?* and *how much do the engines disagree?* It runs as step 3 of `translate` and writes `<name>/compare.md` (readable) and `<name>/compare.json` (for scripts).

```bash
uv run scripts/compare_models.py ~/Videos/recordings
uv run scripts/compare_models.py "talk.mkv" --engines qwen,granite41,parakeet,final
```

It needs the output of at least two engines for a recording; otherwise it says "nothing to compare yet".

## Two kinds of score

### With a reference (real accuracy)

If you provide the correct text, each engine is scored against it. Put the reference for each track in either of these places (the folder form is preferred):

```text
<name>/ref.mic.txt
<name>/ref.nvda.txt
```

(`<name>.ref.mic.txt` beside the recording also works, and `--ref-mic` / `--ref-nvda` take explicit paths when you compare a single recording.) A reference needs only the words; casing and punctuation are ignored. You can reference just one track.

| Metric | Meaning |
|---|---|
| **WER** | Word error rate: (substitutions + deletions + insertions) divided by the number of words in the reference. Lower is better |
| **CER** | The same measured on characters, which is gentler on small spelling differences |
| **S/D/I** | The substitution, deletion and insertion counts behind the WER |

!!! tip "A cheap way to get a reference for the screen reader"
    The NVDA track is synthetic speech reading text that exists on screen, so the reference is often just that text. Copy it, or use NVDA's Speech Viewer to copy what it said, and you have a near-perfect reference for free.

For the microphone track, transcribe a short representative stretch by hand (two or three minutes is enough to rank engines).

### Without a reference (agreement only)

Without a reference, the report shows how much each engine **disagrees** with the others:

- **Pairwise disagreement**: the word edit distance between two engines' texts divided by their mean length. 0 % means identical (after normalisation), higher means more different.
- **Disagreement vs others**: each engine's average pairwise disagreement. The engine with the lowest value is "closest to the consensus".

!!! warning "Agreement is not accuracy"
    A low disagreement means an engine usually says what the others say. If every engine makes the same mistake, that mistake is invisible here. Use a reference for real accuracy.

## How text is normalised

Before scoring, text is processed exactly as in [fusion](fusion.md#normalising): lower-cased, punctuation stripped, hyphens joined, numbers 0 to 99 spelled out, a few spellings folded together, and annotation-only segments such as `[BLANK_AUDIO]` removed. Punctuation and capitalisation differences are therefore never counted as errors.

## Speed and device

Each row also shows the real-time factor (RTF: processing time divided by audio time, so 0.1 means ten times faster than real time) and the device that engine used, including whether it fell back from the GPU to the CPU. whisper.cpp does not record its speed, so its RTF is blank. RTF covers all the time an engine spent on the speech chunks, including model reloading after a GPU-to-CPU fallback, so compare it between engines only when they ran on the same device.

## Reading the report

An illustrative excerpt (the numbers are examples, not measurements):

```text
# Transcript comparison: 2026-10-24 12-25-06.mkv

## MRH (mic)

| Engine | Words | WER | CER | S/D/I | Disagreement vs others | RTF | Device |
|---|---|---|---|---|---|---|---|
| granite41 | 1480 | 3.1% | 1.2% | 31/9/6 | 4.2% | 0.05 | cuda |
| qwen | 1475 | 3.8% | 1.5% | 36/12/8 | 4.9% | 0.04 | cuda |
| parakeet | 1462 | 5.6% | 2.4% | 52/19/11 | 6.8% | 0.03 | cpu |

Lowest WER vs `ref.mic.txt`: **granite41**.
Closest to the other engines: **granite41**.

Pairwise disagreement (word edit distance / mean length):

- granite41 vs qwen: 3.6%
- granite41 vs parakeet: 5.9%
- qwen vs parakeet: 6.4%
```

Rows are sorted best first (by WER when there is a reference, otherwise by disagreement). Each section is one track.

## Evaluating the fused result

Add `final` to the engine list to score the fusion like any other engine:

```bash
uv run scripts/compare_models.py DIR --engines granite41,qwen,parakeet,kyutai,final
```

With a reference, you can see whether the fused transcript really beats its best member. Without one, treat the result with care: the final transcript is built from the others, so its agreement with them is not independent evidence.

## Custom engine folders

Any folder under `<name>/` that holds `<name>.mic.json` and `<name>.nvda.json` can be compared by naming it in `--engines`. The tool prints a note for names that are not built in and compares them anyway.
