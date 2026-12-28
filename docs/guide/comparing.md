# Comparing engines

`scripts/compare_models.py` evaluates the transcripts produced by the engines. It writes `<name>/compare.md` for people and `<name>/compare.json` for tools. It is stage 3 of `translate`.

```bash
uv run scripts/compare_models.py DIR
uv run scripts/compare_models.py RECORDING --engines qwen,granite41,parakeet,final
```

At least two engine folders must contain usable transcript output for a recording. The tool evaluates microphone and screen-reader tracks separately.

## Reference-based accuracy

For a real accuracy measurement, provide a manually checked reference transcript. The preferred locations are:

```text
<recording-stem>/ref.mic.txt
<recording-stem>/ref.nvda.txt
```

You can provide either track independently. For a single recording, `--ref-mic PATH` and `--ref-nvda PATH` can supply explicit paths. A reference file contains plain text; casing and punctuation are normalized before scoring.

| Metric | Meaning |
|---|---|
| **WER** | Word error rate: (substitutions + deletions + insertions) divided by reference word count. Lower is better. |
| **CER** | Character error rate, calculated from character edit distance relative to reference character count. |
| **S/D/I** | Counts of substitutions, deletions and insertions contributing to WER. |

A screen reader often reads text already present in the interface, so that text or a captured NVDA Speech Viewer log can be used to build a reference. For microphone speech, manually transcribe a representative excerpt. Make sure the reference includes exactly what was audible, not merely what you intended to say.

## Agreement without a reference

When no reference is present, the report measures differences among engines:

- **Pairwise disagreement** is normalized word edit distance between two outputs, divided by their mean normalized length.
- **Consensus disagreement** is each engine's average pairwise disagreement with the other available engines.
- **Closest to consensus** is the engine with the lowest average disagreement.

Agreement is not accuracy. All engines can make the same mistake, and related models may share systematic errors. A reference is required to estimate correctness.

Comparison runs before fusion's deterministic hallucination filter. Therefore, `compare.md` and `compare.json` describe the original per-engine outputs, including any repetitive artifacts. Fusion exclusions are recorded separately in `<recording>/excluded_lines.json`; see [Fusing transcripts](fusion.md) for the exact filter rules.

## Normalization

Comparison uses the same word normalization as fusion: case and punctuation are ignored, hyphens are joined, selected spelling variants are folded together, and integers from 0 through 99 are converted to words. Annotation-only segments such as `[BLANK_AUDIO]` are excluded. See [the fusion algorithm](fusion.md#algorithm) for the normalization and alignment context.

## Speed and device metadata

When available, the report includes real-time factor (RTF), device and whether an engine fell back to CPU. RTF is processing time divided by source audio duration; an RTF of 0.1 means the recorded processing took one tenth of the audio duration. It is not a wall-clock benchmark of the whole four-stage pipeline. Model load time and preprocessing may not be represented the same way for every runtime, so compare RTF only as a rough per-engine indicator under similar hardware and conditions.

The Python Parakeet wrapper reports CPU execution by design. A `cuda` device label from PyTorch may refer to an AMD GPU through ROCm; inspect the accompanying logs and `torch.version.hip` rather than interpreting the word CUDA as proof of NVIDIA hardware.

## Reading the report

Example values below are illustrative, not measured results:

```text
# Transcript comparison: demo.mkv

## MRH (mic)

| Engine | Words | WER | CER | S/D/I | Disagreement vs others | RTF | Device |
|---|---:|---:|---:|---:|---:|---:|---|
| granite41 | 1480 | 3.1% | 1.2% | 31/9/6 | 4.2% | 0.05 | cuda |
| qwen | 1475 | 3.8% | 1.5% | 36/12/8 | 4.9% | 0.04 | cuda |
| parakeet | 1462 | 5.6% | 2.4% | 52/19/11 | 6.8% | 0.03 | cpu |
```

With a reference, rows are ordered by WER. Without a reference, they are ordered by consensus disagreement. The report may identify both the lowest-WER engine and the engine closest to consensus; those are different questions.

## Evaluating the fused result

Include `final` in the engine list to compare the fusion against its members:

```bash
uv run scripts/compare_models.py DIR --engines granite41,qwen,parakeet,kyutai,final
```

A reference allows you to test whether fusion improves on its best individual input. Without a reference, the final transcript's agreement with its inputs is not independent evidence because it was constructed from those same outputs.

## Custom engine folders

The comparison script can read a custom folder name if it contains the expected per-track JSON files. Include that folder tag in `--engines`. The script notes that the tag is not built in but still attempts to load it.
