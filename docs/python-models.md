# Python transcription pipeline

This page is a short entry point for the Python implementation. The maintained documentation is organized by task:

- [Installation](getting-started/installation.md) — create the environment and install ffmpeg.
- [Quick start](getting-started/quickstart.md) — record correctly, run the pipeline and understand the results.
- [How the pipeline works](guide/pipeline.md) — detailed processing stages and runtime behavior.
- [Speech engines and models](guide/engines.md) — nine registered ASR engines, eight default engines, model IDs, inference runtimes, dictionary support, options and constraints.
- [Fusing transcripts](guide/fusion.md) — alignment, voting, judge behavior and the decision audit.
- [Comparing engines](guide/comparing.md) — WER/CER against references and agreement metrics.
- [Output files](guide/outputs.md) — directory layout and file schemas.
- [Codebase tour](guide/codebase.md) — responsibility of each source module and how execution flows through the repository.

## Current engine set

The eight default engines are Whisper large-v3 (`whisper`), Qwen3-ASR 1.7B HF (`qwen`), Granite Speech 5.0 2B (`granite`), Granite Speech 4.1 2B (`granite41`), Parakeet TDT 0.6B v2 (`parakeet`), Kyutai STT 2.6B English (`kyutai`), Fun-ASR-Nano (`funasr`) and Nemotron 3.5 ASR (`nemotron`). Distil-Whisper large-v3 (`distil`) is registered as an optional ninth engine. It accepts the same dictionary prompt as Whisper but is excluded from the default vote because it is a distilled sibling of Whisper large-v3. Use `--engines distil` or `--engines all` to include it.

The separate whisper.cpp shell pipeline is not part of the Python registry. For a single command-line walkthrough, start at [Quick start](getting-started/quickstart.md).
