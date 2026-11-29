# Python transcription pipeline

This page is retained as a short entry point for the Python implementation. The current, maintained documentation is organized by task:

- [Installation](getting-started/installation.md) — create the environment and install ffmpeg.
- [Quick start](getting-started/quickstart.md) — run the full application.
- [How the pipeline works](guide/pipeline.md) — detailed processing stages and runtime behavior.
- [Speech engines and models](guide/engines.md) — all six ASR models, model IDs, inference runtimes, options and constraints.
- [Fusing transcripts](guide/fusion.md) — alignment, voting, judge behavior and the decision audit.
- [Comparing engines](guide/comparing.md) — WER/CER against references and agreement metrics.
- [Output files](guide/outputs.md) — directory layout and file schemas.
- [Codebase tour](guide/codebase.md) — responsibility of each source module and how execution flows through the repository.

## Current engine set

The Python `translate` command registers six engines: Whisper large-v3 (`whisper`), Qwen3-ASR 1.7B (`qwen`), Granite Speech 5.0 2B (`granite`), Granite Speech 4.1 2B (`granite41`), Parakeet TDT 0.6B v2 (`parakeet`) and Kyutai STT 2.6B English (`kyutai`). The separate whisper.cpp shell pipeline is not part of this registry.

For a single command-line walkthrough, start at [Quick start](getting-started/quickstart.md).
