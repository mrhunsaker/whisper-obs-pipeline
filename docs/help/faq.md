# Frequently asked questions

## What does the program do?

It extracts two audio streams from a recording, transcribes each independently, compares their outputs, and combines candidate readings into one time-ordered labelled transcript and SRT caption file. It is designed for recordings where a human microphone and a screen reader are recorded separately.

## Why use multiple engines?

Different model families make different mistakes. Independent outputs provide candidate readings for the voting stage and make disagreement visible. More models are not automatically better: correlated errors reduce the value of another vote, and no voting system can detect an error shared by every engine.

## Which models are actually run?

The Python registry contains eleven tags: seven default engines (`whisper`, `granite`, `granite41`, `parakeet`, `kyutai`, `nemotron`, `qwen`) and four optional engines (`distil`, `qwen06`, `moonshine`, `sensevoice`). Distil-Whisper and Qwen3-ASR 0.6B are optional to avoid overweighting related Whisper and Qwen families. Moonshine and SenseVoice are CPU-only int8 ONNX models for edge/mobile-style inference. Use `--engines distil`, `--engines qwen06`, `--engines moonshine` or `--engines sensevoice` to run one alone, or `--engines all` to run all eleven. Fun-ASR-Nano was removed after it produced repeated fragments such as “one one one two two” in the target workload; its 800M MLT sibling is not a larger replacement. See [Speech engines](../guide/engines.md) for model IDs, runtimes, prompt support and compatibility.

The original whisper.cpp Bash pipeline is a separate application, not an ASR engine in the Python registry.

## Do I have to run every engine?

No. Use `--engines granite41,parakeet` to select a subset, or `--skip-engines whisper` to omit one from the default set. Three or more independent engines are preferable for useful strict-majority voting. Completed engine outputs are skipped on later runs, so you can add engines and re-run comparison and fusion.

## Which engines accept the dictionary?

The repository-root `.dictionary` file is converted to a vocabulary hint for Whisper, Distil-Whisper, Qwen and Granite. Whisper-family models receive initial-prompt token IDs; Qwen receives free-form context; Granite receives a keyword list. Parakeet, Kyutai, Nemotron, Moonshine and SenseVoice do not expose a vocabulary input in these wrappers. The hint biases spelling but does not guarantee recognition. See [Configuration and environment](../reference/configuration.md#vocabulary-dictionary).

## Why was Fun-ASR removed?

The configured 800M Fun-ASR-Nano checkpoint produced repetitive fragments (for example, “one one one two two”) in the target recordings, so it was removed from the registry and default fusion. The 800M Fun-ASR-MLT-Nano sibling is not a larger model; the 7.7B upstream variant is marked non-open-source and its estimated BF16 weights alone are about 15.4 GB, leaving inadequate headroom on a 16 GB GPU. The project instead offers optional CPU-oriented Moonshine and SenseVoice models.

## Why are some promising models not included?

The shared environment requires `transformers>=5.17.0`. Both Qwen3-ASR checkpoints use native Transformers APIs; the `qwen06` 0.6B checkpoint is optional and shares the same ROCm/HIP, BF16 and SDPA adapter as the 1.7B default. Larger candidates are tracked separately: VibeVoice-ASR-HF lists 16.7 GB of BF16 weights alone, while Voxtral Mini 3B lists approximately 9.5 GB GPU memory. See [Future ASR candidates](../guide/future-engines.md) for memory estimates and hardware planning.

## Does the program send audio or transcripts to a service?

The application performs inference locally. It downloads model files from Hugging Face on first use and stores them in the local cache. It does not send recordings to a hosted transcription API. To prepare for a disconnected machine, run `uv run translate --download-models` while online, then run the pipeline with `--offline`. Use matching `--engines`, `--judge` and `--model-cache` settings during prefetch and inference. Offline mode fails if any required model assets are missing. See [Offline model setup](../getting-started/offline-models.md).

## Why are there two audio tracks?

The program does not perform diarization on one mixed waveform. It expects the microphone and screen-reader audio to be isolated in different audio streams (or, for a single stereo stream, different channels). Each track is transcribed and fused separately, then the results are interleaved by timestamp.

## Why does stream 0 not get transcribed?

In the recommended OBS layout, stream 0 is the full playback mix. Streams 1 and 2 are the isolated microphone and desktop audio. The mix is intentionally skipped to avoid duplicating both sources in the final transcript. Stream indexes are zero-based audio stream indexes, not OBS track labels.

## What if my file has only two streams?

If the two audio streams are microphone then screen-reader, run:

```bash
uv run translate DIR --mic-track 0 --nvda-track 1 --force
```

Use `ffmpeg -i file.mkv` to inspect the stream list first.

## Why are some engines CPU-only?

Parakeet uses `onnx-asr` and ONNX Runtime; Moonshine and SenseVoice use `sherpa-onnx`. These are separate CPU inference paths and do not load PyTorch models onto the ROCm GPU. Moonshine and SenseVoice are included specifically as compact mobile/edge-oriented models. Other PyTorch engines can use ROCm where available.

## What does the deterministic hallucination filter remove?

Fusion applies a fixed-pattern detector before alignment/voting/LLM judging and again after fusion. It is independent of the judge model and remains active with `--no-llm`. It currently excludes a transcript segment when it contains a character repeated at least 12 times consecutively, a word repeated at least four times consecutively, a 2–6-token phrase repeated at least three times consecutively, or a dense dictionary echo (at least 8 distinct root-`.dictionary` terms, at least 65% of tokens matching dictionary terms, and either 18 or more tokens or at least 3 commas/semicolons).

The pre-fusion pass prevents flagged text from contributing to candidate alignment, votes or judge options. The post-fusion pass removes any remaining matches from the fused output. Both are recorded in `<recording>/excluded_lines.json`. A post-fusion exclusion adds a warning to the top of the final TXT; pre-fusion-only exclusions do not. The SRT is never prefixed with the warning. These are conservative text-pattern checks, not semantic verification, so inspect the audit and restore genuine speech if necessary. See [Fusion filtering](../guide/fusion.md#deterministic-hallucination-filter).

## Does the LLM write or rewrite transcript text?

No. By default the judge is used only when a region has no strict majority. It sees surrounding context and the alternative strings produced by the ASR engines, then scores option letters from its next-token probabilities. It cannot invent a new passage. With `--judge-all`, it may review disagreement regions even when one candidate has a strict majority.

## Which LLM is the judge?

The default alias `--judge granite` resolves to `ibm-granite/granite-4.0-micro`. `--judge qwen` uses `Qwen/Qwen3-1.7B`; `--judge qwen-4b` uses `Qwen/Qwen3-4B`. These are language models for adjudication, not the ASR models.

## Is the comparison report an accuracy score?

Only when you supply a checked reference transcript. Without a reference, the report measures disagreement between engines. An engine can agree with the others and still be wrong. Use WER/CER against ground truth to estimate accuracy on your own recordings.

## Why did a re-run skip a file?

Completed outputs are reused when their completion marker is non-empty and newer than the source (and, for fusion, newer than the selected engine inputs). Use `--force` to regenerate. If you changed stream indexes, labels or upstream segmentation, force the affected stage.

## Can I use another model checkpoint?

Many wrappers accept `--model-id`. The replacement must be compatible with the wrapper's loader and the pinned dependencies; a Hugging Face model with a similar name is not necessarily compatible. See the model-specific notes in [Speech engines](../guide/engines.md). Parakeet's ID is an `onnx-asr` model name, not a Hugging Face repository ID.

## What are the final files?

`<name>.final.txt` is a plain labelled transcript, and `<name>.final.srt` is the corresponding timed caption file. Intermediate model JSON, per-engine TXT/SRT, comparison reports and the fusion audit are stored in the folder named after the recording. See [Output files](../guide/outputs.md), including `excluded_lines.json` and the conditional final-TXT warning.

## Does this replace whisper.cpp?

No. The original `scripts/whisperCPPPipeline.sh` remains independently usable. It is not required for the Python ASR engines and is not launched by `translate`. See [The whisper.cpp shell script](../guide/shell-script.md).
