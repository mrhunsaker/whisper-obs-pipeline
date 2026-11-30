# Future ASR candidates

This page records two speech-recognition models that may be evaluated for the pipeline later:

- **Qwen3-ASR 1.7B** — an earlier integration attempt retained in the repository but currently abandoned.
- **Voxtral Mini 3B 2507** — a potential new local Transformers engine.

> [!NOTE]
> Neither model is currently part of the supported engine registry. They are not installed by the normal project environment, are not run by `translate`, and do not contribute votes to transcript fusion. This page is a planning note, not an implementation commitment or a claim that either model has been validated on this machine.

## Qwen3-ASR 1.7B — retained, not active

- **Checkpoint:** [`Qwen/Qwen3-ASR-1.7B`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B).
- **Existing adapter:** `scripts/qwen_pipeline.py`.
- **Approach:** The adapter uses the `qwen-asr` package and its Transformers backend, loading `Qwen3ASRModel`. It passes the shared language and vocabulary prompt as Qwen's language and context arguments.
- **Capabilities:** Multilingual recognition with automatic language identification; the model card describes support for 52 languages and dialects. The package can optionally use a forced aligner for timestamps, but the retained adapter currently returns transcript text and language metadata only.
- **Why it was set aside:** The retained `qwen-asr==0.0.6` integration pins Transformers to exactly `4.57.6`, while the active project environment targets `transformers>=5.17.0`. Installing the old wrapper into the shared environment would create a dependency conflict. The script is deliberately not registered in `scripts/engines.py` and its package is not part of the normal dependencies.
- **Current status:** Abandoned / reference-only. It is not a supported command and should not be expected to run from the normal project environment.

### Possible route to revisit Qwen

The Qwen model family now also has a native Transformers implementation and Hugging Face-exported checkpoint, [`Qwen/Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf), documented in the [Transformers Qwen3-ASR guide](https://huggingface.co/docs/transformers/model_doc/qwen3_asr). If Qwen is revisited, evaluate that native path in a clean environment before considering the older `qwen-asr` wrapper. Confirm checkpoint compatibility, audio preprocessing, language/context handling, timestamps, and output parsing before adapting it to the shared engine interface.

The existing Qwen fusion judge is separate: `--judge qwen` selects a language model for resolving transcript disagreements. It does not invoke Qwen3-ASR.

## Voxtral Mini 3B 2507 — candidate for a future local engine

- **Checkpoint:** [`mistralai/Voxtral-Mini-3B-2507`](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507).
- **Intended runtime:** Local inference through Hugging Face Transformers and PyTorch; not the hosted Mistral transcription API.
- **Transformers interface:** `VoxtralForConditionalGeneration` with `AutoProcessor`. The model's dedicated transcription path uses `processor.apply_transcription_request(...)`, followed by `model.generate(...)`.
- **Capabilities:** Speech transcription and broader audio understanding, automatic language detection, and long-form transcription (the model documentation describes up to 30 minutes). The model card lists eight supported languages.
- **Memory:** The model card estimates approximately 9.5 GB of GPU memory for FP16/BF16 inference. Actual use depends on runtime, audio length, and generation settings.
- **Additional dependency:** The Transformers path requires `mistral-common[audio]` (documented minimum 1.8.1). The model card's current setup instructions should be checked when implementation begins.
- **Context / vocabulary:** The model card notes that system prompts are not currently supported. Do not assume the project's `.dictionary` or `--prompt` vocabulary hints can be passed through as they are for Whisper, Granite, or Fun-ASR.
- **Current status:** Research candidate only. No adapter, dependency, registry entry, CLI option, or real inference test has been added.

The project already uses a Transformers 5.x runtime, which is in the documented compatibility range for Voxtral. That makes a local adapter plausible, but it does not establish that all processor, audio, PyTorch, or ROCm paths will work in this project's environment.

## Implementation plan, if either model is revisited

The goal would be to add a normal engine adapter without changing the pipeline's four-stage architecture.

1. **Verify the runtime in isolation.** Install the model's documented dependencies in a disposable environment. Confirm the active Transformers and PyTorch versions, checkpoint loading, and a short real-audio transcription.
2. **Check hardware behavior.** Test CUDA and the target AMD ROCm environment independently. Confirm dtype selection, peak VRAM, CPU fallback behavior, and whether unsupported GPU operations occur. Do not advertise ROCm support until tested.
3. **Adapt the existing audio contract.** Consume the preprocessed 16 kHz mono microphone and screen-reader WAVs, preserve the separate tracks, and follow the project's chunking and error-handling conventions.
4. **Normalize outputs.** Convert recognized text and any reliable timestamps/language metadata into the JSON, merged TXT, and SRT artifacts expected by comparison and fusion. If the model does not provide usable segment times, document how chunk-level timing is assigned.
5. **Map shared options honestly.** Forward language, vocabulary/context, decoding, and thread settings only where the model has a real equivalent. Report unsupported options rather than silently pretending they are applied.
6. **Add tests and register as optional first.** Add stubbed smoke tests for orchestration and output shape, then real-model tests outside the normal lightweight test suite. Register a candidate as optional only after it passes the compatibility checks.
7. **Benchmark before enabling by default.** Compare WER against a manually checked reference on representative microphone and screen-reader recordings. Also measure runtime, VRAM, failure rate, and the degree to which its errors differ from the existing engines.

## Decision criteria

A candidate should only be promoted into the active engine registry if it:

- installs without forcing incompatible versions of the shared dependencies;
- runs locally on the intended hardware, with clearly documented CPU/GPU limitations;
- handles the project's two-track WAV inputs reliably;
- produces output compatible with comparison and fusion;
- passes smoke tests and repeatable real-audio tests; and
- adds useful accuracy or architectural diversity rather than merely duplicating another engine's errors.

Until those checks are complete, the existing registered engines remain the supported ASR set. See [Speech engines and models](engines.md) for the current implementation inventory and [Adding an engine](../development/adding-an-engine.md) for the adapter contract.
