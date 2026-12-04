# Future ASR candidates

This page tracks models that are interesting but exceed the current 8 GB GPU-memory target, or require a separate runtime validation. Qwen3-ASR 0.6B is now implemented as an optional compact engine; the larger models below remain research candidates.

> [!NOTE]
> VibeVoice, Voxtral and the 7.7B Fun-ASR benchmark model are not part of the supported engine registry. Their memory estimates are model-card or parameter-based figures, not measurements on this AMD ROCm system.

## Memory tiers

| Model | Published GPU-memory figure | Fit on an 8 GB GPU? | Planning note |
|---|---:|---|---|
| [Microsoft VibeVoice-ASR-HF](https://huggingface.co/microsoft/VibeVoice-ASR-HF) | 16.7 GB BF16 checkpoint weights alone; inference overhead is additional | No | Plan for at least 24 GB VRAM for comfortable full-precision inference; a 16 GB card is not enough for the unquantized checkpoint |
| [Mistral Voxtral Mini 3B 2507](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507) | Approximately 9.5 GB GPU RAM in FP16/BF16 per model card | No | A 16 GB card is a more realistic starting point, subject to runtime overhead and ROCm compatibility |
| Fun-ASR 7.7B (upstream benchmark model) | Approximately 15.4 GB for BF16 weights by parameter estimate; upstream marks it non-open-source | No | Not a public local checkpoint for this project; even if access becomes available, 16 GB leaves insufficient room for runtime overhead |

These are not directly equivalent measures: VibeVoice's figure is the repository's BF16 weight-file total, while Voxtral's figure is the model card's stated GPU RAM requirement. Leave additional headroom for activations, audio length, framework allocations and the desktop compositor. A nominal 16 GB GPU should not be treated as guaranteed capacity for VibeVoice-ASR-HF in BF16.

## Qwen3-ASR 0.6B — optional implementation

- **Checkpoint:** [`Qwen/Qwen3-ASR-0.6B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf).
- **Adapter:** `scripts/qwen06_pipeline.py`, reusing the Qwen3-ASR native Transformers adapter.
- **Weights:** 1.56 GB published checkpoint; BF16 weights are approximately 1.2 GB before runtime overhead.
- **Hardware:** Uses the same ROCm/HIP + BF16 + SDPA implementation as the 1.7B checkpoint. Actual RX 7700S inference and peak VRAM remain unverified.
- **Selection:** Optional (`--engines qwen06`) to avoid double-counting a closely related Qwen architecture in default fusion.

## Qwen3-ASR 1.7B — active implementation

- **Checkpoint:** [`Qwen/Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf).
- **Adapter:** `scripts/qwen_pipeline.py`, registered as the default `qwen` engine.
- **Runtime:** Native Transformers `AutoProcessor` and `AutoModelForMultimodalLM`; the adapter uses `apply_transcription_request()` and `processor.decode(..., return_format="parsed")`.
- **Compatibility:** The model card documents native support from Transformers 5.13.0. The project already requires Transformers 5.17.0 or later.
- **Dependency:** No `qwen-asr` package is installed; the old wrapper's exact Transformers 4.57.6 pin is no longer relevant.
- **Input and output:** The common pipeline's 16 kHz mono chunk is written to a temporary WAV, passed to the native processor, and returned as text plus language metadata. The separate forced aligner is not loaded, so timing remains chunk-level.
- **Options:** Language auto-detection/forcing, free-form vocabulary context, generation temperature/beam size, max-new-tokens, PyTorch threads and seed.
- **Hardware path:** PyTorch's ROCm/HIP device API, bfloat16 GPU weights and SDPA attention are selected without FlashAttention or `torch.compile`. Actual inference on the RX 7700S still requires a local run.
- **Offline:** `translate --download-models` prefetches the full Hugging Face snapshot; `--offline` enforces `local_files_only=True` for the Qwen processor and model.

The Qwen fusion judge remains a separate role: `--judge qwen` selects `Qwen/Qwen3-1.7B`, not the Qwen3-ASR checkpoint.

## Microsoft VibeVoice-ASR-HF — candidate for a future higher-memory engine

- **Checkpoint:** [`microsoft/VibeVoice-ASR-HF`](https://huggingface.co/microsoft/VibeVoice-ASR-HF).
- **Weights:** The Hugging Face repository lists 16.7 GB of BF16 model weights. That excludes additional memory for activations, audio representations, generation state and framework allocations.
- **Hardware planning:** Do not target this BF16 checkpoint at an 8 GB or 16 GB GPU. A 24 GB-or-larger card is a safer target for a first full-precision experiment; quantized/community variants may have different requirements and need separate validation.
- **Runtime:** Microsoft documents a dedicated VibeVoice ASR inference path. The exact upstream requirements and recommended serving stack should be rechecked when implementation begins.
- **ROCm status:** No AMD ROCm compatibility is assumed. Confirm model kernels, attention backend, precision and peak VRAM before adding an adapter.
- **Current status:** Research candidate only; no adapter, dependency, registry entry or real inference test is present.

## Voxtral Mini 3B 2507 — candidate for a future local engine

- **Checkpoint:** [`mistralai/Voxtral-Mini-3B-2507`](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507).
- **Intended runtime:** Local inference through Hugging Face Transformers and PyTorch; not the hosted Mistral transcription API.
- **Transformers interface:** `VoxtralForConditionalGeneration` with `AutoProcessor`. The model's dedicated transcription path uses `processor.apply_transcription_request(...)`, followed by `model.generate(...)`.
- **Capabilities:** Speech transcription and broader audio understanding, automatic language detection, and long-form transcription (the model documentation describes up to 30 minutes). The model card lists eight supported languages.
- **Memory:** The model card estimates approximately 9.5 GB of GPU memory for FP16/BF16 inference. Actual use depends on runtime, audio length, and generation settings.
- **Additional dependency:** The Transformers path requires `mistral-common[audio]` (documented minimum 1.8.1). The model card's current setup instructions should be checked when implementation begins.
- **Context / vocabulary:** The model card notes that system prompts are not currently supported. Do not assume the project's `.dictionary` or `--prompt` vocabulary hints can be passed through as they are for Whisper, Granite, or SenseVoice.
- **Current status:** Research candidate only. No adapter, dependency, registry entry, CLI option, or real inference test has been added.

The project already uses a Transformers 5.x runtime, which is in the documented compatibility range for Voxtral. That makes a local adapter plausible, but it does not establish that all processor, audio, PyTorch, or ROCm paths will work in this project's environment.

## Implementation plan for Voxtral, if it is evaluated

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

Fun-ASR-Nano was removed after repetitive output in the target workload. The 800M Fun-ASR-MLT-Nano sibling is the same parameter size, not a larger replacement; the upstream 7.7B Fun-ASR variant is too large for the current 8 GB GPU target and is not integrated.

Until those checks are complete, VibeVoice and Voxtral remain research candidates. Qwen3-ASR 1.7B is a default engine, and Qwen3-ASR 0.6B is an optional engine. See [Speech engines and models](engines.md) for the current implementation inventory and [Adding an engine](../development/adding-an-engine.md) for the adapter contract.
