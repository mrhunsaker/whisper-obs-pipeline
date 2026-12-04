# Speech engines and models

The `translate` application registers **eleven Python ASR engines**: seven default engines and four optional engines. They run sequentially in separate subprocesses so each model can release memory before the next loads. Distil-Whisper and Qwen3-ASR 0.6B are optional because they are closely related to default Whisper and Qwen checkpoints. Moonshine and SenseVoice are optional CPU-only ONNX models intended for efficient on-device/mobile use. Use `--engines all` to run every registered engine. The original whisper.cpp Bash workflow is separate and is not included.

The shared environment targets `transformers>=5.17.0` for the Transformers-based engines. Moonshine and SenseVoice use the separate `sherpa-onnx` runtime and do not require Transformers at inference. The current adapters run on the desktop CPU; the upstream runtime also supports mobile platforms, but this repository does not provide an Android/iOS app. Qwen3-ASR now uses the native Transformers implementation and the HF checkpoint `Qwen/Qwen3-ASR-1.7B-hf`; it does not install `qwen-asr`. Qwen is also available independently as a fusion judge (`--judge qwen`), which selects `Qwen/Qwen3-1.7B` rather than the ASR checkpoint. See [Future ASR candidates](future-engines.md) for higher-memory VibeVoice and Voxtral options.

The application defaults to English. Whisper supports automatic language detection; Nemotron and SenseVoice accept explicit language conditioning. The configured Parakeet v2, Kyutai and Moonshine checkpoints are English-only.

All registered ASR checkpoints can be prepared in advance with `uv run translate --download-models`; add `--engines all` to include all four optional engines, or pass a tag such as `--engines moonshine` or `--engines sensevoice` to prefetch one CPU model. The selected fusion judge is downloaded separately as part of the same command. Parakeet is cached through `onnx-asr`; Moonshine and SenseVoice use selective Hugging Face snapshots containing only their int8 ONNX model files and tokens; Transformers engines use the Hugging Face Hub cache. For disconnected inference, use `--offline` and the same `--model-cache PATH` used during prefetch. See [Offline model setup](../getting-started/offline-models.md) for the full procedure.

## At a glance

| Tag | Default model ID | Model / implementation | Runtime | Device policy | Hard chunk limit |
|---|---|---|---|---|---:|
| `whisper` | `openai/whisper-large-v3` | Whisper encoder-decoder ASR | Transformers + PyTorch | ROCm GPU, CPU fallback | 30 s |
| `granite` | `ibm-granite/granite-speech-5.0-2b` | Granite Speech 5.0 | Transformers speech seq2seq | ROCm GPU, CPU fallback | 90 s |
| `granite41` | `ibm-granite/granite-speech-4.1-2b` | Granite Speech 4.1 | Same Granite wrapper, alternate checkpoint | ROCm GPU, CPU fallback | 90 s |
| `parakeet` | `nemo-parakeet-tdt-0.6b-v2` | Parakeet TDT transducer | `onnx-asr` + ONNX Runtime | CPU only | 20 s |
| `kyutai` | `kyutai/stt-2.6b-en-trfs` | Kyutai streaming STT, run offline | Transformers + PyTorch | ROCm GPU, CPU fallback | Script default |
| `nemotron` | `nvidia/nemotron-3.5-asr-streaming-0.6b` | Nemotron 3.5 ASR, 40 locales | Transformers 5.13+ | ROCm/CPU not model-tested | 30 s |
| `qwen` | `Qwen/Qwen3-ASR-1.7B-hf` | Qwen3-ASR, 30 languages + 22 Chinese dialects | Transformers 5.13+ native | PyTorch ROCm/HIP, BF16 + SDPA; target unvalidated | 30 s |
| `qwen06` (optional) | `Qwen/Qwen3-ASR-0.6B-hf` | Qwen3-ASR compact checkpoint, 30 languages | Transformers 5.13+ native | Same PyTorch ROCm/HIP + BF16 + SDPA adapter; target unvalidated | 30 s |
| `distil` (optional) | `distil-whisper/distil-large-v3` | Distilled Whisper large-v3, English-only | Transformers + PyTorch | ROCm GPU, CPU fallback | 30 s |
| `moonshine` (optional) | `csukuangfj/sherpa-onnx-moonshine-base-en-int8` | Moonshine Base English, int8 ONNX | sherpa-onnx | CPU only | 20 s |
| `sensevoice` (optional) | `csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` | SenseVoice Small, int8 ONNX; five languages | sherpa-onnx | CPU only | 30 s |

The `qwen06` wrapper uses the same Qwen implementation and shared option support as `qwen`; its only model-specific differences are the checkpoint ID and output tag. The compact model is optional so the Qwen family does not receive an extra default vote. Moonshine and SenseVoice are optional because their intended use is low-footprint CPU inference; they do not use or compete for the ROCm GPU.

The hard chunk limit is a safety bound per inference call. The shared segmentation target defaults to 15 seconds; smaller targets generally produce finer transcript interleaving but require more model calls.

## Published Open ASR results

The table below records the latest publicly surfaced Open ASR results for the active checkpoints and selected excluded candidates. No directly comparable Open ASR leaderboard aggregate is listed here for the compact Moonshine and SenseVoice CPU checkpoints. VibeVoice-ASR is included only as benchmark context, not as a registered engine.

| Engine / checkpoint | Average WER | Published evaluation / snapshot | Notes |
|---|---:|---|---|
| [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) | 7.84% | Open ASR English short-form results, Nov 2026 | Current leaderboard CSV snapshot |
| [Granite Speech 5.0 2B](https://huggingface.co/ibm-granite/granite-speech-5.0-2b) | 6.68% | Open ASR v1.15.0, observed 20 Nov 2026 | Nine-set English short-form average |
| [Granite Speech 4.1 2B](https://huggingface.co/ibm-granite/granite-speech-4.1-2b) | 5.33% | Model-card evaluation, 23 Apr 2026 | Earlier leaderboard snapshot; not the same nine-set v1.15.0 protocol |
| [Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | 6.43% | Open ASR English short-form results, 2026 | Published leaderboard CSV result |
| [Kyutai STT 2.6B](https://huggingface.co/kyutai/stt-2.6b-en) | 6.40% | Model-card Open ASR evaluation | Published mean WER; the model card identifies the leaderboard evaluation |
| [VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR-HF) | 7.77% | Model-card evaluation, 2 Mar 2026 | Earlier eight-set average |
| [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | 7.88% | Open ASR English short-form results, 2026 | Published leaderboard CSV result |
| [Distil-Whisper large-v3](https://huggingface.co/distil-whisper/distil-large-v3) (optional) | — | No directly comparable current aggregate located | The model card reports separate short-/long-form evaluations and says it is within 0.2 WER points of Whisper on the ESB benchmark; those are not a substitute for a matching Open ASR aggregate |

**Interpretation:** these are published reference scores, not a controlled head-to-head run of the exact wrappers and settings in this repository. The leaderboard has changed its dataset composition and scoring versions over time; the Granite 4.1, Kyutai, and VibeVoice figures above come from older model-card evaluations, so the numbers should not be treated as a strict ranking against the newer nine-set results. VibeVoice-ASR-HF is not implemented for the 8 GB target: its published BF16 checkpoint is 16.7 GB before runtime overhead. See [larger-memory candidates](future-engines.md) for VibeVoice and Voxtral. The models also differ in decoding settings, language coverage, and evaluation date. For a meaningful ranking on your recordings, use the same locally held-out reference set and the project's comparison report.

Sources: [Hugging Face Open ASR Leaderboard repository and evaluation protocol](https://github.com/huggingface/open_asr_leaderboard), [latest English short-form results dataset](https://huggingface.co/datasets/hf-audio/open-asr-leaderboard-results), [Granite 4.1 evaluation record](https://huggingface.co/ibm-granite/granite-speech-4.1-2b/blob/main/.eval_results/open_asr_leaderboard.yaml), [Kyutai model-card evaluation](https://huggingface.co/kyutai/stt-2.6b-en), [VibeVoice evaluation](https://huggingface.co/microsoft/VibeVoice-ASR-HF), and [Distil-Whisper model card](https://huggingface.co/distil-whisper/distil-large-v3).


## Transformers compatibility

| Engine/model | Documented minimum or pin | Notes |
|---|---:|---|
| Whisper large-v3 | At least 4.25.1 is documented | Standard Transformers Whisper implementation; current 5.x line is supported |
| Distil-Whisper large-v3 | 4.39 | Official model card minimum |
| Granite Speech 5.0 | 4.52.1 | Native Transformers implementation |
| Granite Speech 4.1 base | 4.52.1 | This registry uses the base 4.1 checkpoint, not the newer 4.1 Plus checkpoint |
| Kyutai STT 2.6B | 4.53.0 | Native Transformers implementation |
| | Nemotron 3.5 ASR | 5.13.0 | Native RNNT model implementation |
| Parakeet TDT v2 in this project | Not applicable | Runs through ONNX Runtime, not Transformers |
| Qwen3-ASR 1.7B HF | 5.13.0 | Native Transformers model and processor; the project minimum is 5.17.0 |


## Whisper — `whisper`

- **Checkpoint:** `openai/whisper-large-v3`.
- **Code:** `scripts/whisper_pipeline.py`.
- **Runtime and precision:** Hugging Face Transformers ASR pipeline with PyTorch; FP16 on GPU and FP32 on CPU.
- **Timestamps:** Uses Whisper's returned chunk timestamps, allowing finer timing than one timestamp for the entire input chunk.
- **Vocabulary:** `--prompt` is converted to Whisper initial-prompt token IDs. The wrapper limits the prompt to 224 tokens so it cannot consume the decoder's full context.
- **Decoding:** Supports language, temperature, beam size, max-new-tokens and Whisper's no-speech, log-probability and compression-ratio thresholds. Setting a threshold enables temperature fallback in 0.2 increments up to 1.0.
- **Translation:** Its extra `--translate` switch invokes Whisper's built-in translate-to-English task.
- **Alternative:** `--model-id openai/whisper-large-v3-turbo` selects a faster checkpoint; measure the accuracy trade-off on your own audio.

## Distil-Whisper large-v3 — `distil` (optional)

- **Checkpoint:** `distil-whisper/distil-large-v3`, an English-only 756M-parameter distillation of Whisper large-v3.
- **Code:** `scripts/distil_pipeline.py`, reusing the shared Whisper model loading, prompt construction, decoding and timestamp implementation in `scripts/whisper_pipeline.py`.
- **Transformers compatibility:** The official model card supports Transformers 4.39 and later, so it is compatible with the project's 5.17.0 minimum.
- **Vocabulary:** Supports the same `.dictionary` and `--prompt` path as Whisper. Terms are encoded as Whisper initial-prompt token IDs and capped at 224 tokens.
- **Timestamps:** Uses Whisper's timestamped output chunks.
- **Language:** English only. The wrapper forces English when `--language auto` is requested and rejects explicit non-English languages.
- **Why optional:** Distil-Whisper is derived from the same Whisper large-v3 teacher and shares its architecture. It is useful for speed/accuracy comparison, but should not automatically receive an additional equal vote alongside the independent model families. Run it with `--engines distil`, or include it with `--engines all`.

## Moonshine Base — `moonshine` (optional, CPU-only)

- **Checkpoint:** [`csukuangfj/sherpa-onnx-moonshine-base-en-int8`](https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8), the quantized English Moonshine Base model.
- **Code:** `scripts/moonshine_pipeline.py`.
- **Runtime:** `sherpa-onnx` with ONNX Runtime; the adapter calls `OfflineRecognizer.from_moonshine()`.
- **Device:** CPU only by design. It does not load PyTorch or use the AMD GPU; Moonshine's upstream runtime is intended for on-device/edge transcription.
- **Input and output:** The common pipeline provides 16 kHz mono chunks; sherpa-onnx accepts the waveform and returns text for the chunk.
- **Options:** Only `--threads` is applied. The checkpoint is English-only and has no vocabulary-prompt interface.
- **Offline:** The downloader fetches only `preprocess.onnx`, the int8 encoder/decoders and `tokens.txt`; the adapter uses local cache-only loading when `--offline` is set.
- **Selection:** Optional (`--engines moonshine`) to keep CPU inference out of the default workload and fusion vote count.

## SenseVoice Small — `sensevoice` (optional, CPU-only)

- **Checkpoint:** [`csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17), the int8 ONNX export of SenseVoice Small.
- **Code:** `scripts/sensevoice_pipeline.py`.
- **Runtime:** `sherpa-onnx` with ONNX Runtime; the adapter calls `OfflineRecognizer.from_sense_voice()` with inverse text normalization enabled.
- **Languages:** English, Mandarin Chinese, Cantonese, Japanese and Korean. Use `--language auto` or `--language en|zh|yue|ja|ko`.
- **Device:** CPU only by design. It is not a PyTorch model and does not use the AMD GPU.
- **Options:** Supports `--language` and `--threads`; it does not accept the shared vocabulary dictionary or prompt.
- **Offline:** The downloader fetches only the 239 MB `model.int8.onnx` and `tokens.txt`, not the roughly 938 MB full-precision ONNX model. The adapter uses local cache-only loading when `--offline` is set.
- **Selection:** Optional (`--engines sensevoice`); it adds an independent multilingual CPU candidate, but its language set is narrower than Whisper's.

## Qwen3-ASR 0.6B — `qwen06` (optional)

- **Checkpoint:** [`Qwen/Qwen3-ASR-0.6B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf), Apache-2.0; supports 30 languages.
- **Code:** `scripts/qwen06_pipeline.py`, reusing the native Qwen adapter in `scripts/qwen_pipeline.py`.
- **Runtime:** Native Transformers `AutoProcessor` and `AutoModelForMultimodalLM`, supported from Transformers 5.13.0.
- **Weights / memory:** The published checkpoint is approximately 1.56 GB on disk. BF16 weight storage is approximately 1.2 GB; runtime activations and audio buffers add to that. This is comfortably below the 8 GB weight budget, but peak VRAM must be measured on the target ROCm GPU before calling it validated.
- **Hardware path:** Same PyTorch ROCm/HIP, BF16 and SDPA path as Qwen 1.7B. No FlashAttention, CUDA-only extension, or `torch.compile` requirement.
- **Selection:** Optional, not part of the default engine set, because it shares the Qwen3-ASR architecture with the 1.7B default engine and could overweight correlated votes. Select with `--engines qwen06` or include it with `--engines all`.
- **Offline:** `translate --download-models --engines qwen06 --no-judge` prefetches the full snapshot; use `--offline` for local-only loading.
- **Validation:** The adapter is covered by stubbed smoke checks; actual RX 7700S inference and peak VRAM remain untested.

## Qwen3-ASR 1.7B — `qwen`

- **Checkpoint:** [`Qwen/Qwen3-ASR-1.7B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf), Apache-2.0; supports language identification and transcription for 30 languages and 22 Chinese dialects.
- **Code:** `scripts/qwen_pipeline.py`.
- **Transformers:** Native support from 5.13.0; this project already requires 5.17.0 or later.
- **Runtime:** Native `AutoProcessor` and `AutoModelForMultimodalLM`; uses `apply_transcription_request()` and the processor's parsed transcription output. No `qwen-asr` package or remote code is used.
- **Vocabulary:** `--prompt` / `.dictionary` is passed as free-form context using the model's documented prompt input.
- **Language:** Supports automatic language identification or an explicit language via `--language`.
- **Timestamps:** The ASR output is text plus language metadata; this wrapper does not load the separate forced aligner. The common pipeline assigns chunk-level timing.
- **Loading:** bfloat16 on GPU and float32 on CPU. On AMD, the normal PyTorch HIP device path is used with `attn_implementation="sdpa"`; this avoids a FlashAttention dependency and uses PyTorch's supported attention kernels. No CUDA-only extension or `torch.compile` path is required.
- **Offline:** The prefetch command downloads the full checkpoint snapshot. When `--offline` is set, the processor and model loaders both use `local_files_only=True` in addition to the shared Hugging Face offline environment flags.
- **Hardware qualification:** The ROCm code path is configured for the AMD GPU, but actual inference on the RX 7700S remains to be tested locally.

## NVIDIA Nemotron 3.5 ASR — `nemotron`

- **Checkpoint:** `nvidia/nemotron-3.5-asr-streaming-0.6b`, a multilingual 600M-parameter RNNT model supporting 40 language locales.
- **Code:** `scripts/nemotron_pipeline.py`.
- **Transformers:** Requires 5.13.0 or later.
- **Runtime:** Native `AutoModelForRNNT` and `AutoProcessor`, used in offline generation mode on the common pipeline's pre-segmented audio.
- **Vocabulary:** The standard documented processor path has no dictionary/hotword parameter, so this engine does not receive `--prompt`.
- **Output:** This adapter returns decoded text; streaming caches and timestamp alignment are not currently retained in the pipeline's output.
- **Offline:** The standard model-prefetch command downloads the complete Hugging Face snapshot, including processor/tokenizer/configuration assets. With `--offline`, the shared Hugging Face offline environment flags prevent network access.
- **Qualification:** The wrapper has smoke-level coverage only; actual model loading and ROCm execution on the RX 7700S remain to be tested.


## Granite Speech — `granite` and `granite41`

- **Checkpoints:** `ibm-granite/granite-speech-5.0-2b` and `ibm-granite/granite-speech-4.1-2b`.
- **Code:** Both tags use `scripts/granite_pipeline.py`; the engine registry selects the checkpoint and output tag.
- **Runtime:** Transformers `AutoProcessor` and `AutoModelForSpeechSeq2Seq`.
- **Compatibility:** Both base checkpoints are documented for Transformers 4.52.1 and later.
- **Loading:** bfloat16 on GPU, float32 on CPU; model is put in evaluation mode.
- **Prompt construction:** The normal prompt asks for transcription with punctuation and capitalization. `--raw` requests an unpunctuated style. A vocabulary prompt is appended as a keyword list. For non-English transcription the wrapper explicitly says to transcribe the named language and not translate.
- **Translation:** `--translate-to LANG` requests speech translation and is separate from transcription.
- **Decoding:** Temperature and beam size map to generation options. Unless overridden, the token budget is approximately eight tokens per second of audio plus 64.
- **Chunking:** The wrapper's hard limit is 90 seconds; the shorter shared target is chosen to retain timestamp resolution.

Granite is prompt-conditioned, so prompt wording is part of the input and can affect output style.

## Parakeet TDT — `parakeet`

- **Checkpoint:** `nemo-parakeet-tdt-0.6b-v2`, English-only.
- **Code:** `scripts/parakeet_pipeline.py`.
- **Runtime:** `onnx-asr` with ONNX Runtime. This avoids a separate NeMo runtime and is independent of the Transformers version.
- **Device:** CPU only in this project; an ONNX ROCm execution provider is not configured.
- **Quantization:** int8 is the default; `--quantization fp32` disables quantization.
- **Inference:** Calls `recognize()` on the 16 kHz waveform and returns recognized text with chunk-level timing.
- **Options:** Only `--threads` is applied. The wrapper uses greedy decoding and has no prompt, sampling, beam-search or Whisper-threshold controls.
- **Model identifier:** `--model-id` expects an `onnx-asr` model name, not a Hugging Face repository ID.

## Kyutai STT — `kyutai`

- **Checkpoint:** `kyutai/stt-2.6b-en-trfs`, English-only.
- **Code:** `scripts/kyutai_pipeline.py`.
- **Runtime:** Native Transformers Kyutai speech-to-text classes; model card minimum is 4.53.0.
- **Audio conversion:** The shared pipeline supplies 16 kHz mono audio. The wrapper resamples each chunk to 24 kHz, which the model expects.
- **Streaming behavior:** The model has approximately 2.5 seconds of output delay. The offline wrapper appends silence so the final speech is flushed before the chunk ends.
- **Loading:** bfloat16 on GPU and float32 on CPU.
- **Processor detail:** Audio is supplied using the named `audio=` parameter because the processor's first positional parameter is images. The processor's batch is moved to the model device without coercing every tensor to the text model's dtype. In particular, the Mimi codec input remains float32 to match its float32 convolution biases.
- **Options:** Supports temperature, max-new-tokens, threads and seed. It has no prompt or beam-search input in this wrapper.

## Why use several models?

Fusion benefits from different systems making different errors. Different architectures, training data and decoding implementations can supply genuinely different candidate readings. Several similar checkpoints can still help, but correlated errors reduce the value of another vote.

Published benchmark WER is not a guarantee for your workload. Screen-reader speech, technical terms, names and room acoustics differ from benchmark datasets. Use [Comparing engines](comparing.md) with a manually checked reference to evaluate your recordings.

## Fun-ASR-Nano removed from the registry

The previous `funasr` adapter used `FunAudioLLM/Fun-ASR-Nano-2512-hf` (800M parameters). In the target workload it produced repeated fragments such as “one one one two two,” so it has been removed from the registry and model downloader rather than included as a default fusion vote. The alternative `Fun-ASR-MLT-Nano-2512` checkpoint is also 800M parameters, so it is not a larger-capacity replacement. The upstream comparison lists a 7.7B Fun-ASR model but marks it non-open-source; its estimated BF16 weights alone are about 15.4 GB before runtime overhead. It is not a public local checkpoint suitable for this project, and a 16 GB GPU would not provide comfortable headroom. No Fun-ASR engine is currently supported by this project.

## Other candidates evaluated

| Candidate | Dictionary / context capability | Compatibility and decision |
|---|---|---|
| Canary-Qwen / NeMo SALM integration (removed) | Model-specific audio-locator prompt | Removed from the active registry because its CUDA-specific PyTorch dependency path conflicts with the shared ROCm environment; do not treat the retained historical notes as a supported engine. |
| [Microsoft VibeVoice-ASR-HF](https://huggingface.co/microsoft/VibeVoice-ASR-HF) | Dedicated model-specific prompt path; not integrated with `.dictionary` | 16.7 GB BF16 weights alone, before inference overhead; exceeds both 8 GB and 16 GB targets. Research-only; see [higher-memory candidates](future-engines.md). |
| [Mistral Voxtral Mini 3B 2507](https://huggingface.co/mistralai/Voxtral-Mini-3B-2507) | Model card does not document the project's dictionary interface | About 9.5 GB FP16/BF16 GPU memory per model card; not a fit for 8 GB. A 16 GB GPU is a more plausible evaluation target, pending ROCm validation. See [higher-memory candidates](future-engines.md). |


## Shared option support

The common CLI provides a consistent interface, but each wrapper applies only options that have a meaningful native equivalent. An explicitly supplied unsupported option is reported once and ignored.

| Shared option | Whisper | Distil | Nemotron | Qwen / Qwen 0.6B | SenseVoice | Moonshine | Granite | Parakeet | Kyutai |
|---|---|---|---|---|---|---|---|---|---|
| `--language` | Code / auto | English-only | ISO locale | Language hint / auto | auto, en, zh, yue, ja, ko | English-only | Prompt instruction | English-only | English-only |
| `--temperature` | Yes | Yes | No | Yes | No | No | Yes | No | Yes |
| `--beam-size` | Yes | Yes | No | Yes | No | No | Yes | No | No |
| `--prompt` / dictionary | Initial prompt IDs | Initial prompt IDs | No | Free-form context | No | No | Keyword list | No | No |
| `--max-new-tokens` | Yes | Yes | Yes | Yes | No | No | Yes | No | Yes |
| `--threads` | PyTorch threads | PyTorch threads | PyTorch threads | PyTorch threads | ONNX threads | ONNX threads | PyTorch threads | ONNX threads | PyTorch threads |
| `--seed` | PyTorch seed | PyTorch seed | PyTorch seed | PyTorch seed | No | No | PyTorch seed | No | PyTorch seed |
| Whisper thresholds | Yes | Yes | No | No | No | No | No | No | No |


## Run an engine directly

Each wrapper accepts a recording or a non-recursive folder:

```bash
uv run scripts/whisper_pipeline.py RECORDING_OR_DIR
uv run scripts/distil_pipeline.py RECORDING_OR_DIR
uv run scripts/nemotron_pipeline.py RECORDING_OR_DIR
uv run scripts/qwen_pipeline.py RECORDING_OR_DIR
uv run scripts/qwen06_pipeline.py RECORDING_OR_DIR
uv run scripts/moonshine_pipeline.py RECORDING_OR_DIR
uv run scripts/sensevoice_pipeline.py RECORDING_OR_DIR
uv run scripts/granite_pipeline.py RECORDING_OR_DIR --tag granite41 --model-id ibm-granite/granite-speech-4.1-2b
uv run scripts/parakeet_pipeline.py RECORDING_OR_DIR --quantization fp32
uv run scripts/kyutai_pipeline.py RECORDING_OR_DIR
```


Use `--tag` when running more than one checkpoint through the same script, otherwise the outputs would share a directory.

## The separate whisper.cpp workflow

`scripts/whisperCPPPipeline.sh` is an independent Bash application using an installed whisper.cpp build. It is not run by `translate` and is not part of the Python engine registry. See [The whisper.cpp shell script](shell-script.md).


## Model loading and runtime map

The eleven registered ASR engines do not all share one inference stack. The following diagram maps each checkpoint family to its adapter and runtime. Model weights and runtime packages have separate licenses; see the [third-party license inventory](../reference/licenses.md).

```mermaid
flowchart TD
  A[Engine registry and selected tags] --> B[Whisper family]
  A --> C[Transformers speech models]
  A --> D[ONNX adapters]
  B --> B1[Whisper large-v3]
  B --> B2[Distil-Whisper large-v3 optional]
  B1 --> E[Transformers and PyTorch]
  B2 --> E
  C --> C1[Granite Speech 5.0 and 4.1]
  C --> C2[Qwen3-ASR 1.7B and 0.6B optional]
  C --> C3[Nemotron 3.5 ASR]
  C --> C4[Kyutai STT]
  C1 --> E
  C2 --> E
  C3 --> E
  C4 --> E
  D --> D1[Parakeet TDT]
  D --> D2[Moonshine Base optional]
  D --> D3[SenseVoice Small optional]
  D1 --> F[onnx-asr and ONNX Runtime]
  D2 --> G[sherpa-onnx]
  D3 --> G
  E --> H[GPU or CPU according to adapter support]
  F --> I[CPU inference in this project]
  G --> I
  H --> J[Common per-engine transcript artifacts]
  I --> J
```

### Registry inventory: role, checkpoint, runtime and device

| Tag | Status | Checkpoint | Adapter/runtime | Device path in this project |
|---|---|---|---|---|
| `whisper` | Default | `openai/whisper-large-v3` | Transformers / PyTorch | CUDA, ROCm or CPU fallback |
| `granite` | Default | `ibm-granite/granite-speech-5.0-2b` | Transformers / PyTorch | CUDA, ROCm or CPU fallback |
| `granite41` | Default | `ibm-granite/granite-speech-4.1-2b` | Granite adapter / Transformers | CUDA, ROCm or CPU fallback |
| `nemotron` | Default | `nvidia/nemotron-3.5-asr-streaming-0.6b` | Transformers RNNT | ROCm/CPU path; target inference not model-validated |
| `qwen` | Default | `Qwen/Qwen3-ASR-1.7B-hf` | Native Transformers | PyTorch CUDA/ROCm/CPU; target GPU qualification documented separately |
| `parakeet` | Default | `nvidia/parakeet-tdt-0.6b-v2` (onnx-asr model alias in CLI) | onnx-asr / ONNX Runtime | CPU only |
| `kyutai` | Default | `kyutai/stt-2.6b-en-trfs` | Transformers / PyTorch | CUDA, ROCm or CPU fallback |
| `distil` | Optional | `distil-whisper/distil-large-v3` | Transformers / PyTorch | CUDA, ROCm or CPU fallback |
| `qwen06` | Optional | `Qwen/Qwen3-ASR-0.6B-hf` | Native Transformers | PyTorch CUDA/ROCm/CPU; target GPU qualification documented separately |
| `moonshine` | Optional | `csukuangfj/sherpa-onnx-moonshine-base-en-int8` | sherpa-onnx | CPU only; English |
| `sensevoice` | Optional | `csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` | sherpa-onnx | CPU only; supported language set described above |

The registry is the source of truth for supported engine tags. This table is a navigation summary: the preceding model sections remain authoritative for language coverage, chunking, decoding controls, prompt support, quantization, validation status and model-specific limitations. Do not infer runtime support from a model publisher's upstream capabilities; this table describes this repository's adapter.
