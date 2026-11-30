# Speech engines and models

The `translate` application registers **eleven Python ASR engines**: eight core engines run by default, plus optional Distil-Whisper, Canary-Qwen and SeACo-Paraformer. They run sequentially in separate subprocesses so each model can release memory before the next loads. Distil-Whisper is optional because it is a sibling of the existing Whisper checkpoint, not an independent architecture; including it by default would give one model family extra votes in fusion. Use `--engines all` to run every registered engine. The original whisper.cpp Bash workflow is separate and is not included.

The shared environment now targets `transformers>=5.17.0`. The legacy Qwen ASR wrapper is deliberately not registered or installed: its `qwen-asr` package pins Transformers to exactly 4.57.6. The file `scripts/qwen_pipeline.py` is retained for reference/manual use in a separate 4.57.6 environment. Canary-Qwen is a separate NeMo model and does not use the legacy `qwen-asr` package. Qwen remains available as an optional *fusion judge* (`--judge qwen`); that is a separate causal-language-model role, not a registered ASR engine.

The application defaults to English. Whisper and VibeVoice support automatic language detection; Fun-ASR and Nemotron accept explicit language conditioning. The configured Parakeet v2 and Kyutai checkpoints are English-only.

## At a glance

| Tag | Default model ID | Model / implementation | Runtime | Device policy | Hard chunk limit |
|---|---|---|---|---|---:|
| `whisper` | `openai/whisper-large-v3` | Whisper encoder-decoder ASR | Transformers + PyTorch | ROCm GPU, CPU fallback | 30 s |
| `granite` | `ibm-granite/granite-speech-5.0-2b` | Granite Speech 5.0 | Transformers speech seq2seq | ROCm GPU, CPU fallback | 90 s |
| `granite41` | `ibm-granite/granite-speech-4.1-2b` | Granite Speech 4.1 | Same Granite wrapper, alternate checkpoint | ROCm GPU, CPU fallback | 90 s |
| `parakeet` | `nemo-parakeet-tdt-0.6b-v2` | Parakeet TDT transducer | `onnx-asr` + ONNX Runtime | CPU only | 20 s |
| `kyutai` | `kyutai/stt-2.6b-en-trfs` | Kyutai streaming STT, run offline | Transformers + PyTorch | ROCm GPU, CPU fallback | Script default |
| `funasr` | `FunAudioLLM/Fun-ASR-Nano-2512-hf` | Fun-ASR-Nano, English/Chinese/Japanese | Transformers 5.17+ | CPU supported; ROCm not validated | 30 s |
| `vibevoice` | `microsoft/VibeVoice-ASR-HF` | VibeVoice-ASR, multilingual long-form | Transformers 5.3+ | ROCm/CPU not model-tested | 60 s |
| `nemotron` | `nvidia/nemotron-3.5-asr-streaming-0.6b` | Nemotron 3.5 ASR, 40 locales | Transformers 5.13+ | ROCm/CPU not model-tested | 30 s |
| `canary-qwen` (optional) | `nvidia/canary-qwen-2.5b` | Canary-Qwen 2.5B SpeechLM2 | NeMo | NVIDIA GPU / CPU fallback; AMD unverified | 30 s |
| `seaco` (optional) | `iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404` | Mandarin SeACo-Paraformer | FunASR toolkit | CPU/GPU toolkit backend | 30 s |
| `distil` (optional) | `distil-whisper/distil-large-v3` | Distilled Whisper large-v3, English-only | Transformers + PyTorch | ROCm GPU, CPU fallback | 30 s |

The hard chunk limit is a safety bound per inference call. The shared segmentation target defaults to 15 seconds; smaller targets generally produce finer transcript interleaving but require more model calls.

## Transformers compatibility

| Engine/model | Documented minimum or pin | Notes |
|---|---:|---|
| Whisper large-v3 | At least 4.25.1 is documented | Standard Transformers Whisper implementation; current 5.x line is supported |
| Distil-Whisper large-v3 | 4.39 | Official model card minimum |
| Granite Speech 5.0 | 4.52.1 | Native Transformers implementation |
| Granite Speech 4.1 base | 4.52.1 | This registry uses the base 4.1 checkpoint, not the newer 4.1 Plus checkpoint |
| Kyutai STT 2.6B | 4.53.0 | Native Transformers implementation |
| Fun-ASR-Nano HF export | 5.17.0 | The native checkpoint is not supported by 5.16.1; upstream quickstart also tests with PyTorch 2.10.0 |
| VibeVoice-ASR | 5.3.0 | Native Transformers implementation |
| Nemotron 3.5 ASR | 5.13.0 | Native RNNT model implementation |
| Canary-Qwen 2.5B | Not applicable | NeMo SpeechLM2 / SALM; not a Transformers model |
| SeACo-Paraformer | Not applicable | FunASR toolkit with contextual hotwords; Mandarin-only |
| Parakeet TDT v2 in this project | Not applicable | Runs through ONNX Runtime, not Transformers |
| Legacy Qwen3-ASR wrapper | Exactly 4.57.6 | `qwen-asr==0.0.6` pins this exact version; it is not installed or registered by this project |

The shared Transformers minimum is `transformers>=5.17.0`, the highest documented minimum among the Transformers-based candidates. Canary-Qwen uses the separate NeMo runtime and SeACo uses FunASR; install their optional extras with `uv sync --extra canary-qwen` or `uv sync --extra seaco`. The legacy Qwen package's exact 4.57.6 constraint is not part of the shared dependencies. The project still uses its existing ROCm PyTorch source; the new model wrappers have not been exercised with real weights on the target AMD GPU.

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

## Fun-ASR-Nano — `funasr`

- **Checkpoint:** `FunAudioLLM/Fun-ASR-Nano-2512-hf`, an approximately 0.8B-parameter checkpoint supporting English, Chinese and Japanese. The 31-language MLT model is a separate checkpoint.
- **Code:** `scripts/funasr_pipeline.py`.
- **Runtime:** Native Transformers `AutoProcessor` and `AutoModelForSpeechSeq2Seq`; no FunASR toolkit or remote Python code is used.
- **Transformers:** Requires 5.17.0 or later. The wrapper pins the official HF model revision used in the upstream quickstart.
- **Vocabulary:** The native Transformers processor accepts both a free-form `prompt` and a `keywords` list. The shared `.dictionary` terms are passed as contextual prompt text and parsed into the native keyword list.
- **Timestamps:** The HF export omits the native CTC branch, so this wrapper returns text without model-native word/character timestamps. The common segmentation boundaries still place each chunk in the merged transcript.
- **Runtime qualification:** Upstream's current native quickstart specifies Transformers 5.17.0 and PyTorch 2.10.0. The project has not validated this checkpoint on ROCm or with its existing PyTorch wheel; treat GPU support as unverified until tested locally.

## Microsoft VibeVoice-ASR — `vibevoice`

- **Checkpoint:** `microsoft/VibeVoice-ASR-HF`, multilingual ASR with long-form context.
- **Code:** `scripts/vibevoice_pipeline.py`.
- **Transformers:** Requires 5.3.0 or later.
- **Vocabulary:** The processor accepts a contextual prompt, so the shared dictionary is forwarded as context.
- **Audio:** The wrapper resamples the common 16 kHz input to the model's 24 kHz input rate.
- **Output:** VibeVoice can produce structured speaker/timestamp output. This adapter asks for transcription-only text because OBS microphone and screen-reader tracks are already separated; it does not currently preserve the model's speaker/timestamp structure in JSON.
- **Qualification:** No real checkpoint inference has been run on the target AMD GPU.

## NVIDIA Nemotron 3.5 ASR — `nemotron`

- **Checkpoint:** `nvidia/nemotron-3.5-asr-streaming-0.6b`, a multilingual 600M-parameter RNNT model supporting 40 language locales.
- **Code:** `scripts/nemotron_pipeline.py`.
- **Transformers:** Requires 5.13.0 or later.
- **Runtime:** Native `AutoModelForRNNT` and `AutoProcessor`, used in offline generation mode on the common pipeline's pre-segmented audio.
- **Vocabulary:** The standard documented processor path has no dictionary/hotword parameter, so this engine does not receive `--prompt`.
- **Output:** This adapter returns decoded text; streaming caches and timestamp alignment are not currently retained in the pipeline's output.
- **Qualification:** The wrapper has smoke-level import coverage only; actual model loading and ROCm execution remain to be tested.

## NVIDIA Canary-Qwen 2.5B — `canary-qwen` (optional)

- **Checkpoint:** `nvidia/canary-qwen-2.5b`, a 2.5B SpeechLM2/SALM model.
- **Code:** `scripts/canary_qwen_pipeline.py`.
- **Runtime:** NVIDIA NeMo `SALM.from_pretrained`; this is not a Transformers model.
- **Installation:** Optional NeMo Speech extra: `uv sync --extra canary-qwen`. The current upstream NeMo Speech project requires PyTorch 2.7 or later; CPU inference is possible but slow.
- **Prompting:** Uses the model's audio-locator token in a task prompt. The shared dictionary is appended as vocabulary guidance.
- **Output:** Generated token IDs are decoded through the model tokenizer; word-level timestamps are not retained.
- **Qualification:** The upstream model is documented for NVIDIA GPU architectures. ROCm/AMD support is not established; CPU fallback remains available. This wrapper has smoke-level coverage only, not real model inference.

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

## SeACo-Paraformer — `seaco` (optional)

- **Checkpoint:** `iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404`, a Mandarin contextual-biasing Paraformer.
- **Code:** `scripts/seaco_pipeline.py`.
- **Runtime:** FunASR toolkit `AutoModel`; this is not the native Fun-ASR-Nano Transformers export.
- **Installation:** Optional dependency: `uv sync --extra seaco`.
- **Hotwords:** The shared dictionary is sent through FunASR's singular `hotword` argument as a whitespace-separated string.
- **Language:** Mandarin-only. Run it explicitly with `--engines seaco --language zh`; it is excluded from default English runs.
- **Qualification:** Model loading and GPU/ROCm inference have not been validated in this project.

## Why use several models?

Fusion benefits from different systems making different errors. Different architectures, training data and decoding implementations can supply genuinely different candidate readings. Several similar checkpoints can still help, but correlated errors reduce the value of another vote.

Published benchmark WER is not a guarantee for your workload. Screen-reader speech, technical terms, names and room acoustics differ from benchmark datasets. Use [Comparing engines](comparing.md) with a manually checked reference to evaluate your recordings.

## Other candidates evaluated

| Candidate | Dictionary / context capability | Compatibility and decision |
|---|---|---|
| **Canary-Qwen** | Text task prompting through NeMo SALM | **Added as optional** because it uses a separate NeMo runtime and its published hardware targets are NVIDIA GPUs. |
| **SeACo-Paraformer** | Native contextual hotwords | **Added as optional** for Mandarin recognition; excluded from default English runs. |

Fun-ASR, VibeVoice and Nemotron use the shared Transformers runtime. Canary-Qwen and SeACo-Paraformer are integrated through their separate toolkits. Model weights have not been downloaded or exercised in this change. Validate actual GPU inference, transcript quality and memory on the same representative recordings before treating any new engine as production-verified.

## Shared option support

The common CLI provides a consistent interface, but each wrapper applies only options that have a meaningful native equivalent. An explicitly supplied unsupported option is reported once and ignored.

| Shared option | Whisper | Distil | Fun-ASR | VibeVoice | Nemotron | Canary-Qwen | SeACo | Granite | Parakeet | Kyutai |
|---|---|---|---|---|---|---|---|---|---|---|
| `--language` | Code / auto | English-only | ISO code | Auto-detect | Locale / auto | Prompt only | Mandarin-only (`zh`) | Prompt instruction | English-only | English-only |
| `--temperature` | Yes | Yes | Yes | Yes | No | No | No | Yes | No | Yes |
| `--beam-size` | Yes | Yes | Yes | Yes | No | No | No | Yes | No | No |
| `--prompt` / dictionary | Initial prompt IDs | Initial prompt IDs | Prompt + keywords | Context | No | Task prompt | Hotword | Keyword list | No | No |
| `--max-new-tokens` | Yes | Yes | Yes | Yes | Yes | Yes | No | Yes | No | Yes |
| `--threads` | PyTorch threads | PyTorch threads | PyTorch threads | PyTorch threads | PyTorch threads | PyTorch threads | PyTorch threads | PyTorch threads | ONNX intra-op threads | PyTorch threads |
| `--seed` | PyTorch seed | PyTorch seed | PyTorch seed | PyTorch seed | PyTorch seed | PyTorch seed | PyTorch seed | PyTorch seed | No | PyTorch seed |
| Whisper thresholds | Yes | Yes | No | No | No | No | No | No | No | No |

The default engine set excludes `distil`, `canary-qwen` and `seaco`; `--engines all` includes all optional engines. `--engines default` runs the eight core engines. See the generated [CLI reference](../reference/cli.md) for the full command options. Model-specific options are shown by each script's `--help`.

## Run an engine directly

Each wrapper accepts a recording or a non-recursive folder:

```bash
uv run scripts/whisper_pipeline.py RECORDING_OR_DIR
uv run scripts/distil_pipeline.py RECORDING_OR_DIR
uv run scripts/funasr_pipeline.py RECORDING_OR_DIR
uv run scripts/vibevoice_pipeline.py RECORDING_OR_DIR
uv run scripts/nemotron_pipeline.py RECORDING_OR_DIR
uv run scripts/canary_qwen_pipeline.py RECORDING_OR_DIR\nuv run scripts/seaco_pipeline.py RECORDING_OR_DIR --language zh
uv run scripts/granite_pipeline.py RECORDING_OR_DIR --tag granite41 --model-id ibm-granite/granite-speech-4.1-2b
uv run scripts/parakeet_pipeline.py RECORDING_OR_DIR --quantization fp32
uv run scripts/kyutai_pipeline.py RECORDING_OR_DIR
```

The legacy `scripts/qwen_pipeline.py` is intentionally retained but is not in the engine registry. It requires its own isolated environment with `qwen-asr` and Transformers 4.57.6; do not install that package into the shared environment. Canary-Qwen is a different model and uses NeMo.

Use `--tag` when running more than one checkpoint through the same script, otherwise the outputs would share a directory.

## The separate whisper.cpp workflow

`scripts/whisperCPPPipeline.sh` is an independent Bash application using an installed whisper.cpp build. It is not run by `translate` and is not part of the Python engine registry. See [The whisper.cpp shell script](shell-script.md).
