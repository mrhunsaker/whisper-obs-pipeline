# Speech engines and models

The `translate` application registers **seven Python ASR engines**: six core engines run by default, plus optional Distil-Whisper. They run sequentially in separate subprocesses so each model can release memory before the next loads. Distil-Whisper is optional because it is a sibling of the existing Whisper checkpoint, not an independent architecture; including it by default would give one model family extra votes in fusion. Use `--engines all` to run every registered engine. The original whisper.cpp Bash workflow is separate and is not included.

The application defaults to English. Whisper and Qwen can use automatic language identification when passed `--language auto`; the Parakeet v2 and Kyutai checkpoints configured here are English-only.

## At a glance

| Tag | Default model ID | Model / implementation | Runtime | Device policy | Hard chunk limit |
|---|---|---|---|---|---:|
| `whisper` | `openai/whisper-large-v3` | Whisper encoder-decoder ASR | Transformers + PyTorch | ROCm GPU, CPU fallback | 30 s |
| `qwen` | `Qwen/Qwen3-ASR-1.7B` | Qwen3-ASR | `qwen-asr` Transformers backend | ROCm GPU, CPU fallback | 30 s |
| `granite` | `ibm-granite/granite-speech-5.0-2b` | Granite Speech 5.0 | Transformers speech seq2seq | ROCm GPU, CPU fallback | 90 s |
| `granite41` | `ibm-granite/granite-speech-4.1-2b` | Granite Speech 4.1 | Same Granite wrapper, alternate checkpoint | ROCm GPU, CPU fallback | 90 s |
| `parakeet` | `nemo-parakeet-tdt-0.6b-v2` | Parakeet TDT transducer | `onnx-asr` + ONNX Runtime | CPU only | 20 s |
| `kyutai` | `kyutai/stt-2.6b-en-trfs` | Kyutai streaming STT, run offline | Transformers + PyTorch | ROCm GPU, CPU fallback | Script default |
| `distil` (optional) | `distil-whisper/distil-large-v3` | Distilled Whisper large-v3, English-only | Transformers + PyTorch | ROCm GPU, CPU fallback | 30 s |

The hard chunk limit is a safety bound per inference call. The shared segmentation target defaults to 15 seconds; smaller targets generally produce finer transcript interleaving but require more model calls.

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
- **Transformers compatibility:** the official model card supports Transformers 4.39 and later, so it is compatible with this project's exact `transformers==4.57.6` pin. No dependency changes are needed.
- **Vocabulary:** supports the same `.dictionary` and `--prompt` path as Whisper. Terms are encoded as Whisper initial-prompt token IDs and capped at 224 tokens. This is contextual spelling bias, not a guarantee that every term will be recognized.
- **Timestamps:** uses Whisper's timestamped output chunks.
- **Language:** English only. The wrapper forces English when `--language auto` is requested and rejects explicit non-English languages.
- **Why optional:** Distil-Whisper is derived from the same Whisper large-v3 teacher and shares its architecture. It is valuable as a faster independent decoding checkpoint and as an accuracy/speed comparison, but it should not automatically receive a seventh equal vote alongside the other six systems. Run it explicitly with `--engines distil`, or include it in the full registry with `--engines all`.

The Distil-Whisper project reports 6.3x relative latency versus Whisper large-v3 and similar long-form benchmark WER, but those are published benchmark results, not a prediction for screen-reader audio or your microphone recordings. See the [official Distil-Whisper model card](https://huggingface.co/distil-whisper/distil-large-v3) and [project benchmark summary](https://github.com/huggingface/distil-whisper).

## Qwen3-ASR — `qwen`

- **Checkpoint:** `Qwen/Qwen3-ASR-1.7B`; `Qwen/Qwen3-ASR-0.6B` is a smaller alternative.
- **Code:** `scripts/qwen_pipeline.py`.
- **Runtime:** The `qwen-asr` package using its Transformers backend. This project does not use vLLM.
- **Loading:** bfloat16 on GPU, float32 on CPU, inference batch size one.
- **Input:** Each audio chunk is written to a temporary WAV because that is the most consistently supported `qwen-asr` input form.
- **Vocabulary:** The common `--prompt` becomes Qwen's `context`, which is intended for terminology, names and hot words.
- **Decoding:** Temperature maps to `do_sample` and `temperature`; beam size maps to `num_beams`; max-new-tokens is passed to the model.
- **Language:** The wrapper converts language codes such as `en` to names such as `English`; `auto` leaves identification to the model.

The wrapper retries with model defaults only when optional generation arguments are rejected. It does not hide unrelated input, shape or runtime errors.

## Granite Speech — `granite` and `granite41`

- **Checkpoints:** `ibm-granite/granite-speech-5.0-2b` and `ibm-granite/granite-speech-4.1-2b`.
- **Code:** Both tags use `scripts/granite_pipeline.py`; the engine registry selects the checkpoint and output tag.
- **Runtime:** Transformers `AutoProcessor` and `AutoModelForSpeechSeq2Seq`.
- **Loading:** bfloat16 on GPU, float32 on CPU; model is put in evaluation mode.
- **Prompt construction:** The normal prompt asks for transcription with punctuation and capitalization. `--raw` requests an unpunctuated style. A vocabulary prompt is appended as a keyword list. For non-English transcription the wrapper explicitly says to transcribe the named language and not translate.
- **Translation:** `--translate-to LANG` requests speech translation and is separate from transcription.
- **Decoding:** Temperature and beam size map to generation options. Unless overridden, the token budget is approximately eight tokens per second of audio plus 64.
- **Chunking:** The wrapper's hard limit is 90 seconds; the shorter shared target is chosen to retain timestamp resolution.

Granite is prompt-conditioned, so prompt wording is part of the input and can affect output style.

## Parakeet TDT — `parakeet`

- **Checkpoint:** `nemo-parakeet-tdt-0.6b-v2`, English-only.
- **Code:** `scripts/parakeet_pipeline.py`.
- **Runtime:** `onnx-asr` with ONNX Runtime. This avoids NeMo or Transformers 5.x dependencies that would conflict with the pinned Transformers/PyTorch ROCm environment.
- **Device:** CPU only in this project; an ONNX ROCm execution provider is not configured.
- **Quantization:** int8 is the default; `--quantization fp32` disables quantization.
- **Inference:** Calls `recognize()` on the 16 kHz waveform and returns recognized text with chunk-level timing.
- **Options:** Only `--threads` is applied. The wrapper uses greedy decoding and has no prompt, sampling, beam-search or Whisper-threshold controls.
- **Model identifier:** `--model-id` expects an `onnx-asr` model name, not a Hugging Face repository ID.

## Kyutai STT — `kyutai`

- **Checkpoint:** `kyutai/stt-2.6b-en-trfs`, English-only.
- **Code:** `scripts/kyutai_pipeline.py`.
- **Runtime:** Native Transformers Kyutai speech-to-text classes.
- **Audio conversion:** The shared pipeline supplies 16 kHz mono audio. The wrapper resamples each chunk to 24 kHz, which the model expects.
- **Streaming behavior:** The model has approximately 2.5 seconds of output delay. The offline wrapper appends silence so the final speech is flushed before the chunk ends.
- **Loading:** bfloat16 on GPU and float32 on CPU.
- **Processor detail:** Audio is supplied using the named `audio=` parameter because the processor's first positional parameter is images. The processor's batch is moved to the model device without coercing every tensor to the text model's dtype. In particular, the Mimi codec input remains float32 to match its float32 convolution biases.
- **Options:** Supports temperature, max-new-tokens, threads and seed. It has no prompt or beam-search input in this wrapper.

## Why use several models?

Fusion benefits from different systems making different errors. Different architectures, training data and decoding implementations can supply genuinely different candidate readings. Several similar checkpoints can still help, but correlated errors reduce the value of another vote.

Published benchmark WER is not a guarantee for your workload. Screen-reader speech, technical terms, names and room acoustics differ from benchmark datasets. Use [Comparing engines](comparing.md) with a manually checked reference to evaluate your recordings.

## Other candidates evaluated

The following models are relevant to the project, but are not all suitable for the shared environment. The hard compatibility boundary is `transformers==4.57.6`; do not upgrade it in the main environment merely to add one model.

| Candidate | Dictionary / context capability | Compatibility and decision |
|---|---|---|
| **Distil-Whisper large-v3** | Whisper initial prompt IDs; accepts the same `.dictionary` path | **Added as optional `distil`.** Official model card supports Transformers 4.39+, so it fits 4.57.6. English-only and derived from Whisper large-v3, so excluded from the default vote. |
| **Fun-ASR-Nano (HF export)** | Strong fit: processor accepts `keywords` and free-form `prompt` | **Not added to this environment.** The official Transformers-native export documents Transformers 5.17.0. It also lacks the CTC branch used for native timestamps in this export. Revisit only in an isolated runtime or after a compatible 4.x implementation is published. |
| **VibeVoice-ASR** | Custom hotwords; long-form transcription with timestamps and diarization | **Not added.** Its Transformers integration requires 5.3.0 or later, outside the pin. Its joint diarization/structured output also needs a deliberate adapter to the pipeline's per-track JSON contract. |
| **Nemotron 3.5 ASR Streaming** | No equivalent `.dictionary`/hotword input is documented in its standard Transformers example | **Not added.** The Hugging Face Transformers integration starts at 5.13.0. The RNNT/streaming output would need a dedicated wrapper and timestamp mapping. |
| **Canary / Canary-Qwen** | Prompt/task controls, but no simple general vocabulary list exposed by the current standard integration | **Not added.** The current Transformers integration is in the 5.x model documentation; the established Canary-Qwen path uses NeMo, which would add a separate dependency/runtime stack. |
| **SeACo-Paraformer** | Native contextual hotwords | **Not selected for this English workflow.** The published contextual Paraformer checkpoints and examples are Mandarin-focused; this would be useful for a Chinese-language fork, not a general English engine. |

Sources for the compatibility decisions: [Distil-Whisper](https://huggingface.co/distil-whisper/distil-large-v3), [Fun-ASR-Nano Transformers export](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-hf), [VibeVoice-ASR](https://huggingface.co/microsoft/VibeVoice-ASR-HF), [Nemotron 3.5 ASR](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b), [Canary-Qwen](https://huggingface.co/nvidia/canary-qwen-2.5b), and [FunASR contextual Paraformer](https://modelscope.github.io/FunASR/api.html).

The strongest future dictionary-capable candidate is Fun-ASR-Nano, but its current official Transformers export is a 5.x-only package. It should be integrated only as a separate environment/subprocess, not by changing the shared lockfile. Before doing that, verify actual word-level timing or accept chunk-level timing, and benchmark it against the current models on the same recordings.

## Shared option support

The common CLI provides a consistent interface, but each wrapper applies only options that have a meaningful native equivalent. An explicitly supplied unsupported option is reported once and ignored.

| Shared option | Whisper | Distil | Qwen | Granite | Parakeet | Kyutai |
|---|---|---|---|---|---|---|
| `--language` | Code / auto | English-only | Full language name / auto | Prompt instruction for non-English | English-only | English-only |
| `--temperature` | Yes | Yes | Yes | Yes | No | Yes |
| `--beam-size` | Yes | Yes | Yes | Yes | No | No |
| `--prompt` / dictionary | Initial prompt IDs | Initial prompt IDs | Context | Keyword list | No | No |
| `--max-new-tokens` | Yes | Yes | Yes | Yes | No | Yes |
| `--threads` | PyTorch threads | PyTorch threads | PyTorch threads | PyTorch threads | ONNX intra-op threads | PyTorch threads |
| `--seed` | PyTorch seed | PyTorch seed | PyTorch seed | PyTorch seed | No | PyTorch seed |
| Whisper thresholds | Yes | Yes | No | No | No | No |

The default engine set excludes `distil`; `--engines all` includes it. `--engines default` is the same as the six core engines. See the generated [CLI reference](../reference/cli.md) for the full command options. Model-specific options are shown by each script's `--help`.

## Run an engine directly

Each wrapper accepts a recording or a non-recursive folder:

```bash
uv run scripts/whisper_pipeline.py RECORDING_OR_DIR
uv run scripts/distil_pipeline.py RECORDING_OR_DIR
uv run scripts/qwen_pipeline.py RECORDING_OR_DIR --model-id Qwen/Qwen3-ASR-0.6B
uv run scripts/granite_pipeline.py RECORDING_OR_DIR --tag granite41 --model-id ibm-granite/granite-speech-4.1-2b
uv run scripts/parakeet_pipeline.py RECORDING_OR_DIR --quantization fp32
uv run scripts/kyutai_pipeline.py RECORDING_OR_DIR
```

Use `--tag` when running more than one checkpoint through the same script, otherwise the outputs would share a directory.

## The separate whisper.cpp workflow

`scripts/whisperCPPPipeline.sh` is an independent Bash application using an installed whisper.cpp build. It is not run by `translate` and is not part of the six-engine registry. See [The whisper.cpp shell script](shell-script.md).
