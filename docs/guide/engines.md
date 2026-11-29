# Speech engines

Seven engines transcribe every recording. They are deliberately different (different architectures, different training data, different makers) because the fusion step gets its power from independent engines making independent mistakes. Every recording is English, so all engines are configured for English.

## At a glance

| Tag | Model | Runs on | Timestamps | Punctuation (expected) |
|---|---|---|---|---|
| `whispercpp` | Whisper large-v3 (ggml) | whisper.cpp (your build's GPU backend) | Segment level | Yes |
| `whisper` | `openai/whisper-large-v3` | PyTorch on the ROCm GPU, CPU fallback | Segment level | Yes |
| `qwen` | `Qwen/Qwen3-ASR-1.7B` | PyTorch on the ROCm GPU, CPU fallback | Per chunk | Yes |
| `granite` | `ibm-granite/granite-speech-5.0-2b` (October 2026) | PyTorch on the ROCm GPU, CPU fallback | Per chunk | Yes |
| `granite41` | `ibm-granite/granite-speech-4.1-2b` | PyTorch on the ROCm GPU, CPU fallback | Per chunk | Yes |
| `parakeet` | `nemo-parakeet-tdt-0.6b-v2` (English) | ONNX Runtime, CPU only | Per chunk | Yes |
| `kyutai` | `kyutai/stt-2.6b-en-trfs` | PyTorch on the ROCm GPU, CPU fallback | Per chunk | Check on your audio |

The punctuation column reflects what the models' documentation leads to expect; it does not affect fusion, which ignores punctuation when comparing. "Per chunk" means one timed text per speech chunk (about 15 seconds by default; see [`--target-s`](pipeline.md#only-speech-goes-to-the-model)).

## Reported accuracy

For orientation only. These are the English average word error rates (lower is better) that the models' own pages and the Open ASR Leaderboard reported when this was written. They were not measured on your audio, your microphone or a screen reader's synthetic voice.

| Model | Reported English average WER |
|---|---|
| Granite Speech 4.1 2B | about 5.3 % |
| Qwen3-ASR 1.7B | 5.76 % |
| Parakeet TDT 0.6B v2 | about 6 % |
| Kyutai STT 2.6B | 6.40 % |
| Whisper large-v3 | 7.44 % |
| Granite Speech 5.0 2B | not listed in this documentation |

Public benchmarks are mostly clean read speech and meetings. A screen reader reading interface text is a different kind of audio, so measure on your own recordings: [Comparing engines](comparing.md) shows how.

## Shared options and each engine's own terms

Every engine, and `translate`, accepts the same decoding options. Each engine translates them into its own terminology, because the models do not agree on names: what one calls `temperature` another sets through `do_sample`, and Qwen calls the vocabulary hint "context" where Whisper calls it a "prompt". An option an engine cannot apply is reported once and ignored, never silently dropped. When an option is not set, every engine keeps its own default.

| Shared option | whisper.cpp | `whisper` | `qwen` | `granite` / `granite41` | `parakeet` | `kyutai` |
|---|---|---|---|---|---|---|
| `--language` | `--language` | `language` | `language` (full name) | wording of the prompt (only for non-English) | English model | English model |
| `--temperature` | `--temperature`, plus `--temperature-inc 0` when it is 0 | `temperature`, with `do_sample` above 0 | `do_sample` and `temperature` | `do_sample` and `temperature` | not available | `do_sample` and `temperature` |
| `--beam-size` | `--beam-size` | `num_beams` | `num_beams` | `num_beams` | not available | not available |
| `--prompt` | `--prompt` | `prompt_ids` (initial prompt) | `context` (system prompt) | keyword list in the prompt | not available | not available |
| `--max-new-tokens` | not available | `max_new_tokens` | `max_new_tokens` | `max_new_tokens` | not available | `max_new_tokens` |
| `--threads` | `--threads` | PyTorch intra-op threads | PyTorch intra-op threads | PyTorch intra-op threads | ONNX Runtime intra-op threads | PyTorch intra-op threads |
| `--seed` | not available | `torch.manual_seed` | `torch.manual_seed` | `torch.manual_seed` | not available | `torch.manual_seed` |
| `--no-speech-threshold` | `--no-speech-thold` | `no_speech_threshold` | not available | not available | not available | not available |
| `--logprob-threshold` | `--logprob-thold` | `logprob_threshold` | not available | not available | not available | not available |
| `--compression-ratio-threshold` | `--entropy-thold` | `compression_ratio_threshold` | not available | not available | not available | not available |

The same matrix, generated from the code, is in the [command-line reference](../reference/cli.md#which-engines-apply-which-shared-option).

Notes on the options:

- **`--temperature 0`** means deterministic greedy decoding for every engine that has the setting. For whisper.cpp this also turns off its automatic retry at higher temperatures, so 0 really is deterministic.
- **`--prompt`** is a vocabulary hint, not an instruction. Use it for names and jargon, for example `--prompt "NVDA, JAWS, ARIA"`. It nudges spelling; it does not make a model follow commands.
- **The three thresholds** are the Whisper family's hallucination guards. Setting any of them also turns on Whisper's temperature fallback ladder (0.0, 0.2, up to 1.0), the same ladder whisper.cpp uses. whisper.cpp calls the compression-ratio guard the "entropy threshold".
- **`--language`** defaults to `en`. `--language auto` lets Whisper and Qwen detect the language per chunk; Parakeet v2 and Kyutai are English-only and accept `en` silently.
- **`--seed`** only matters together with `--temperature` above 0.
- If a model rejects a decoding-option combination with an argument error, the engine reports it once and decodes with its defaults for the rest of the run. GPU and memory errors are never handled this way; they trigger the [CPU fallback](pipeline.md#device-selection-and-fallback).

With `translate`, the options apply to every engine at once:

```bash
uv run translate DIR --temperature 0 --beam-size 5 --prompt "NVDA, JAWS, ARIA" --threads 8
```

## The engines in detail

### whispercpp

Whisper large-v3 in the ggml format, run by `whisper-cli` from your whisper.cpp build, exactly as `whisperCPPPipeline.sh --split-speakers` does. Defaults to `ggml-large-v3.bin` with `--language en`. It uses a Silero VAD model if one is in `<whisper-home>/models` (strongly recommended: see [Building whisper.cpp](../getting-started/whisper-cpp.md#voice-activity-detection-recommended-for-split-mode)). It reads the same `mic.wav` / `nvda.wav` as the other engines and writes into `<name>/whispercpp/`.

whisper.cpp-specific options live on `translate`: `--whisper-home`, `--whisper-model`, `--vad-model`, `--whisper-device` and `--whisper-no-gpu`. The shared decoding options (`--temperature`, `--beam-size`, `--prompt`, `--threads`, the thresholds) are translated into `whisper-cli`'s own flags. The engine is skipped when no whisper.cpp location is given.

### whisper

The same model family through Hugging Face Transformers and PyTorch, so it uses the ROCm stack like the other PyTorch engines and gives you a second, independent Whisper decode. Runs in fp16 on the GPU and fp32 on the CPU. Uses Whisper's own sub-segment timestamps. Extra option: `--translate` (Whisper's built-in translate-to-English task). Spelling hints go through the shared `--prompt`. Model alternatives: `--model-id openai/whisper-large-v3-turbo` is about three times faster at slightly lower accuracy.

### qwen

Qwen3-ASR, a speech recognizer from the Qwen family, through the `qwen-asr` package. English is requested explicitly. The shared `--prompt` becomes its `context`. `--model-id Qwen/Qwen3-ASR-0.6B` is a smaller, faster alternative.

### granite and granite41

IBM's Granite Speech models are speech-language models prompted with a text instruction. This project uses the punctuating prompt `transcribe the speech with proper punctuation and capitalization.`. The same script serves both versions:

```bash
uv run scripts/granite_pipeline.py DIR                                                   # 5.0 2B -> granite/
uv run scripts/granite_pipeline.py DIR --tag granite41 --model-id ibm-granite/granite-speech-4.1-2b
```

Extra options: `--raw` (an unpunctuated prompt) and `--translate-to LANG` (speech translation; for transcription leave it unset). Bias words go through the shared `--prompt`, which Granite receives as a keyword list. The granite models accept long segments (the script's hard limit is 90 s); the 15 s default chunk size is a deliberate choice for timestamp precision.

### parakeet

NVIDIA's Parakeet TDT 0.6B v2, the English-only model, run through the `onnx-asr` package on ONNX Runtime. **It does not use PyTorch and always runs on the CPU.** Its PyTorch loaders need NeMo or Transformers 5.x, which conflict with this project's `transformers==4.57.6` pin and would try to replace the ROCm PyTorch. The ONNX route avoids both problems. int8 quantization is the default (`--quantization fp32` is available). It is still much faster than real time on a modern laptop CPU. `--model-id nemo-parakeet-tdt-0.6b-v3` selects the 25-language model. Note that `--model-id` here is an `onnx-asr` model name, not a Hugging Face repository id.

### kyutai

Kyutai STT 2.6B English. It is a streaming model with a delay of about 2.5 seconds between speech and text, and it expects 24 kHz audio. The script resamples each chunk from 16 kHz and appends silence so the last words are flushed. Whether its output is punctuated is worth checking on your audio. It does not matter for fusion: comparison ignores punctuation, and the final text takes its punctuation from the best-formatted engine.

## Picking a subset

Fusion gets better with more independent engines, and **needs at least three** to have majorities (see [Fusing transcripts](fusion.md#limits)). To trade completeness for speed:

```bash
uv run translate DIR --engines qwen,granite41,parakeet,kyutai
uv run translate DIR --skip-engines whispercpp,whisper
```

Engines already finished are skipped, so you can start with a few and add more later; the next fusion run picks up everything present.

## Considered and left out

These models are strong but need a newer software stack than this project pins. Running them would break the other engines or replace the ROCm PyTorch.

| Model | Why it is not included |
|---|---|
| Cohere Transcribe (03-2026) | Its native Transformers class requires `transformers>=5.4.0` |
| NVIDIA Nemotron 3.5 ASR | Requires a much newer `transformers` than the pin (this was the first engine removed) |
| NVIDIA Canary-Qwen 2.5B | Requires the NeMo toolkit |
| Parakeet through PyTorch | Needs NeMo or Transformers 5.x; the ONNX route is used instead |

Adding an engine from a *separate* environment is possible: see [Adding an engine](../development/adding-an-engine.md).

## Licences

Check each model's own page before redistributing anything made with it. As this was written: Granite Speech is Apache 2.0, Kyutai STT weights are CC-BY 4.0, Parakeet is CC-BY 4.0, and Qwen3-ASR is Apache 2.0.
