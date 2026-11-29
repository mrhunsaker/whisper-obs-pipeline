# Frequently asked questions

## General

**Why seven engines for one transcript?**
Different models make different mistakes. When several independent ones agree on a word, it is very likely right; where they differ, the pattern of disagreement shows exactly which words deserve attention. The fusion step uses that, and the comparison step lets you measure which engine is best on your own audio.

**Do I have to run all of them?**
No. `--engines` picks a subset and `--skip-engines` leaves some out. Three independent engines is the practical minimum for majority votes. Anything finished is skipped on re-runs, so you can add engines later and re-fuse.

**Does anything leave my computer?**
No audio or transcripts leave your machine. The only network traffic is downloading models from Hugging Face the first time each is used. Set `HF_HUB_OFFLINE=1` once models are cached to prevent even that.

**Why English only?**
Every recording this project was built for is English, so the engines are configured for English, including English-only variants such as Parakeet v2. The Whisper, Qwen3 and Granite models are multilingual underneath; changing the language settings in `scripts/engines.py` is the starting point if you need others.

**Can I use files that are not OBS multitrack recordings?**
Yes, if the sources are on separate streams or channels. A file with a single stereo stream is split by channel (left = first source, right = second). A mono file, or a file where everything is mixed into one track, cannot be separated afterwards.

## Results

**Why does the final transcript sometimes differ from my favourite engine?**
Because on those words the other engines outvoted it, or the language model preferred another reading. Look the word up in `<name>/final/decisions.json` to see who voted for what.

**Is the language model rewriting my transcript?**
No. It is only asked to choose among readings that engines actually produced, in places where there is no majority. It never generates text. See [Fusing transcripts](../guide/fusion.md#the-language-model-as-decision-maker).

**Can I get a transcript without any LLM?**
Yes: `--no-llm` uses majority, then plurality, then the accuracy prior.

**Which engine is the most accurate?**
It depends on your audio, which is why the project includes [a comparison tool](../guide/comparing.md). With a reference transcript for a few minutes of a recording you will know within a minute.

**Why are some lines in `final.txt` coarser in time than others?**
The final transcript uses the segment timing of the engine with the finest segments. If that is a chunk-level engine, a line covers a whole chunk. Lower `--target-s` for finer chunks.

## Hardware and speed

**Do I need a GPU?**
No, but PyTorch engines on a CPU are slow. Parakeet is designed for the CPU and is fast there.

**Why is Parakeet on the CPU?**
Running it with PyTorch needs NeMo or a much newer Transformers release than this project's pin, which would also try to replace the ROCm PyTorch. The ONNX route has no such conflict. ONNX Runtime's ROCm provider is not installed.

**Why are the engines run one after another and not in parallel?**
So each model has the whole GPU, and so one engine's crash or memory use cannot affect another. The result is slower than parallel runs would be on a large GPU, and safer on a laptop.

**Can I run it on NVIDIA?**
The pinned dependencies target AMD ROCm on Linux. The code itself is device-agnostic (it uses PyTorch's `cuda` API), so replacing the ROCm index in `pyproject.toml` with a CUDA one and removing the ROCm pins should work, but it is untested.

## Changing things

**How do I add another engine?**
See [Adding an engine](../development/adding-an-engine.md).

**Why are some newer models missing?**
They need a newer `transformers` or NeMo than the pinned stack. See [Considered and left out](../guide/engines.md#considered-and-left-out).

**Can I change the speaker labels?**
Yes: `--mic-label` and `--nvda-label` on `translate` and every script.

**What if I record three or more speakers?**
The pipeline is built around exactly two sources, the microphone and one other track. Supporting more would need changes to `layout.py`, `preprocess.py`, `common.py` and the fusion step.
