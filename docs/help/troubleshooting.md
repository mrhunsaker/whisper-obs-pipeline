# Troubleshooting

Find the message or symptom in the first column. Messages are quoted as the scripts print them.

## Setup and GPU

| Message or symptom | Cause and fix |
|---|---|
| `WARNING: torch X is NOT a ROCm build` | `uv` installed torch from PyPI. See [When torch comes from PyPI](../hardware/rocm.md#rocm-wheel-source) |
| `PyTorch sees no usable GPU - using CPU` | Not in the `render`/`video` groups, an unsupported GPU, or a CPU/CUDA torch. Run `uv run scripts/check_rocm.py`. For GPUs ROCm does not list, try `--hsa-override 11.0.0` |
| `GPU problem (...) -> falling back to CPU` | Expected behaviour, not a failure: the GPU load or a chunk failed (often `HIP error: invalid device function` or out of memory) and the run continues on the CPU. Fix the cause or choose a smaller model; see [AMD GPU and ROCm](../hardware/rocm.md) |
| `HIP error: invalid device function` | The installed kernels do not match your GPU architecture. Try `--hsa-override 11.0.0`, or an index matching your ROCm version |
| The log names the integrated GPU | Pick the other device with `--gpu-index` |
| Everything is slow | Check the log for `falling back to CPU` and the `device` field in the result JSON. Parakeet, Moonshine and SenseVoice are CPU-only by design |
| `ffmpeg: command not found` | Install ffmpeg ([Installation](../getting-started/installation.md#install-ffmpeg)) |

## Recordings and tracks

| Message or symptom | Cause and fix |
|---|---|
| `has N audio streams; track index out of range` | The file has fewer streams than `--mic-track` / `--nvda-track` expects. List them with `ffmpeg -i file.mkv` |
| `has a single mono audio stream (or an invalid channel); cannot split` | OBS wrote one mixed track. Set up separate tracks: [Recording in OBS](../guide/obs-recording.md) |
| `ffmpeg found no audio stream in ...` | The file has no audio, or ffmpeg cannot read it |
| Labels are swapped | Re-run with the track numbers reversed and `--force`; the audio is re-split automatically |
| Both labels show the same text | Both sources were on the same track, or the screen reader leaks into the mic (use headphones) |
| `[MRH]` contains the screen reader's speech | You used the defaults on a file that has no mix track. With only two streams use `--mic-track 0 --nvda-track 1` |
| Repeated "Thank you." or invented text | Silence being transcribed. The Python engines avoid this by sending only speech; for whisper.cpp add a VAD model ([Building whisper.cpp](../getting-started/whisper-cpp.md)) |

## whisper.cpp

| Message or symptom | Cause and fix |
|---|---|
| `whispercpp: skipped (give --whisper-home or set WHISPER_HOME)` | The engine is optional. Pass `--whisper-home ~/whisper.cpp` |
| `whisper-cli not found at .../build/bin/whisper-cli` | whisper.cpp is not built, or the path is wrong |
| `model not found: ...` | Download it with the command the message prints |
| `no VAD model found` | A warning: add a Silero VAD model to reduce hallucinated text |

## Model cache and offline mode

| Message or symptom | Cause and fix |
|---|---|
| Offline mode reports that a model or file is not cached | Reconnect and run `uv run translate --download-models` with the same `--engines`, `--judge` and `--model-cache` values used for inference. Then retry with `--offline`. |
| One engine works online but fails offline | That engine's exact checkpoint, revision, tokenizer or processor assets were not prefetched. Include the engine in `--download-models --engines ...`; Moonshine and SenseVoice fetch only their int8 ONNX model files and token tables; include their tags in the prefetch selection. |
| Fusion fails offline although ASR engines load | The fusion judge is a separate model. Prefetch it with `--download-models --judge granite` (or `qwen`, `qwen-4b`, or its Hugging Face model ID). If you do not need LLM adjudication, use `--no-llm` for both prefetch and inference. |
| Models were downloaded to a different cache | Pass the identical `--model-cache PATH` to prefetch and inference, or set `HF_HOME` consistently. The selected cache root contains a `hub` directory. |
| `uv run` attempts network access before inference | `uv run` may synchronize the environment. Install dependencies while online, then use `uv run --no-sync translate DIR --offline` for a network-isolated execution. |
| Parakeet is missing from a Hugging Face snapshot listing | Parakeet is cached through the `onnx-asr` loader, not as a normal Hugging Face repository snapshot. Re-run the prefetch command with `parakeet` included. |
| Moonshine or SenseVoice model file is missing | Re-run `translate --download-models --engines moonshine,sensevoice --no-judge`; the downloader retrieves only their required int8 ONNX files and token tables. Confirm the inference command uses the same `--model-cache` path and `--offline` is only enabled after prefetch completes. |

## Transcription

| Message or symptom | Cause and fix |
|---|---|
| An engine fails but others continue | By design. The summary lists failures; re-run only that engine with `--engines NAME` |
| An engine reports an import or attribute error on first run | Most likely a mismatch with the pinned library versions. Run it alone (`uv run scripts/<engine>_pipeline.py DIR`) to see the full traceback, and open an issue with it |
| `Out of memory` and slow CPU runs | Use a smaller model (`--model-id`), or use optional `--engines qwen06` instead of the 1.7B Qwen checkpoint. The pipeline already loads engines sequentially. See [GPU memory planning](../hardware/rocm.md#memory). |
| Nothing happens on a re-run | Everything is up to date. Use `--force` |
| Interrupted run left partial files | Harmless. Files are written to `.part` first and renamed; the `merged.txt` marker is written last, so an interrupted engine is redone |
| Timestamps feel coarse | Engines other than Whisper return one timestamp per chunk. Lower `--target-s` (for example 8) |

## Fusion and comparison

The deterministic hallucination filter runs on all fusion executions, regardless of `--judge` selection or `--no-llm`. It is not configurable through a CLI switch. See [Fusion filtering](../guide/fusion.md#deterministic-hallucination-filter) for thresholds and warning behavior.

| Message or symptom | Cause and fix |
|---|---|
| `no engine output found, skipping this track` | None of the selected engines produced files for that track. Check `--engines` and the engine folders |
| Fusion reports a failed mic/NVDA track but still writes final TXT/SRT | This is an intentional partial result: the companion track fused successfully and was preserved. Inspect `final/decisions.json` → `track_errors`; fix the underlying engine JSON/alignment issue and rerun `--steps fuse --force`. The command returns nonzero so automation can detect the partial result. |
| `only one engine had output for this track: copied unchanged` (in `decisions.json`) | Fusion needs at least two engines; three or more is much better |
| Final TXT starts with `HALLUCINATION FILTER WARNING` | Post-fusion deterministic validation removed one or more suspicious segments. Inspect `<recording>/excluded_lines.json` entries with `stage: post_fusion`; each includes timestamps, text and reason codes. If a segment is genuine repetitive speech, manually restore it after reviewing the recording. The warning is intentional and is not inserted into the SRT. |
| A phrase is missing from the fused transcript | Check `excluded_lines.json` for a matching `pre_fusion` or `post_fusion` entry. Pre-fusion entries identify the source engine; post-fusion entries identify the fused track. The filter uses fixed patterns and can occasionally match genuine repetition. |
| `excluded_lines.json` is empty | No segment matched the current deterministic rules. This does not prove the transcript is free of hallucinations. |
| Final transcript equals one engine's text | Only one engine had output, or all agree |
| Many `llm` and `fallback-plurality` decisions | The engines disagree a lot, or there are only two or three of them. Add engines, or review those regions in `decisions.json` |
| `nothing to compare yet` | Fewer than two engines have output for the recording |
| A word is wrong in every engine | Fusion cannot see mistakes all engines share. Fix it by hand, or add a vocabulary hint (`--prompt` for Whisper, `--keywords` for Granite) |
| The fusion model is slow | It fell back to the CPU, or the model does not fit the GPU (`qwen-4b` never does on 8 GB). Try the smaller `--judge qwen`, or `--no-llm` |
| `... is ignored: this engine has no equivalent setting` | Not a problem: you set a shared option that this engine cannot apply. See [which engines apply which option](../reference/cli.md#which-engines-apply-which-shared-option) |
| `decoding options not accepted by this model` | The model rejected a `--temperature`/`--beam-size` combination, so it ran with its defaults. Output is still valid; remove the option to silence the notice |

## Documentation site

| Symptom | Fix |
|---|---|
| The docs build fails with a link warning | The build runs with `--strict`. Fix the broken link named in the message |
| The Pages workflow fails to deploy | In the repository, Settings, Pages: set the source to GitHub Actions |

## Still stuck?

Run the failing step alone with the same arguments to see the full output, then open an issue with the command, the last 30 lines of output, and the output of `uv run scripts/check_rocm.py`. See [Contributing](../development/contributing.md).
