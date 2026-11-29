# Troubleshooting

Find the message or symptom in the first column. Messages are quoted as the scripts print them.

## Setup and GPU

| Message or symptom | Cause and fix |
|---|---|
| `WARNING: torch X is NOT a ROCm build` | `uv` installed torch from PyPI. See [When torch comes from PyPI](../hardware/rocm.md#when-torch-comes-from-pypi) |
| `PyTorch sees no usable GPU - using CPU` | Not in the `render`/`video` groups, an unsupported GPU, or a CPU/CUDA torch. Run `uv run scripts/check_rocm.py`. For GPUs ROCm does not list, try `--hsa-override 11.0.0` |
| `GPU problem (...) -> falling back to CPU` | Expected behaviour, not a failure: the GPU load or a chunk failed (often `HIP error: invalid device function` or out of memory) and the run continues on the CPU. Fix the cause or choose a smaller model; see [AMD GPU and ROCm](../hardware/rocm.md) |
| `HIP error: invalid device function` | The installed kernels do not match your GPU architecture. Try `--hsa-override 11.0.0`, or an index matching your ROCm version |
| The log names the integrated GPU | Pick the other device with `--gpu-index` |
| Everything is slow | Check the log for `falling back to CPU` and the `device` field in the result JSON. Parakeet is CPU-only by design |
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
| Repeated "Thank you." or invented text | Silence being transcribed. The Python engines avoid this by sending only speech; for whisper.cpp add a VAD model ([Building whisper.cpp](../getting-started/whisper-cpp.md#voice-activity-detection-recommended-for-split-mode)) |

## whisper.cpp

| Message or symptom | Cause and fix |
|---|---|
| `whispercpp: skipped (give --whisper-home or set WHISPER_HOME)` | The engine is optional. Pass `--whisper-home ~/whisper.cpp` |
| `whisper-cli not found at .../build/bin/whisper-cli` | whisper.cpp is not built, or the path is wrong |
| `model not found: ...` | Download it with the command the message prints |
| `no VAD model found` | A warning: add a Silero VAD model to reduce hallucinated text |

## Transcription

| Message or symptom | Cause and fix |
|---|---|
| An engine fails but others continue | By design. The summary lists failures; re-run only that engine with `--engines NAME` |
| An engine reports an import or attribute error on first run | Most likely a mismatch with the pinned library versions. Run it alone (`uv run scripts/<engine>_pipeline.py DIR`) to see the full traceback, and open an issue with it |
| `Out of memory` and slow CPU runs | Use a smaller model (`--model-id`), or run fewer engines at once (the pipeline already runs one at a time) |
| Nothing happens on a re-run | Everything is up to date. Use `--force` |
| Interrupted run left partial files | Harmless. Files are written to `.part` first and renamed; the `merged.txt` marker is written last, so an interrupted engine is redone |
| Timestamps feel coarse | Engines other than Whisper return one timestamp per chunk. Lower `--target-s` (for example 8) |

## Fusion and comparison

| Message or symptom | Cause and fix |
|---|---|
| `no engine output found, skipping this track` | None of the selected engines produced files for that track. Check `--engines` and the engine folders |
| `only one engine had output for this track: copied unchanged` (in `decisions.json`) | Fusion needs at least two engines; three or more is much better |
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
