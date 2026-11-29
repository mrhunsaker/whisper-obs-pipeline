# Configuration and environment

## Environment variables

| Variable | Used by | Effect |
|---|---|---|
| `WHISPER_HOME` | `translate` | Default for `--whisper-home` |
| `HIP_VISIBLE_DEVICES` | PyTorch, ROCm | Set by `--gpu-index`; restricts which GPU is visible |
| `HSA_OVERRIDE_GFX_VERSION` | ROCm | Set by `--hsa-override`; presents the GPU as another architecture |
| `HF_HOME` | Hugging Face libraries | Where models are cached (default `~/.cache/huggingface`) |
| `HF_HUB_OFFLINE=1` | Hugging Face libraries | Never touch the network; use cached models only |
| `TOKENIZERS_PARALLELISM` | Hugging Face tokenizers | Set to `false` by the scripts unless you set it |

No account or access token is required for any default model.

## Defaults

| Setting | Default | Where to change it |
|---|---|---|
| Mic and screen-reader streams | `1` and `2` (0-based audio streams; stream 0 is the mix) | `--mic-track`, `--nvda-track` |
| Labels | `MRH` and `NVDA` | `--mic-label`, `--nvda-label` |
| Language | English (`en`) | `--language` (`auto` lets Whisper and Qwen detect it) |
| Chunk target length | 15 s | `--target-s` |
| Silence floor | −50 dBFS | `--silence-db` |
| Pause that splits speech | 0.5 s | `--min-gap-s` |
| Device | GPU if available, then CPU fallback | `--device`, `--no-cpu-fallback` |
| Engines | all seven | `--engines`, `--skip-engines` |
| Fusion model | `ibm-granite/granite-4.0-micro` | `--judge` |
| LLM confidence floor | 0.5 | `--min-conf` |

Segmentation constants that are not options: 30 ms analysis frames, a noise floor taken as the 10th percentile of frame energy plus 10 dB, speech runs shorter than 0.2 s discarded, 0.15 s of padding around each speech region. They live in `common.segment_speech`.

## Where behaviour is defined

| What | File |
|---|---|
| Which engines exist, their arguments and the accuracy prior | `scripts/engines.py` |
| Where files go | `scripts/layout.py` |
| Word normalisation used by compare and fuse | `scripts/textnorm.py` |
| Audio splitting and MP4 remux | `scripts/preprocess.py` |
| Chunking, device fallback, output writing (all PyTorch/ONNX engines) | `scripts/common.py` |
| The whisper.cpp stage | `scripts/whispercpp_runner.py` |

## When work is skipped

| Step | Skipped when |
|---|---|
| Split audio | both WAVs exist, are newer than the recording, and `split-tracks` matches the requested tracks |
| MP4 remux | the `.mp4` exists and is newer than the `.mkv` |
| An engine | `<name>/<engine>/<name>.merged.txt` exists, is non-empty and is newer than the recording |
| Fusion | `<name>.final.txt` exists and is newer than the recording and every engine's JSON |

`--force` overrides all of these.

## Exit status

| Program | 0 | 1 | 2 |
|---|---|---|---|
| `translate` | Everything ran | At least one step reported a problem | Usage error (unknown engine or step, bad folder, identical track numbers) |
| Engine scripts | All recordings done or skipped | At least one recording failed | |
| `fuse_transcripts.py` | Done | A recording failed | |
| `check_rocm.py` | ROCm build and no CUDA packages | A problem was found | |

## Machine-readable logs

All progress goes to standard error with a prefix (`[run_all]`, `[preprocess]`, `[pipeline]`, `[fuse]`, `[whisper.cpp]`). Standard output carries only the comparison report. To keep a log:

```bash
uv run translate DIR 2>&1 | tee run.log
```
