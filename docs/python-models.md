# Python model scripts (Qwen, Granite, Whisper, Parakeet)

Four alternatives to whisper.cpp that read the **same OBS multitrack `.mkv`** and write the
**same files**, next to the recording, so results can be compared side by side.

| Script | Model | Runs on |
|---|---|---|
| `scripts/qwen_pipeline.py` | Qwen3-ASR 1.7B | PyTorch, AMD GPU (ROCm), CPU fallback |
| `scripts/granite_pipeline.py` | IBM Granite Speech 5.0 2B (Oct 2026) | PyTorch, AMD GPU (ROCm), CPU fallback |
| `scripts/whisper_pipeline.py` | OpenAI Whisper large-v3 | PyTorch, AMD GPU (ROCm), CPU fallback |
| `scripts/parakeet_pipeline.py` | NVIDIA Parakeet TDT 0.6B v3 | ONNX Runtime, CPU only (no PyTorch) |
| `scripts/compare_models.py` | scores all of the above and whisper.cpp | CPU |

Nemotron was removed: it needs a newer `transformers` than the other models, and the project
pins `transformers==4.57.6`. Parakeet has the same problem through PyTorch (it needs NeMo or
Transformers 5.x), which is why it runs through ONNX Runtime here.

## Recording layout (never changes)

| Audio stream | Content | Used? |
|---|---|---|
| 0 | playback mix | **never decoded** |
| 1 | microphone (`[MRH]`) | yes |
| 2 | screen reader (`[NVDA]`) | yes |

These are the defaults (`--mic-track 1 --nvda-track 2`), numbered like the shell script's flags.

## Setup (uv, ROCm)

```bash
uv sync
uv run scripts/check_rocm.py      # must end with "OK: ROCm torch + torchaudio, no CUDA packages."
```

`check_rocm.py` fails loudly if `torch`/`torchaudio` came from PyPI (CUDA or CPU wheels) or if any
`nvidia-*` package got installed. All torch-family packages are pinned to the `pytorch-rocm` index in
`pyproject.toml` (`[tool.uv.sources]`).

Framework Laptop 16 notes:

- The laptop has an iGPU and the discrete Radeon. Pick the discrete one with `--gpu-index 0` (or `1`);
  the scripts print which GPU PyTorch picked.
- If ROCm sees no GPU, or kernels fail with "invalid device function", add `--hsa-override 11.0.0`
  (RDNA3 parts that ROCm does not list officially). Also check you are in the `render` and `video` groups.
- If the discrete GPU has 8 GB of VRAM (Radeon RX 7700S), the larger models may be tight. If a model runs
  out of memory the script drops to CPU by itself (slower, same output); `--model-id` can pick a smaller
  one (`Qwen/Qwen3-ASR-0.6B`, `openai/whisper-large-v3-turbo`).

## Run

```bash
# every .mkv in the folder; already-finished files are skipped, --force redoes them
uv run scripts/qwen_pipeline.py     ~/Videos/recordings --language en
uv run scripts/granite_pipeline.py  ~/Videos/recordings
uv run scripts/whisper_pipeline.py  ~/Videos/recordings --language en
uv run scripts/parakeet_pipeline.py ~/Videos/recordings
```

For `2026-10-24 12-25-06.mkv` each script writes, in the same folder:

```
2026-10-24 12-25-06.<model>.mic.json     whisper.cpp JSON layout, plus a "pipeline" block (device, speed)
2026-10-24 12-25-06.<model>.nvda.json
2026-10-24 12-25-06.<model>.merged.srt   [MRH] / [NVDA] lines ordered by time
2026-10-24 12-25-06.<model>.merged.txt
```

`<model>` is `qwen`, `granite`, `whisper` or `parakeet`, so nothing overwrites whisper.cpp's
`2026-10-24 12-25-06.mic.json` / `.merged.txt`. The merge step is the same as the shell script's
(annotation-only segments such as `[BLANK_AUDIO]` are dropped); `tests/smoke-test-python.py` checks the
output is byte-identical.

If `whisperCPPPipeline.sh --split-speakers` already made `<name>.mic.wav` / `<name>.nvda.wav` for the
same track numbers, the scripts reuse them, so every engine hears identical samples. `--no-reuse-wavs`
turns that off.

Only speech is sent to the model (a simple energy detector finds it). `--target-s` (default 15)
controls how finely the merged transcript is timed: smaller gives more precise `[MRH]`/`[NVDA]`
interleaving, larger gives the model more context per call.

## Compare

```bash
uv run scripts/compare_models.py "~/Videos/recordings/2026-10-24 12-25-06.mkv"
uv run scripts/compare_models.py ~/Videos/recordings --engines qwen,granite,whisper,parakeet,whispercpp
```

Writes `<name>.compare.md` and `.compare.json` next to the recording. With a reference
(`<name>.ref.mic.txt` and/or `<name>.ref.nvda.txt`, the correct text) you get WER/CER with
substitution/deletion/insertion counts. Without one you get each engine's disagreement with the others,
which shows who is the outlier but cannot show an error all engines share. The screen reader track is
synthetic speech, so a reference for it is easy to write from the screen reader's own output.

## Tests

```bash
uv run python tests/smoke-test-python.py     # stub model, synthetic mkv, no GPU needed
```
