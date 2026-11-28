# The full pipeline: preprocess, seven engines, compare, fuse

`run_all.py` (repo root) runs everything for a folder of recordings:

```bash
uv sync
uv run scripts/check_rocm.py                      # must end with "OK: ROCm torch + torchaudio, no CUDA packages."
uv run run_all.py ~/Videos/recordings --whisper-home ~/whisper.cpp
```

| Step | What it does |
|---|---|
| 1 preprocess | splits the audio tracks into `<name>/audio/mic.wav` + `nvda.wav` (16 kHz mono) and remuxes `.mkv` to `.mp4`: the same steps as `whisperCPPPipeline.sh`. All of mkv mp4 mov webm m4a mp3 aac flac ogg opus are handled |
| 2 transcribe | each engine in its own process (frees GPU memory between models), results in `<name>/<engine>/` |
| 3 compare | `<name>/compare.md`: WER if you supply a reference, otherwise agreement between engines |
| 4 fuse | agreement vote plus a small Qwen/Granite model for contested spots, giving `<name>.final.txt` / `.final.srt` beside the recording |

Everything finished is skipped on re-runs; `--force` redoes it. One engine failing does not stop the others.

```bash
uv run run_all.py DIR --engines qwen,granite41,parakeet      # subset of engines
uv run run_all.py DIR --steps preprocess                     # only split the audio
uv run run_all.py DIR --steps fuse --judge granite           # re-fuse with Granite as decision maker
uv run run_all.py DIR --dry-run                              # print the plan
```

## Recording layout (never changes)

| Audio stream | Content | Used? |
|---|---|---|
| 0 | playback mix | **never decoded** |
| 1 | microphone (`[MRH]`) | yes |
| 2 | screen reader (`[NVDA]`) | yes |

Defaults are `--mic-track 1 --nvda-track 2`, numbered like the shell script's flags.

## Where things go

```
2026-10-24 12-25-06.mkv
2026-10-24 12-25-06.mp4              playback remux
2026-10-24 12-25-06.final.txt        <- fused final transcript
2026-10-24 12-25-06.final.srt
2026-10-24 12-25-06/
    audio/        mic.wav  nvda.wav  split-tracks
    whispercpp/   <name>.mic.json  <name>.nvda.json  <name>.merged.srt  <name>.merged.txt
    whisper/ qwen/ granite/ granite41/ parakeet/ kyutai/      (same four files each)
    final/        <name>.mic.json ...  decisions.json         (audit trail of every disagreement)
    compare.md  compare.json
```

Every engine writes whisper.cpp's split-mode shapes: JSON with `transcription[].offsets/timestamps/text`
(plus an extra `pipeline` block with device and speed), and merged `[LABEL] text` files. The merge is
byte-identical to the shell script's (checked by `tests/smoke-test-python.py`).

## Engines (all English)

| Tag | Model | Runs on | Open ASR English avg WER* |
|---|---|---|---|
| `whispercpp` | Whisper large-v3 (ggml) via whisper.cpp | whisper.cpp | ~7.4 |
| `whisper` | OpenAI Whisper large-v3 | PyTorch, ROCm GPU, CPU fallback | 7.44 |
| `qwen` | Qwen3-ASR 1.7B | PyTorch, ROCm GPU, CPU fallback | 5.76 |
| `granite` | IBM Granite Speech 5.0 2B (Oct 2026) | PyTorch, ROCm GPU, CPU fallback | n/a |
| `granite41` | IBM Granite Speech 4.1 2B | PyTorch, ROCm GPU, CPU fallback | ~5.3 |
| `parakeet` | NVIDIA Parakeet TDT 0.6B v2 (English) | ONNX Runtime, CPU only | ~6.05 |
| `kyutai` | Kyutai STT 2.6B English | PyTorch, ROCm GPU, CPU fallback | 6.40 |

\*As reported on the model cards / leaderboard pages at the time of writing; not measured on your audio.
Use `compare_models.py` with a reference to measure on your own recordings.

Considered and left out because they need a newer stack than the pinned `transformers==4.57.6`
(or NeMo, which would replace the ROCm torch): Cohere Transcribe (`transformers>=5.4`), NVIDIA Nemotron
3.5 Transcribe, NVIDIA Canary-Qwen 2.5B. Parakeet runs through `onnx-asr` for the same reason.

## How the final transcript is decided

`scripts/fuse_transcripts.py`, per track (mic and screen reader are fused separately, then re-merged by time):

1. Words are normalised (case, punctuation and hyphens ignored; `1` equals `one`) and every engine is aligned,
   word by word, to a pivot: the engine closest to all the others.
2. Where all engines agree the text is accepted as is. Each stretch where any engine differs is a *region*.
3. In each region every engine casts one vote for its reading. **A reading with a strict majority wins; no LLM
   is involved.**
4. Only contested regions (no majority) go to the decision-making LLM. It sees the agreed text before and after,
   the competing readings and their vote counts, and **can only choose one of them**: the choice is read from its
   next-token probabilities over the option letters, averaged over two option orders to cancel position bias.
   If its confidence is below `--min-conf` (0.5) the plurality reading wins, ties broken by an accuracy prior.
5. Punctuation/capitalisation come from the best-formatted engine, timing from the engine with finest segments.

Decision makers: `--judge qwen` (Qwen3-1.7B, default), `qwen-4b`, `granite` (Granite 4.0 micro), or any Hugging Face
causal-LM id. `--no-llm` fuses by majority/priority only; `--judge-all` lets the LLM review every disagreement.
`<name>/final/decisions.json` lists each disagreement, the votes, who decided and the LLM probabilities.

Limits: if all engines make the same mistake, fusion cannot see it. With only two engines, every disagreement is
a tie, so the LLM (or the prior) decides all of them: three or more engines work much better.

## ROCm / Framework Laptop notes

- `check_rocm.py` fails if `torch`/`torchaudio` came from PyPI or any `nvidia-*` package is installed. All torch
  family packages are pinned to the `pytorch-rocm` index in `pyproject.toml`.
- Pick the discrete GPU with `--gpu-index`; if ROCm sees no GPU or reports "invalid device function", add
  `--hsa-override 11.0.0`. Also check you are in the `render` and `video` groups.
- With 8 GB of VRAM the larger models may be tight. A model that runs out of memory drops to CPU by itself;
  `--model-id` can pick a smaller one (`Qwen/Qwen3-ASR-0.6B`, `openai/whisper-large-v3-turbo`).
- Parakeet always runs on CPU (ONNX Runtime has no ROCm provider installed).

## Running one engine alone

```bash
uv run scripts/qwen_pipeline.py DIR --tag qwen --language English
uv run scripts/granite_pipeline.py DIR --tag granite41 --model-id ibm-granite/granite-speech-4.1-2b
```
Each script preprocesses what it needs, writes to `<name>/<tag>/`, and accepts `--force`, `--target-s`,
`--device`, `--gpu-index`, `--hsa-override`, `--no-cpu-fallback`.

## Compare

```bash
uv run scripts/compare_models.py DIR --engines qwen,granite41,parakeet,final
```
Put the correct text in `<name>/ref.mic.txt` / `ref.nvda.txt` for WER/CER with substitution/deletion/insertion
counts. Without one you get each engine's disagreement with the others.

## Tests

```bash
uv run python tests/smoke-test-python.py     # stub engines, synthetic mkv, no GPU or downloads
```
