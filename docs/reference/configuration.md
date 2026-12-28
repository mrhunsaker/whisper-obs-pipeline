# Configuration and environment

The main entry point is `run_all.py` (the `translate` command). Its command-line options are the primary interface. Every `translate` parser option can also be given a default through the repository-root `.env` file using a `WOP_` prefix. Explicit command-line arguments take precedence over environment defaults. The complete, commented inventory is maintained in [`.env.template`](../../.env.template).

## .env defaults

Copy [`.env.template`](../../.env.template) to `.env` in the repository root, then uncomment and edit the settings you need:

```bash
cp .env.template .env
```

The template lists every `WOP_*` option supported by `translate`, including input folder, pipeline stages, engine selection, recording layout, preprocessing, GPU selection, decoding, and fusion. It also lists the documented library/runtime environment overrides. The file uses simple `KEY=VALUE` lines; blank lines and lines beginning with `#` are ignored. Existing process environment variables win over values in `.env`. The repository ignores `.env` and other local `.env.*` files, while explicitly allowing `.env.template` to be committed.

Examples:

```dotenv
WOP_DEVICE=auto
WOP_LANGUAGE=en
WOP_ENGINES=sensevoice,granite41,parakeet,kyutai
WOP_TARGET_S=15
WOP_JOBS=4
WOP_JUDGE=granite
WOP_MIN_CONF=0.5
WOP_MIN_BATTERY=30
WOP_NO_MP4=1
```

The orchestrator derives environment names from every argparse destination: uppercase the option destination and prepend `WOP_`. For example, `--skip-engines` maps to `WOP_SKIP_ENGINES`, `--mic-track` maps to `WOP_MIC_TRACK`, and `--no-cpu-fallback` maps to `WOP_NO_CPU_FALLBACK`. Boolean store flags accept `1`, `true`, `yes` or `on`. Values are converted using the option's declared type when one exists. Invalid typed values are ignored with a warning.

Do not commit private paths or credentials in `.env`. This project does not require model-service credentials for its default checkpoints.

## Vocabulary dictionary

The repository-root `.dictionary` file is a plain UTF-8 vocabulary list:

```text
# Product names and specialist terms
NVDA
JAWS
ARIA
WebAIM
```

Blank lines and lines whose first non-space character is `#` are ignored. Remaining terms are joined into a comma-separated prompt. The dictionary supplies spelling/context hints; it is not a command or instruction to the model. The fusion stage also reads the repository-root `.dictionary` for its independent deterministic hallucination filter. A dense list-like segment containing at least 8 distinct dictionary terms, at least 65% dictionary-token coverage, and either at least 18 tokens or at least 3 commas/semicolons is classified as a `dictionary_echo` and excluded. A single dictionary word in ordinary speech does not trigger this rule. The filter currently reads the repository-root `.dictionary`; `--prompt` and `--dictionary PATH` prompt overrides do not change the detector's dictionary source.

- `--prompt "term one, term two"` overrides the dictionary for that invocation.
- `--dictionary PATH` selects another dictionary file.
- Engines without a prompt/context input (Parakeet, Kyutai, Nemotron, Moonshine and SenseVoice in this implementation) skip it. Qwen receives the dictionary as free-form context. Distil-Whisper uses Whisper's initial-prompt token IDs, with the same 224-token cap.
- The orchestrator forwards prompts only to engines registered as prompt-capable.

## Environment variables used by libraries and devices

| Variable | Consumer | Effect |
|---|---|---|
| `HF_HOME` | Hugging Face Hub / Transformers | Cache root for downloaded model files. Default is typically `~/.cache/huggingface`; `--model-cache` sets this. |
| `HF_HUB_CACHE` | Hugging Face Hub | Direct model repository cache path; `--model-cache PATH` sets it to `PATH/hub` so an existing environment override cannot redirect the selected cache. |
| `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1` | Hugging Face Hub / Transformers / Datasets | Prevent network access; all required files must already be cached. The CLI sets these in `--offline` mode. |
| `HIP_VISIBLE_DEVICES` | ROCm / PyTorch | Selects which AMD GPU is visible. `--gpu-index` sets this before PyTorch is imported. |
| `HSA_OVERRIDE_GFX_VERSION` | ROCm | Overrides the reported GPU architecture. `--hsa-override` sets it; use only when you understand the compatibility implications. |
| `TOKENIZERS_PARALLELISM` | Hugging Face tokenizers | Defaults to `false` in the shared runtime to avoid tokenizer worker contention. |
| `WHISPER_HOME` | whisper.cpp integration | Default whisper.cpp installation directory where that integration is used. The standalone Bash workflow has its own configuration. |

The `translate` application sets GPU-related variables before model imports. Setting them after PyTorch has initialized may have no effect.

## Application defaults

| Setting | Default | Notes |
|---|---|---|
| Input folder | Current directory | Non-recursive scan |
| Stages | preprocess, transcribe, compare, fuse | Select with `--steps` |
| ASR engines | Seven default engines | `--engines all` includes optional Distil-Whisper, Qwen3-ASR 0.6B, Moonshine and SenseVoice; select any with its engine tag |
| Microphone stream | 1 | Zero-based audio-stream index |
| Screen-reader stream | 2 | Zero-based audio-stream index |
| Labels | `MRH`, `NVDA` | Change with `--mic-label` and `--nvda-label` |
| Language | `en` | `auto` is meaningful for Whisper and Qwen; some configured models are English-only |
| Target speech chunk | 15 seconds | Smaller chunks provide finer interleaving and more calls |
| Silence floor | -50 dBFS | Energy detector threshold floor |
| Minimum gap | 0.5 seconds | Shorter pauses are merged into one speech region |
| Preprocess parallel jobs | Up to 4 | Set with `--jobs` |
| Device | auto | PyTorch GPU where available, otherwise CPU; recognized GPU failures can trigger fallback |
| Fusion judge | Granite 4.0 micro | Alias `granite`; see [fusion](../guide/fusion.md) |
| Judge confidence floor | 0.5 | Below this, plurality/priority wins |

Engine-specific hard chunk limits and option support are documented in [Speech engines](../guide/engines.md).

## Model cache and offline operation

The Hugging Face cache is shared by Transformers, tokenizers, ONNX-ASR and the sherpa-onnx model snapshots. The first model load normally populates it automatically. For a deliberate online preparation step, use:

```bash
uv run translate --download-models
uv run translate --download-models --engines all --judge qwen
```

The first command downloads all seven default ASR engines and the default Granite fusion judge. The second includes all four optional engines and uses Qwen3-1.7B as the separate fusion judge. To prefetch only compact Qwen ASR, use `--engines qwen06 --no-judge`; to prefetch the CPU-only mobile models, use `--engines moonshine,sensevoice --no-judge`. Select a subset with `--engines whisper,granite,parakeet,qwen`; pass `--no-llm` to omit the judge. Parakeet uses its ONNX-ASR model loader. Moonshine and SenseVoice use sherpa-onnx and download only the selected int8 ONNX files and tokens through Hugging Face Hub.

Then run with strict offline enforcement:

```bash
uv run translate ~/Videos/recordings --offline
```

Use the same `--model-cache PATH` on the download and transcription commands to place all assets under a chosen `HF_HOME` directory, for example on a large secondary drive. If omitted, Hugging Face uses its normal per-user cache. On Windows, pass a Windows path. Preserve the entire cache directory when moving to another machine; do not copy only individual weight files because the cache also contains metadata and revision snapshots. A cache copied to another machine should retain its directory structure and permissions.

Offline mode sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` before model subprocesses start. The native Qwen adapters also pass `local_files_only=True` to both processor and model loading. It does not silently fall back to downloading. If any model or tokenizer file is missing, loading fails with the underlying offline-cache error. The prefetch command downloads only the models selected by `--engines` plus the selected fusion judge; ensure the inference command uses the same engine set and judge. `--no-llm` during prefetch omits the judge, so use `--no-llm` for inference too. Python packages, FFmpeg and other system dependencies must also already be installed; model prefetch does not bundle those. `uv run` may itself attempt environment synchronization if the lockfile/environment changed; for a fully network-isolated run after installation, use `uv run --no-sync translate ... --offline`.

## Reproducibility

- `--seed` sets the PyTorch random seed in wrappers that support it. It matters primarily when sampling is enabled with a positive temperature.
- `--temperature 0` requests deterministic decoding for engines that implement the option.
- `--beam-size` changes the decoding search where supported.
- Model versions, dependency versions, device, runtime and decoding options all affect results. Keep the repository lockfile and the exact model IDs if you need to reproduce a run.
- GPU kernels and runtime versions can still produce small differences; a seed is not a guarantee of bit-for-bit determinism across hardware.

## GPU selection and fallback

Use `--device cpu` to force CPU. The default `auto` mode checks whether PyTorch can see a GPU. `--gpu-index` sets `HIP_VISIBLE_DEVICES`; on hybrid laptops, check the index in the runtime environment rather than assuming it matches a desktop GPU index. `--hsa-override` sets `HSA_OVERRIDE_GFX_VERSION` for GPUs whose architecture is not recognized by the installed ROCm release.

Recognized GPU/runtime errors can trigger CPU fallback. `--no-cpu-fallback` disables that behavior and makes the failure visible. Parakeet is CPU-only regardless of this setting. See [AMD GPU and ROCm](../hardware/rocm.md).

## Battery guard

On battery-powered systems, optionally prevent the orchestrator from launching another ASR engine when the reported charge is below a threshold:

```bash
uv run translate ~/Videos/recordings --min-battery 30
```

The check runs **between engine subprocesses**. It does not interrupt an engine already running. If the charge is below the threshold (strictly less than; exactly 30% passes for a 30% threshold), or the operating system cannot provide a battery reading, the orchestrator stops before launching the next engine, skips comparison/fusion for that run, preserves completed outputs, and exits with an error status. It does not wait or automatically resume. The option is disabled unless specified. Supported battery reporting uses Linux power-supply sysfs, the Windows system power API, or macOS `pmset`. Use `--min-battery 0` to enable the check while effectively allowing any valid percentage.

The option also accepts the standard `.env` default `WOP_MIN_BATTERY=30`. Command-line arguments override the environment setting.
