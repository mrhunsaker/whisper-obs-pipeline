# Third-party component licenses

**Audit date:** 2026-12-01  
**Repository revision reviewed:** `main` at the time this page was added  
**Purpose:** a practical inventory of the principal software, model checkpoints, and external tools used by this pipeline. It is intended to help identify third-party terms before changing the license of project-authored code or redistributing a build.

!!! warning "Not legal advice; not a complete software bill of materials"
    This is a source-based inventory of the declared direct dependencies, registered model IDs, documented external tools, and documentation build stack. The committed `uv.lock` has not yet been regenerated for the newly added sherpa-onnx dependency; run `uv lock` before relying on a locked environment. The lockfile also contains transitive packages and platform-specific variants. It does not contain a complete SPDX license expression for every resolved artifact. Those transitive packages, native libraries, wheel contents, and the exact FFmpeg/GPU binaries have not all been individually audited here. Do not treat this page as a legal clearance or a substitute for a generated SBOM and review of the exact artifacts you distribute.

## 1. Important distinction: the project license does not relicense dependencies

The repository's own `LICENSE` file currently says MIT License and still contains a placeholder copyright holder. The project's `pyproject.toml` does not currently declare a PEP 621 `license` field. This inventory does not change either file or decide what license should apply to project-authored material.

Third-party components keep their own licenses. Changing the license on this repository cannot change the license on upstream packages, model weights, FFmpeg, OBS Studio, NVDA, or whisper.cpp. A release that bundles or redistributes those components may need to carry their notices and comply with their separate terms.

## 2. Model checkpoints used by the Python pipeline

The model identifiers below are taken from `scripts/engines.py`, `scripts/download_models.py`, and `scripts/fuse_transcripts.py`. Seven ASR engines are enabled by default; Distil-Whisper, Qwen3-ASR 0.6B, Moonshine and SenseVoice are registered but optional. The fusion judge is a separate model from the ASR engines.

| Component / model ID | Pipeline role | Published license | Notes |
|---|---|---|---|
| [OpenAI Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) | Default ASR engine | Apache License 2.0 (model repository metadata) | The original [Whisper source repository](https://github.com/openai/whisper) has its own MIT license. Keep the distinction between source code and the separately hosted checkpoint. |
| [IBM Granite Speech 5.0 2B](https://huggingface.co/ibm-granite/granite-speech-5.0-2b) | Default ASR engine | Apache License 2.0 | IBM's Granite documentation describes the Granite Speech family as Apache 2.0. |
| [IBM Granite Speech 4.1 2B](https://huggingface.co/ibm-granite/granite-speech-4.1-2b) | Default ASR engine | Apache License 2.0 | Separate checkpoint from Granite Speech 5.0. |
| [NVIDIA Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | Default ASR engine; loaded via `onnx-asr` | Creative Commons Attribution 4.0 International (CC BY 4.0) | Attribution is required when exercising rights under this license. The model is downloaded/loaded separately from the Python package license. |
| [Kyutai STT 2.6B Transformers checkpoint](https://huggingface.co/kyutai/stt-2.6b-en-trfs) | Default ASR engine | CC BY 4.0 | The model card states the model weights are CC BY 4.0. |
| [NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | Default ASR engine | Open Model, Data & Weights License Agreement v1.1 (OpenMDW-1.1) | This is a custom model license, not Apache/MIT. Review the full agreement. If distributing model materials, it requires retaining a copy of the agreement and applicable origin/copyright notices. The agreement also contains a patent/copyright litigation termination clause. |
| [Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) | Default ASR engine | Apache License 2.0 | Native Transformers checkpoint; model repository metadata identifies Apache-2.0. |
| [Qwen3-ASR-0.6B-hf](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf) | Optional ASR engine (`--engines qwen06` or `all`) | Apache License 2.0 | Native Transformers checkpoint; model repository metadata identifies Apache-2.0. |
| [Distil-Whisper large-v3](https://huggingface.co/distil-whisper/distil-large-v3) | Optional ASR engine (`--engines all`) | MIT | The model card says Distil-Whisper inherits the MIT license from OpenAI Whisper. Its model card also identifies training datasets with separate terms; those dataset licenses do not become a general license to redistribute the datasets themselves. |
| [Moonshine Base English int8 ONNX](https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8) | Optional CPU-only ASR engine (`--engines moonshine`) | MIT (Moonshine model license) | Quantized ONNX export; sherpa-onnx is a separate Apache-2.0 runtime dependency. |
| [SenseVoice Small int8 ONNX](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17) | Optional CPU-only ASR engine (`--engines sensevoice`) | FunASR Model Open Source License Agreement | Quantized ONNX export of SenseVoice Small. Review the model license separately from the sherpa-onnx runtime's Apache-2.0 license. |
| [IBM Granite 4.0 micro](https://huggingface.co/ibm-granite/granite-4.0-micro) | Default LLM fusion judge | Apache License 2.0 | This is the default judge, not the Granite Speech ASR checkpoint. |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | Optional LLM fusion judge (`--judge qwen`) | Apache License 2.0 | Separate from the ASR engine registry. |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | Optional LLM fusion judge (`--judge qwen-4b`) | Apache License 2.0 | Larger optional judge. |
| User-supplied Hugging Face causal-LM ID | Optional fusion judge | Varies by selected model | The CLI accepts a custom Hugging Face model ID. Its license cannot be determined in advance; inspect that exact model card and repository files before use or redistribution. |

**Model-license sources:** the [Whisper model card](https://huggingface.co/openai/whisper-large-v3), [Granite Speech documentation](https://www.ibm.com/granite/docs/models/speech), [Granite 4.0 micro model card](https://huggingface.co/ibm-granite/granite-4.0-micro), [Parakeet model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), [Kyutai model card](https://huggingface.co/kyutai/stt-2.6b-en-trfs), [Moonshine Base ONNX repository](https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-base-en-int8), [SenseVoice Small ONNX repository and its linked FunASR license](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17), [Nemotron model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b), [Qwen3-ASR model card](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf), [Distil-Whisper model card](https://huggingface.co/distil-whisper/distil-large-v3), and the [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-1.7B).

### Model-specific cautions

- **Nemotron / OpenMDW-1.1:** do not summarize this as “Apache-like” or replace it with the project's license. Read the [model card and license information](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) and preserve the agreement and notices if redistributing model materials.
- **CC BY 4.0 models:** Parakeet and Kyutai carry attribution obligations. Record the model name, author/publisher, source URL, license, and any required change statement when distributing the weights or adapted model materials.
- **Distil-Whisper training data:** the model card lists several datasets and their own licenses, including CC BY-SA, CC BY-NC-ND, CC0, Apache-2.0, and LDC-licensed material. Those are dataset-level facts; the published checkpoint license is identified separately as MIT. Do not redistribute the source datasets based solely on the checkpoint's license.
- **SenseVoice model license:** the ONNX repository's 71-byte `LICENSE` file links to the FunASR project license; review the upstream [FunASR license terms](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE) rather than treating the model as Apache/MIT.
- **Model outputs:** do not assume every model's terms say the same thing about outputs. The Nemotron agreement explicitly addresses outputs; for other models, check the exact model license and any linked terms. Recording ownership, speaker consent, privacy, and other rights are separate questions.

## 3. Direct Python runtime dependencies

These packages are declared directly in `pyproject.toml`. The license column reflects the upstream project's published license; verify the exact installed wheel and its bundled notices before redistributing binaries.

| Package | Pipeline use | Published license | Source / notes |
|---|---|---|---|
| [Accelerate](https://github.com/huggingface/accelerate) | Model placement and inference support | Apache-2.0 | [Upstream license](https://github.com/huggingface/accelerate/blob/main/LICENSE) |
| [gs 1.1.1](https://pypi.org/project/gs/1.1.1/) | Declared dependency | MIT | No direct import/use was identified in the inspected pipeline scripts; confirm it is required or remove it in a separate dependency cleanup. |
| [huggingface-hub](https://github.com/huggingface/huggingface_hub) | Downloading and caching model repositories | Apache-2.0 | [PyPI metadata](https://pypi.org/project/huggingface-hub/) |
| [NumPy](https://github.com/numpy/numpy) | Audio arrays and numerical operations | BSD-3-Clause for the core project | Wheels may bundle additional native libraries with their own licenses; NumPy documents those in its [license notes](https://numpy.org/doc/stable/license.html). |
| [onnx-asr](https://github.com/istupakov/onnx-asr) | Parakeet ONNX inference and model loading | MIT | [PyPI license record](https://pypi.org/project/onnx-asr/) |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Moonshine and SenseVoice CPU ONNX inference | Apache-2.0 | Model weights retain their separate upstream licenses. |
| [librosa](https://github.com/librosa/librosa) | Audio processing | ISC | [Upstream license](https://github.com/librosa/librosa/blob/main/LICENSE.md) |
| [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz) | Transcript comparison and matching | MIT | [Upstream license](https://github.com/rapidfuzz/RapidFuzz/blob/main/LICENSE) |
| [SoundFile](https://github.com/bastibe/python-soundfile) | WAV/audio file I/O | BSD-3-Clause | The native [libsndfile](https://github.com/libsndfile/libsndfile) library used underneath is LGPL-2.1-or-later; account for it when redistributing a bundled native binary. |
| [PyTorch](https://github.com/pytorch/pytorch) | Model inference and tensor operations | BSD-3-Clause for the core project, with additional third-party licenses in the distribution | The upstream package declares a composite license expression covering Apache-2.0, Apache-2.0 WITH LLVM-exception, BSD-2-Clause, BSD-3-Clause, BSL-1.0, ISC, MIT, and Zlib components. Retain and review the license files included in the exact wheel; see the [upstream license metadata](https://github.com/pytorch/pytorch/blob/main/pyproject.toml) and [main license](https://github.com/pytorch/pytorch/blob/main/LICENSE). |
| [torchaudio](https://github.com/pytorch/audio) | Audio feature extraction used by model adapters | BSD-2-Clause | Check the license files in the selected platform wheel. |
| [Transformers](https://github.com/huggingface/transformers) | Loading ASR and fusion models | Apache-2.0 | [Upstream license](https://github.com/huggingface/transformers/blob/main/LICENSE) |

### Optional accelerator dependency

| Package | When installed | Published license | Notes |
|---|---|---|---|
| [pytorch-triton-rocm](https://pypi.org/project/pytorch-triton-rocm/) | Linux AMD ROCm extra | MIT (PyPI package metadata) | Confirm the exact ROCm wheel and its bundled notices. ROCm runtime libraries and GPU driver components are separate artifacts. |

### Important transitive/native dependencies

The direct packages pull in additional packages and native libraries. Examples in the current lock include ONNX Runtime, SciPy, scikit-learn, Numba/llvmlite, tokenizers, safetensors, CUDA runtime libraries, and platform-specific PyTorch builds. This list is illustrative, not exhaustive.

- [ONNX Runtime](https://github.com/microsoft/onnxruntime) publishes under MIT; inspect its wheel and any included execution-provider libraries.
- [libsndfile](https://github.com/libsndfile/libsndfile) is LGPL-2.1-or-later; SoundFile is its Python wrapper, not a replacement for the native library's terms.
- NumPy, PyTorch, CUDA, ROCm, and ONNX Runtime wheels may include or depend on separately licensed native code. The exact wheel, platform, and accelerator selection matter.
- The lockfile package count changes when the new sherpa-onnx dependency is resolved; regenerate the SBOM against the updated lockfile, including alternate CPU/ROCm/CUDA variants and transitive dependencies. It is not a license report. Generate a package-level SBOM/license report from the actual target environment for a release.

## 4. External programs and optional workflows

These are not Python dependencies and are not all distributed by this repository.

| Component | Role | Published license / terms | Distribution note |
|---|---|---|---|
| [FFmpeg](https://ffmpeg.org/legal.html) | Required external executable for audio extraction and remuxing | LGPL-2.1-or-later by default; optional GPL components can make a build GPL-2.0-or-later | The license depends on how the specific FFmpeg binary was configured and which external libraries it includes. The project invokes FFmpeg as a separate process. If you bundle or redistribute an FFmpeg build, identify that exact build and include the applicable license/source notices. |
| [OBS Studio](https://github.com/obsproject/obs-studio) | External recording application that creates the multitrack input files | GPL-2.0-or-later | OBS is not linked into or bundled with this pipeline. Its license does not automatically apply to the recordings or to this repository. |
| [NVDA](https://github.com/nvaccess/nvda) | External screen reader whose speech may be captured on an OBS track | GPL-2.0-or-later with special exceptions and additional third-party components | NVDA is not bundled or linked. Its distribution contains other separately licensed components; see its [license file](https://github.com/nvaccess/nvda/blob/master/copying.txt). |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) | Optional, separate Bash workflow | MIT | The repository's shell workflow invokes an external whisper.cpp checkout/binary. The whisper.cpp source license does not automatically establish the license of every downloaded/converted model file. |
| [Python](https://docs.python.org/3/license.html) | Runtime | PSF License (Python Software Foundation License) | Python itself is installed separately and is not bundled by this repository. |
| [uv](https://github.com/astral-sh/uv) | Environment and package manager used in setup instructions | MIT / Apache-2.0 dual license | External developer tooling; not imported by the runtime pipeline. |
| NVIDIA CUDA / AMD ROCm | GPU driver and acceleration stack | Vendor/component-specific | These stacks contain multiple redistributable and non-redistributable components. Review the vendor terms and exact installed artifacts rather than assigning one blanket license to the entire stack. |

## 5. Documentation and build tooling

| Component | Role | Published license |
|---|---|---|
| [Zensical](https://github.com/zensical/zensical) | Documentation site generator | MIT |
| [catppuccin-zensical](https://pypi.org/project/catppuccin-zensical/) | Documentation theme extension | MIT (PyPI package metadata) |
| [Catppuccin palette](https://github.com/catppuccin/catppuccin) | Theme colors | MIT |
| [Hatchling](https://github.com/pypa/hatch) | Python package build backend | MIT |

Documentation build dependencies are declared separately in `docs/requirements.txt`; they are not required for transcription inference. Their own transitive dependencies also need to be included in an SBOM if the documentation build environment is redistributed.

## 6. Inactive, legacy, and research-only code

- `docs/guide/future-engines.md` describes candidate models for future evaluation. A candidate's license is not a license for the active pipeline; review the exact model repository before adding it.
- The original whisper.cpp script is an optional independent workflow and is not covered by the Python `translate --download-models` command.

## 7. Practical checklist before choosing a project license

1. **Separate original work from third-party work.** Identify which Python files, scripts, documentation, examples, and assets were authored for this repository and which were copied, adapted, or generated from elsewhere.
2. **Check contributor rights.** A project owner cannot automatically relicense contributions made by other copyright holders. Confirm the relevant grants or obtain permission.
3. **Do not relicense model weights.** Keep the upstream license for each checkpoint. Do not copy model files into the repository under the project's code license.
4. **Preserve notices.** Apache-2.0, MIT, BSD, ISC, CC BY, and OpenMDW have different notice/attribution requirements. Preserve upstream copyright and license notices when redistributing applicable material.
5. **Treat custom model licenses separately.** In particular, review NVIDIA OpenMDW-1.1 rather than assuming it is interchangeable with an OSI-approved software license.
6. **Audit the actual release artifacts.** Identify the exact Python lock resolution, platform wheels, FFmpeg build, CUDA/ROCm components, and any bundled model snapshots.
7. **Generate an SBOM.** Produce a machine-readable CycloneDX or SPDX inventory for each release target and review its license findings. A source-tree dependency list alone will miss wheel contents and native libraries.
8. **Document the model selection.** If users can choose arbitrary Hugging Face IDs, explain that each user-selected model has separate terms and must be checked independently.
9. **Keep output rights distinct.** The license on this codebase does not determine rights in user recordings, third-party voices, source media, transcripts, or other generated files.

## 8. Sources and maintenance

The source links in the tables point to upstream project license files, package metadata, or model cards. Model repository metadata and licenses can change; check the exact revision downloaded by the application, not only the repository's current default branch.

When updating this page:

- Re-read `pyproject.toml`, `uv.lock`, `docs/requirements.txt`, `scripts/engines.py`, and `scripts/download_models.py`.
- Record model IDs and pinned revisions from the code.
- Verify the license file or model-card metadata at each model revision.
- Re-run the SBOM/license scan for Linux CPU, Linux ROCm, and Windows/NVIDIA or CPU environments as applicable.
- Record the audit date and any unresolved or custom terms.


## License review workflow and release gates

The inventory above is a source-based guide, not a substitute for checking the exact model revision, package artifact and native binary included in a release. Use this workflow whenever an engine, checkpoint, dependency, accelerator stack or distribution method changes.

```mermaid
flowchart TD
  A[Change model, dependency or bundled tool] --> B[Identify exact package and model IDs]
  B --> C[Resolve pinned versions and model revisions]
  C --> D[Inspect upstream LICENSE, model card and terms]
  D --> E{License and obligations clear?}
  E -->|No| F[Flag unresolved terms; do not claim clearance]
  E -->|Yes| G[Record license, attribution and notice obligations]
  G --> H[Resolve lockfile for target environments]
  H --> I[Generate SPDX or CycloneDX SBOM per platform]
  I --> J[Inspect transitive packages and native libraries]
  J --> K[Audit FFmpeg, CUDA/ROCm and other external binaries]
  K --> L[Prepare notices and source offers where required]
  L --> M[Release review and archive evidence]
  F --> N[Escalate for legal review or replace component]
  N --> M
```

### Release audit status and required evidence

| Audit item | Current status in this repository | Required before redistribution |
|---|---|---|
| Active ASR checkpoints and fusion judges | Model IDs and published license descriptions inventoried above | Verify exact downloaded revisions and retain each upstream license/notice |
| Model-specific custom terms | Nemotron OpenMDW-1.1 and SenseVoice FunASR terms called out | Review full terms; preserve applicable agreement, notices and attribution |
| Direct Python dependencies | Direct dependency list inventoried | Confirm actual resolved versions and wheel license metadata |
| Transitive/native dependencies | Not exhaustively audited | Generate SBOM from each actual target environment and inspect bundled libraries |
| sherpa-onnx lock resolution | The committed lockfile must be checked against the current `pyproject.toml` before release | Run `uv lock` with the supported uv version; review lock diff and test install |
| FFmpeg / GPU stack | External, build- and platform-dependent | Identify exact binaries, build flags, bundled codecs and vendor terms |
| Project copyright notice | `LICENSE` contains a placeholder copyright holder | Replace only with the correct legal copyright holder after confirming ownership/contributor rights |

### Reproducible audit sequence

Run these commands in a clean checkout after installing the project's supported uv version:

```bash
uv lock
uv sync
# Repeat sync/audit for each supported target extra and platform.
# Generate an SPDX or CycloneDX SBOM from the resolved environment.
```

Do not mark the lockfile or SBOM audit complete merely because `uv lock` succeeds. Review the dependency resolution, inspect platform-specific wheel contents, and retain the generated report with the release evidence. The project license cannot relicense model checkpoints or dependencies.
