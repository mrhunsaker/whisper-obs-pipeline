# Adding an engine

A Python engine wrapper defines how to load one checkpoint and transcribe one audio chunk. The shared runtime in `scripts/common.py` owns input handling, speech segmentation, device fallback, output serialization, skip logic and common CLI options.

## 1. Check dependency compatibility

The current environment requires Transformers >=5.17.0 and uses a ROCm-enabled PyTorch stack. A new model must load within those constraints or use an independent runtime that does not replace the shared PyTorch packages. Parakeet, Moonshine and SenseVoice are examples: they use ONNX runtimes to remain independent of the Transformers/PyTorch runtime. Moonshine and SenseVoice use sherpa-onnx and are deliberately CPU-only.

Before implementation, record the checkpoint's model ID, license, supported languages, expected sample rate, maximum input duration, precision requirements, timestamp behavior and native decoding controls. Verify the model card and test a short representative audio sample.

## 2. Implement a wrapper

Create `scripts/<name>_pipeline.py`:

```python
#!/usr/bin/env python3
"""Describe model, checkpoint, license, languages, limits and option mapping."""
import common
from common import ModelSpec, run

SUPPORTS = frozenset({"temperature", "threads", "seed"})

def extra(parser):
    parser.add_argument("--my-option", default=None, help="Model-specific setting")

def load(model_id, device, args):
    # Import heavyweight libraries inside functions so --help and docs can run
    # without loading torch, downloading weights or requiring a GPU.
    ...
    return model_or_bundle

def infer(model, wav, device, args):
    # wav is a float32 NumPy array: mono, 16 kHz, one speech chunk.
    # Return (recognized_text, optional_info).
    # info may include language and segments [(start_s, end_s, text)].
    ...
    return text, None

SPEC = ModelSpec(
    key="myengine",
    default_model_id="organization/checkpoint",
    default_chunk_s=30.0,
    load=load,
    infer=infer,
    extra_args=extra,
    supports=SUPPORTS,
)

if __name__ == "__main__":
    run(SPEC)
```

The exact loader/inference code depends on the model. Preserve these contracts:

- `load(model_id, device, args)` returns the object consumed by `infer`.
- `device` is `"cuda"` for PyTorch's GPU API (which can be ROCm on AMD) or `"cpu"`.
- `infer(model, wav, device, args)` receives one float32 mono 16 kHz chunk.
- Return `(text, info)`. `info` may be `None`, or a dictionary with a detected `language` and/or `segments`. Segment times are seconds relative to the chunk start.
- Set `gpu=False` in `ModelSpec` for a runtime that is intentionally CPU-only, as with the current ONNX Parakeet wrapper.
- Set `english_only=True` only when the configured checkpoint truly cannot process other languages.

## 3. Declare option support honestly

The shared options are declared in `common.SHARED_OPTIONS`. Put an option in `SUPPORTS` only if the wrapper applies it to inference. Do not claim support merely because the parser accepts the flag.

For Hugging Face generation models, `common.gen_kwargs(args)` maps temperature and beam size to generation keyword arguments. `common.with_decode_fallback()` can retry with default generation settings when a model rejects optional generation kwargs. Do not catch arbitrary model errors or suppress shape/input errors.

Vocabulary prompting is optional. If a model has no prompt/context facility, leave `prompt` out of `SUPPORTS`; the shared runtime then reports that the setting is ignored and skips dictionary loading for that engine.

## 4. Register the engine

Add an `EngineDef` in `scripts/engines.py`:

```python
EngineDef("myengine", "python", "myengine_pipeline.py", (), "Short model description"),
```

The tag becomes the output directory name. Add the engine to `PRIORITY` only after you have a defensible reason for its position. This ranking is used only for vote ties and low-confidence fallbacks; it must never override a strict majority.

A single wrapper may serve multiple tags with different fixed arguments, as `granite` and `granite41` do.

## 5. Test

The Python smoke test uses stubs and does not download model weights. Add the new tag to the test's engine coverage and verify that:

- `--help` works without importing model libraries;
- the wrapper accepts the common options;
- the output JSON follows the documented schema;
- output paths and labels are correct;
- skip and `--force` behavior work;
- comparison and fusion can consume the output.

Run the test suite:

```bash
uv run python tests/smoke-test-python.py
bash tests/smoke-test.sh
```

Then run the new wrapper on a short real recording and inspect the transcript, timestamps, device, memory use and failure behavior. Stub tests cannot validate model loading or real inference.

## 6. Update documentation and generated references

Update all of the following together:

- [Speech engines](../guide/engines.md): checkpoint, license, languages, runtime, device support, chunk limits, timestamp quality and limitations.
- [Codebase tour](../guide/codebase.md): wrapper and registry responsibilities.
- `scripts/engines.py`: registry and priority.
- `CHANGELOG.md`: user-visible change.
- The engine's docstring and `--help` output.
- The CLI reference is generated from argparse and each wrapper's `supports` declaration during the MkDocs build; do not edit the generated page by hand.

## Engines that need a separate environment

If the model cannot coexist with the pinned dependencies, run it in an independent environment and write its results into the standard per-recording layout. The JSON must include `transcription` entries with `text` and millisecond `offsets.from/to`. Then `compare_models.py` can read the custom engine folder, and `fuse_transcripts.py` can include it when its tag is listed in `--engines`. See [Engine JSON format](../reference/formats.md#engine-json-namemicjson-namenvdajson).
