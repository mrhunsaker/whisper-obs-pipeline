# Adding an engine

An engine is one script that knows how to load a model and transcribe one chunk of audio. Everything else (splitting audio, finding speech, GPU fallback, writing the files, skipping finished work, the command line) comes from `scripts/common.py`.

## 1. Check the software stack first

The project pins `transformers==4.57.6` and a ROCm build of PyTorch. A model is easy to add only if it loads with those. If it needs a newer `transformers`, NeMo, or its own PyTorch, adding it to this environment would break the other engines; see [Considered and left out](../guide/engines.md#considered-and-left-out). A model that runs through a separate runtime (like Parakeet through ONNX Runtime) is a good alternative.

## 2. Write the script

Create `scripts/<name>_pipeline.py`:

```python
#!/usr/bin/env python3
"""Transcribe recordings with <Model> (what it is, licence, limits, how the shared options map)."""
import common
from common import SR, ModelSpec, run

# Shared options this engine really applies (see common.SHARED_OPTIONS).
SUPPORTS = frozenset({"temperature", "threads", "seed"})


def extra(p):                       # only options unique to this engine
    p.add_argument("--my-option", default=None, help="...")


def load(model_id, device, args):
    """Return whatever infer() needs. device is "cuda" (the ROCm GPU) or "cpu"."""
    import torch                    # heavy imports inside functions
    from transformers import AutoModel, AutoProcessor
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    ...
    return model, processor


def infer(bundle, wav, device, args):
    """wav: float32 mono 16 kHz numpy array, one speech chunk.
    Return (text, info). info may be None or contain
      "language": "en"                         a detected language
      "segments": [(start_s, end_s, text)]     your own timestamps, relative to the chunk
    """
    kw = common.gen_kwargs(args)    # --temperature / --beam-size as Hugging Face generate() kwargs
    ...
    return text, None


SPEC = ModelSpec(key="myengine", default_model_id="org/model", default_chunk_s=30.0,
                 load=load, infer=infer, extra_args=extra, supports=SUPPORTS)

if __name__ == "__main__":
    run(SPEC)
```

`ModelSpec` fields:

| Field | Meaning |
|---|---|
| `key` | Default output folder name (`<name>/<key>/`) |
| `default_model_id` | Model identifier |
| `default_chunk_s` | The model's hard limit per call. Chunks are cut to at most this length |
| `load`, `infer` | As above |
| `extra_args` | Adds engine-specific options to the parser |
| `gpu` | `False` for engines that never use PyTorch (always run on the CPU) |
| `supports` | The shared options the engine applies. Others the user sets are reported once and ignored |
| `english_only` | Accept `--language en` silently, warn for anything else |

Rules to follow:

- **Use the shared options.** Map `--temperature`, `--beam-size`, `--prompt`, `--max-new-tokens`, `--threads`, `--seed`, `--language` and the thresholds to your model's native names, and list what you apply in `supports`. Use `common.gen_kwargs(args)` for Hugging Face `generate()` and `common.with_decode_fallback(...)` so a model that rejects an option falls back to defaults with a notice.
- **Do not catch GPU errors.** Let `RuntimeError` (HIP errors, out of memory) propagate: `common.Engine` handles them by falling back to the CPU.
- **Return plain text.** Casing and punctuation are fine; comparison ignores them.
- **Document the mapping** in the script's docstring, in the same style as the others.

## 3. Register it

In `scripts/engines.py`:

```python
EngineDef("myengine", "python", "myengine_pipeline.py", (), "Short description"),
```

Add the tag to `PRIORITY` at the position that reflects its expected accuracy. The prior is used only for tie-breaks and fallbacks, never to overrule a majority. A tag can also share a script with another engine by passing different arguments, as `granite41` does:

```python
EngineDef("granite41", "python", "granite_pipeline.py",
          ("--model-id", "ibm-granite/granite-speech-4.1-2b"), "IBM Granite Speech 4.1 2B"),
```

## 4. Test it

Add the new script to the loop in `tests/smoke-test-python.py` that checks every engine accepts every shared option, then run the suite. Then run the engine once on a short real recording:

```bash
uv run scripts/myengine_pipeline.py ~/Videos/recordings --engines myengine
uv run translate ~/Videos/recordings --engines myengine,qwen,granite
```

Check the log for the device it used and for any "ignored" notices.

## 5. Document it

- Add the engine to the table and detail section in `docs/guide/engines.md`, including its row in the native-terms table.
- Add a line to `CHANGELOG.md`.
- The command-line reference and the option-support matrix regenerate themselves at build time.

## Engines from a separate environment

If a model cannot share this environment, run it elsewhere and drop its results into the standard layout yourself: write `<name>/<tag>/<name>.mic.json` and `<name>.nvda.json` in the [engine JSON format](../reference/formats.md#engine-json-namemicjson-namenvdajson), with segment times in milliseconds. `compare_models.py` accepts any folder name with `--engines`, and the fusion step reads every engine folder listed in `--engines` (pass your tag there), so a custom folder takes part in both.
