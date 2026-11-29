#!/usr/bin/env python3
"""Transcribe OBS multitrack recordings with Qwen3-ASR (mic + screen reader, mix track skipped).

Model:    Qwen/Qwen3-ASR-1.7B  (Apache 2.0; 52 languages/dialects; auto language ID)
          use --model-id Qwen/Qwen3-ASR-0.6B for a lighter/faster model
Backend:  `qwen-asr` package, transformers backend (vLLM is not used: not practical on a laptop AMD GPU)

How the shared options map onto Qwen3-ASR's own terms:
    --language       `language` (full name; en -> English). Unset = auto-detect
    --prompt         `context`: the system prompt the model conditions on (names, jargon, hot words)
    --max-new-tokens `max_new_tokens`
    --temperature    `do_sample` + `temperature` passed through to the underlying generate()
    --beam-size      `num_beams` passed through to generate()
    --threads/--seed torch.set_num_threads / torch.manual_seed
  The model has no equivalent of the Whisper-family thresholds; those are reported and ignored.

    uv run scripts/qwen_pipeline.py ~/Videos/recordings            # every recording in the folder
    uv run scripts/qwen_pipeline.py "2026-10-24 12-25-06.mkv" --language en
"""
import os
import tempfile

import common
from common import SR, ModelSpec, run

SUPPORTS = frozenset({"language", "temperature", "beam_size", "prompt", "max_new_tokens", "threads", "seed"})


def load(model_id, device, args):
    import torch
    from qwen_asr import Qwen3ASRModel

    on_gpu = device == "cuda"
    m = Qwen3ASRModel.from_pretrained(
        model_id,
        dtype=torch.bfloat16 if on_gpu else torch.float32,
        device_map="cuda:0" if on_gpu else "cpu",
        max_inference_batch_size=1,
        max_new_tokens=args.max_new_tokens or 1024,
    )
    kw = common.gen_kwargs(args)
    if kw:  # qwen-asr calls model.generate(max_new_tokens=...) only; add the sampling/beam options
        orig = m.model.generate

        def generate(*a, **k):
            return common.with_decode_fallback("qwen", lambda: orig(*a, **{**kw, **k}), lambda: orig(*a, **k))

        m.model.generate = generate
    return m


def infer(model, wav, device, args):
    import soundfile as sf

    # a temp file is the most reliably supported input type of qwen-asr
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sf.write(path, wav, SR)
        res = model.transcribe(audio=path, context=args.prompt or "",
                               language=common.language_name(args.language) or None)
    finally:
        os.unlink(path)
    r = res[0]
    return r.text, {"language": getattr(r, "language", None)}


SPEC = ModelSpec(key="qwen", default_model_id="Qwen/Qwen3-ASR-1.7B", default_chunk_s=30.0,
                 load=load, infer=infer, supports=SUPPORTS)

if __name__ == "__main__":
    run(SPEC)
