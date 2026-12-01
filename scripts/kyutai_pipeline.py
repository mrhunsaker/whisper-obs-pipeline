#!/usr/bin/env python3
"""Transcribe recordings with Kyutai STT 2.6B English (Open ASR leaderboard English avg ~6.4% WER).

Model:    kyutai/stt-2.6b-en-trfs  (CC-BY-4.0, English only). Natively supported by
          Transformers >= 4.53, so it fits this project's pinned transformers.
Note:     it is a streaming model with a 2.5 s output delay; here it is run offline per chunk
          with silence appended so the last words are flushed. It wants 24 kHz audio, so each
          chunk is resampled from 16 kHz.

The processor must receive audio by keyword: its first positional parameter is images.
The processor output is moved to the model device and validated before generation.

How the shared options map onto Kyutai STT:
    --temperature    `do_sample` + `temperature` passed to generate()
    --max-new-tokens `max_new_tokens` (the model caps it at the number of audio frames)
    --threads/--seed torch.set_num_threads / torch.manual_seed
  The model is English-only (--language en is accepted silently) and has no prompt or beam
  search; --prompt, --beam-size and the Whisper-family thresholds are reported and ignored.

    uv run scripts/kyutai_pipeline.py ~/Videos/recordings
"""
import traceback

import numpy as np

import common
from common import SR, ModelSpec, run

SUPPORTS = frozenset({"temperature", "max_new_tokens", "threads", "seed"})
MODEL_SR = 24000
PREFIX_S, SUFFIX_S = 1.0, 3.0


def load(model_id, device, args):
    import torch
    from transformers import KyutaiSpeechToTextForConditionalGeneration, KyutaiSpeechToTextProcessor

    on_gpu = device == "cuda"
    processor = KyutaiSpeechToTextProcessor.from_pretrained(model_id)
    model = KyutaiSpeechToTextForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16 if on_gpu else torch.float32,
        device_map="cuda:0" if on_gpu else "cpu")
    model.eval()
    return model, processor


def prepare_inputs(processor, audio, model):
    """Pass audio through the processor's named audio input and move its batch to the model."""
    inputs = processor(audio=audio)
    # BatchFeature.to() may return a new object; always keep its return value.
    # Keep the codec input in the processor's native float32 dtype. Kyutai's Mimi
    # codec convolution stack retains float32 bias parameters even when the text model
    # is loaded in bfloat16; casting the whole BatchFeature to model.dtype causes
    # "Input type (BFloat16) and bias type (float) should be the same".
    inputs = inputs.to(model.device)
    missing = {"input_values"} - set(inputs.keys())
    if missing:
        raise RuntimeError(
            f"processor output is missing {sorted(missing)} (got {sorted(inputs.keys())}); "
            "the Kyutai generate() path cannot run without them")
    return inputs


def infer(bundle, wav, device, args):
    import torch
    import torchaudio

    model, processor = bundle
    x = torchaudio.functional.resample(torch.from_numpy(wav), SR, MODEL_SR).numpy()
    fe = processor.feature_extractor
    # Pad with silence ourselves unless the checkpoint's feature extractor already does.
    if not getattr(fe, "audio_silence_prefix_seconds", 0):
        x = np.concatenate([np.zeros(int(PREFIX_S * MODEL_SR), dtype=np.float32), x])
    if not getattr(fe, "audio_delay_seconds", 0):
        x = np.concatenate([x, np.zeros(int(SUFFIX_S * MODEL_SR), dtype=np.float32)])
    inputs = prepare_inputs(processor, x, model)
    tuned = {k: v for k, v in common.gen_kwargs(args).items() if k != "num_beams"}
    if args.max_new_tokens:
        tuned["max_new_tokens"] = args.max_new_tokens

    # Kyutai's generation path currently triggers TorchInductor/Triton compilation
    # on ROCm. On some ROCm/Triton combinations, Inductor's launcher expects
    # KernelMetadata.cluster_dims, which the installed Triton does not expose.
    # Keep this engine on the GPU, but run its generation call in eager PyTorch.
    # torch.compiler.disable() also prevents recursively-called model frames from
    # being captured by Dynamo; other engine processes retain their normal settings.
    @torch.compiler.disable
    def generate(opts):
        with torch.inference_mode():
            return model.generate(**inputs, **opts)

    try:
        out = common.with_decode_fallback("kyutai", lambda: generate(tuned), lambda: generate({}))
    except Exception:
        # Engine.transcribe (common.py) swallows the traceback when it falls back to CPU;
        # print it here so the failing frame is visible in the log either way.
        common.log("[kyutai] full traceback of the failing call:")
        traceback.print_exc()
        raise
    return processor.batch_decode(out, skip_special_tokens=True)[0].strip(), None


SPEC = ModelSpec(key="kyutai", default_model_id="kyutai/stt-2.6b-en-trfs", default_chunk_s=20.0,
                 load=load, infer=infer, supports=SUPPORTS, english_only=True)

if __name__ == "__main__":
    run(SPEC)