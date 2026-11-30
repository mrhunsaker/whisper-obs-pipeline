#!/usr/bin/env python3
"""NVIDIA Nemotron 3.5 ASR Streaming through Transformers >=5.13.0.

The model is an RNNT/Conformer recognizer with multilingual locale conditioning. This
adapter uses the supported offline generate path on the pipeline's pre-segmented audio.
"""
from __future__ import annotations

import common
from common import SR, ModelSpec, run

SUPPORTS = frozenset({"language", "max_new_tokens", "threads", "seed"})

LOCALES = {
    "en": "en-US", "de": "de-DE", "fr": "fr-FR", "es": "es-ES",
    "pt": "pt-PT", "it": "it-IT", "ja": "ja-JP", "ko": "ko-KR",
    "zh": "zh-CN", "ru": "ru-RU", "nl": "nl-NL", "ar": "ar-SA",
    "bg": "bg-BG", "cs": "cs-CZ", "da": "da-DK", "el": "el-GR",
    "et": "et-EE", "fi": "fi-FI", "hi": "hi-IN", "hr": "hr-HR",
    "hu": "hu-HU", "id": "id-ID", "lt": "lt-LT", "lv": "lv-LV",
    "no": "nb-NO", "pl": "pl-PL", "ro": "ro-RO", "sk": "sk-SK",
    "sl": "sl-SI", "sv": "sv-SE", "th": "th-TH", "tr": "tr-TR",
    "uk": "uk-UA", "vi": "vi-VN",
}


def load(model_id, device, args):
    import torch
    from transformers import AutoModelForRNNT, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForRNNT.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="cuda:0" if device == "cuda" else "cpu",
    )
    model.eval()
    return model, processor


def infer(bundle, wav, device, args):
    import torch

    model, processor = bundle
    lang = common.language_code(args.language)
    if not lang or lang == "auto":
        lang = "auto"
    else:
        lang = LOCALES.get(lang, lang)
    inputs = processor(
        wav,
        sampling_rate=SR,
        language=lang,
        return_tensors="pt",
    ).to(model.device, dtype=model.dtype)
    opts = {}
    if args.max_new_tokens:
        opts["max_new_tokens"] = args.max_new_tokens
    with torch.inference_mode():
        output = model.generate(**inputs, return_dict_in_generate=True, **opts)
    decoded = processor.decode(output.sequences, skip_special_tokens=True)
    text = decoded[0] if isinstance(decoded, (list, tuple)) else decoded
    return str(text).strip(), None


SPEC = ModelSpec(
    key="nemotron",
    default_model_id="nvidia/nemotron-3.5-asr-streaming-0.6b",
    default_chunk_s=30.0,
    load=load,
    infer=infer,
    supports=SUPPORTS,
)

if __name__ == "__main__":
    run(SPEC)
