"""The engines the pipeline knows about. tag is the sub-folder name under each recording."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineDef:
    tag: str
    kind: str
    script: str = ""
    args: tuple = ()
    note: str = ""
    supports_prompt: bool = True
    default_enabled: bool = True


ENGINES: dict[str, EngineDef] = {e.tag: e for e in [
    EngineDef("whisper", "python", "whisper_pipeline.py", (), "OpenAI Whisper large-v3, PyTorch"),
    EngineDef("granite", "python", "granite_pipeline.py", (),
              "IBM Granite Speech 5.0 2B (Oct 2026)"),
    EngineDef("granite41", "python", "granite_pipeline.py",
              ("--model-id", "ibm-granite/granite-speech-4.1-2b"),
              "IBM Granite Speech 4.1 2B"),
    EngineDef("parakeet", "python", "parakeet_pipeline.py", (),
              "NVIDIA Parakeet TDT 0.6B v2 (English), ONNX, CPU", False),
    EngineDef("kyutai", "python", "kyutai_pipeline.py", (),
              "Kyutai STT 2.6B (English)", False),
    EngineDef("nemotron", "python", "nemotron_pipeline.py", (), "NVIDIA Nemotron 3.5 ASR 0.6B (40 locales)", False),
    EngineDef("qwen", "python", "qwen_pipeline.py", (), "Qwen3-ASR 1.7B (Transformers-native, 30 languages)"),
    EngineDef("qwen06", "python", "qwen06_pipeline.py", (), "Qwen3-ASR 0.6B (Transformers-native, 30 languages; optional)", True, False),
    # Edge/mobile-oriented CPU models are optional so they do not add CPU work to the default GPU run.
    EngineDef("distil", "python", "distil_pipeline.py", (),
              "Distil-Whisper large-v3 (English, prompt-capable, optional)", True, False),
    EngineDef("moonshine", "python", "moonshine_pipeline.py", (),
              "Moonshine Base English (Sherpa-ONNX int8, CPU-only, optional)", False, False),
    EngineDef("sensevoice", "python", "sensevoice_pipeline.py", (),
              "SenseVoice Small (English, Chinese, Cantonese, Japanese, Korean; Sherpa-ONNX int8, CPU-only, optional)", False, False),
]}

ALL_TAGS = list(ENGINES)
DEFAULT_TAGS = [tag for tag, definition in ENGINES.items() if definition.default_enabled]

# Prior used ONLY to break ties and as a fallback. Similar Whisper-family checkpoints are kept
# below the more architecturally distinct engines; priority never overrides a strict majority.
PRIORITY = ["granite41", "granite", "nemotron", "qwen", "qwen06", "sensevoice", "moonshine", "parakeet", "kyutai", "whisper", "distil"]
