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
    EngineDef("funasr", "python", "funasr_pipeline.py", (), "Fun-ASR-Nano 0.8B (multilingual, prompt + keywords)"),
    EngineDef("vibevoice", "python", "vibevoice_pipeline.py", (), "Microsoft VibeVoice-ASR (multilingual, prompt-capable)"),
    EngineDef("nemotron", "python", "nemotron_pipeline.py", (), "NVIDIA Nemotron 3.5 ASR 0.6B (40 locales)", False),
    EngineDef("canary-qwen", "python", "canary_qwen_pipeline.py", (), "NVIDIA Canary-Qwen 2.5B (NeMo, multilingual)", True, False),
    EngineDef("seaco", "python", "seaco_pipeline.py", (), "SeACo-Paraformer (Mandarin, contextual hotwords)", True, False),
    EngineDef("distil", "python", "distil_pipeline.py", (),
              "Distil-Whisper large-v3 (English, prompt-capable, optional)", True, False),
]}

ALL_TAGS = list(ENGINES)
DEFAULT_TAGS = [tag for tag, definition in ENGINES.items() if definition.default_enabled]

# Prior used ONLY to break ties and as a fallback. Similar Whisper-family checkpoints are kept
# below the more architecturally distinct engines; priority never overrides a strict majority.
PRIORITY = ["granite41", "granite", "canary-qwen", "nemotron", "funasr", "vibevoice", "seaco", "parakeet", "kyutai", "whisper", "distil"]
