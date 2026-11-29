"""The engines the pipeline knows about. `tag` is the sub-folder name under <recording>/ ."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineDef:
    tag: str
    kind: str                 # "whispercpp" (external binary) or "python" (scripts/<script>)
    script: str = ""
    args: tuple = ()          # extra CLI args (the language is passed separately, default English)
    note: str = ""


ENGINES: dict[str, EngineDef] = {e.tag: e for e in [
    EngineDef("whispercpp", "whispercpp", note="whisper.cpp, ggml large-v3 (needs --whisper-home)"),
    EngineDef("whisper", "python", "whisper_pipeline.py", (), "OpenAI Whisper large-v3, PyTorch"),
    EngineDef("qwen", "python", "qwen_pipeline.py", (), "Qwen3-ASR 1.7B"),
    EngineDef("granite", "python", "granite_pipeline.py", (),
              "IBM Granite Speech 5.0 2B (Oct 2026)"),
    EngineDef("granite41", "python", "granite_pipeline.py",
              ("--model-id", "ibm-granite/granite-speech-4.1-2b"),
              "IBM Granite Speech 4.1 2B"),
    EngineDef("parakeet", "python", "parakeet_pipeline.py", (),
              "NVIDIA Parakeet TDT 0.6B v2 (English), ONNX, CPU"),
    EngineDef("kyutai", "python", "kyutai_pipeline.py", (),
              "Kyutai STT 2.6B (English)"),
]}

ALL_TAGS = list(ENGINES)

# Prior used ONLY to break ties and as a fallback: roughly the order of English accuracy on the
# Open ASR Leaderboard. It never overrides a clear majority.
PRIORITY = ["granite41", "qwen", "granite", "parakeet", "kyutai", "whisper", "whispercpp"]

# Shared decoding options (common.SHARED_OPTIONS) that whisper-cli can apply, see whispercpp_runner.build_args.
WHISPERCPP_SUPPORTS = frozenset({"language", "temperature", "beam_size", "prompt", "threads",
                                 "no_speech_threshold", "logprob_threshold", "compression_ratio_threshold"})
