"""Shared plumbing for the model scripts (Whisper, Granite, Nemotron, Qwen, and CPU ONNX engines).

Input   : OBS multitrack recordings. Audio stream 0 is the playback MIX and is never decoded
          or transcribed; stream 1 = mic, stream 2 = screen reader by default (the numbering of
          whisperCPPPipeline.sh --mic-track/--nvda-track). The tracks are split once into
          <name>/audio/mic.wav and nvda.wav (scripts/preprocess.py) and every engine reuses them,
          so all engines hear identical samples.
Output  : <dir>/<name>/<tag>/ - one sub folder per engine, in whisper.cpp's split-mode shapes:

              <name>.mic.json    whisper.cpp "--output-json" layout (+ a "pipeline" block)
              <name>.nvda.json
              <name>.merged.srt  [LABEL] text, ordered by time
              <name>.merged.txt  (written last; also the "already done" marker)

Speed   : only speech regions are sent to the model (energy-based VAD), so silence is never
          transcribed (no hallucinated text, no wasted GPU time).
Device  : AMD GPU through a ROCm build of PyTorch first; on a load failure, HIP error or repeated
          out-of-memory it drops to CPU and carries on.
Vocab   : a repo-root .dictionary file (one term per line, '#' comments) is loaded as the
          --prompt hint for Whisper, Distil-Whisper, Qwen and Granite.
          Parakeet, Kyutai, Nemotron, Moonshine and SenseVoice skip it. Override with
          --prompt; point somewhere else with --dictionary.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

import layout
import preprocess

SR = 16000  # every model here wants 16 kHz mono
ANNOTATION = re.compile(r"^\s*[\[\(].*[\]\)]\s*$")  # "[BLANK_AUDIO]", "(music)", ...
KINDS = ("mic", "nvda")  # file-name tags, identical to the shell script
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DICTIONARY = REPO_ROOT / ".dictionary"


def log(*a: Any) -> None:
    print("[pipeline]", *a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Model spec
# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    key: str                  # engine registry key
    default_model_id: str
    default_chunk_s: float    # hard per-call limit of the model
    load: Callable[[str, str, argparse.Namespace], Any]
    # infer(model, wav_f32_16k, device, args) -> (text, info)
    #   info may contain: "language": str, "segments": [(start_s, end_s, text), ...]
    #   (segment times relative to the chunk) when the model gives its own timestamps
    infer: Callable[[Any, np.ndarray, str, argparse.Namespace], tuple[str, Optional[dict]]]
    extra_args: Optional[Callable[[argparse.ArgumentParser], None]] = None
    gpu: bool = True          # False: model runs without PyTorch (e.g. ONNX) -> always CPU
    # Which shared decoding options (see SHARED_OPTIONS) this engine really applies. Options the
    # user sets that are not listed are reported once and ignored, never silently dropped.
    supports: frozenset = frozenset()
    english_only: bool = False  # accepts --language en/english silently, warns for anything else


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser(spec: ModelSpec) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=f"Transcribe OBS multitrack recordings with {spec.default_model_id}")
    p.add_argument("inputs", nargs="+", type=Path,
                   help="recording(s) and/or folder(s) of them (folders are not searched recursively)")
    p.add_argument("--tag", default=spec.key,
                   help=f"name of the output sub folder (default {spec.key}); lets one script serve several models")
    p.add_argument("--mic-track", type=int, default=1,
                   help="0-based audio stream of the microphone (default 1; stream 0 = OBS mix is skipped)")
    p.add_argument("--nvda-track", type=int, default=2,
                   help="0-based audio stream of the screen reader / desktop audio (default 2)")
    p.add_argument("--mic-label", default="MRH")
    p.add_argument("--nvda-label", default="NVDA")
    p.add_argument("--force", action="store_true", help="re-transcribe (and re-split audio) even if up to date")
    p.add_argument("--model-id", default=None, help=f"override (default {spec.default_model_id})")
    p.add_argument("--offline", action="store_true",
                   help="disable Hugging Face network access; all model files must already be cached")
    p.add_argument("--model-cache", type=Path, default=None,
                   help="Hugging Face cache root (sets HF_HOME before loading models)")
    add_decoding_args(p)

    g = p.add_argument_group("device (CUDA / ROCm)")
    g.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto",
                   help="auto/gpu: available CUDA or ROCm GPU, with CPU fallback; cpu: force CPU")
    g.add_argument("--no-cpu-fallback", action="store_true",
                   help="raise instead of falling back to CPU when the GPU fails")
    g.add_argument("--gpu-index", type=int, default=None,
                   help="select a GPU by index (CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES)")
    g.add_argument("--hsa-override", default=None, metavar="X.Y.Z",
                   help="ROCm on Linux only: HSA_OVERRIDE_GFX_VERSION (e.g. 11.0.0) for GPUs ROCm doesn't officially list")

    s = p.add_argument_group("segmentation")
    s.add_argument("--target-s", type=float, default=15.0,
                   help="pack neighbouring speech regions into chunks of about this many seconds "
                        "(smaller = finer timestamps in the merged transcript)")
    s.add_argument("--chunk-s", type=float, default=spec.default_chunk_s,
                   help="hard maximum seconds per model call")
    s.add_argument("--silence-db", type=float, default=-50.0,
                   help="absolute floor (dBFS) below which audio is never treated as speech")
    s.add_argument("--min-gap-s", type=float, default=0.5,
                   help="pauses shorter than this do not split speech regions")
    if spec.extra_args:
        spec.extra_args(p)
    return p



# --------------------------------------------------------------------------- #
# Shared decoding options
# --------------------------------------------------------------------------- #
# Every engine script, run_all.py and whisper.cpp accept the same options. Each engine maps them
# onto its own native terms (the "native term" column of docs/guide/engines.md); an engine that
# has no equivalent reports the option once and ignores it.
SHARED_OPTIONS = {
    "language": "--language",
    "temperature": "--temperature",
    "beam_size": "--beam-size",
    "prompt": "--prompt",
    "max_new_tokens": "--max-new-tokens",
    "threads": "--threads",
    "seed": "--seed",
    "no_speech_threshold": "--no-speech-threshold",
    "logprob_threshold": "--logprob-threshold",
    "compression_ratio_threshold": "--compression-ratio-threshold",
}


def add_decoding_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group(
        "decoding (shared by every engine; each maps these to its own native terms, "
        "and reports any option it has no equivalent for)")
    g.add_argument("--language", default=None,
                   help="spoken language as a code (en) or name (English); 'auto' lets compatible processors detect it. "
                        "Default: en")
    g.add_argument("--temperature", type=float, default=None,
                   help="sampling temperature; 0 = deterministic greedy decoding. Default: the engine's own")
    g.add_argument("--beam-size", type=int, default=None,
                   help="beam-search width; 1 = greedy. Default: the engine's own")
    g.add_argument("--prompt", default=None,
                   help="vocabulary hint such as names and jargon (NVDA, JAWS, ARIA). It biases spelling; it is "
                        "not an instruction. Whisper: initial prompt; Qwen: free-form context; Granite: keyword list. "
                        "Default: the terms of .dictionary in the repo root, when that file exists")
    g.add_argument("--dictionary", default=str(DEFAULT_DICTIONARY),
                   help=f"vocabulary file, one term per line, '#' comments (default {DEFAULT_DICTIONARY}); "
                        "its terms are used as --prompt when --prompt is not given")
    g.add_argument("--max-new-tokens", type=int, default=None,
                   help="upper bound on generated tokens per chunk")
    g.add_argument("--threads", type=int, default=None,
                   help="CPU threads (PyTorch intra-op threads, ONNX Runtime threads, whisper.cpp --threads)")
    g.add_argument("--seed", type=int, default=None,
                   help="random seed; only matters when --temperature is above 0")
    g.add_argument("--no-speech-threshold", type=float, default=None,
                   help="Whisper-family: skip a chunk when the no-speech probability is above this")
    g.add_argument("--logprob-threshold", type=float, default=None,
                   help="Whisper-family: retry at a higher temperature when the average log-probability is below this")
    g.add_argument("--compression-ratio-threshold", type=float, default=None,
                   help="Whisper-family: retry at a higher temperature when the text compresses more than this "
                        "(repetition guard; whisper.cpp calls it the entropy threshold)")


LANG_NAMES = {
    "en": "English", "zh": "Chinese", "yue": "Cantonese", "ja": "Japanese", "ko": "Korean",
    "de": "German", "fr": "French", "es": "Spanish", "pt": "Portuguese", "it": "Italian",
    "ru": "Russian", "ar": "Arabic", "hi": "Hindi", "nl": "Dutch", "tr": "Turkish",
}


def language_name(lang: Optional[str]) -> Optional[str]:
    """'en' -> 'English'; names pass through; None/'auto' -> None (detect)."""
    if not lang or lang.lower() == "auto":
        return None
    return LANG_NAMES.get(lang.lower(), lang)


def language_code(lang: Optional[str]) -> Optional[str]:
    """'English' -> 'en'; codes pass through; None/'auto' -> None (detect)."""
    if not lang or lang.lower() == "auto":
        return None
    inv = {v.lower(): k for k, v in LANG_NAMES.items()}
    return inv.get(lang.lower(), lang.lower())


def is_english(lang: Optional[str]) -> bool:
    return not lang or language_code(lang) == "en"


def gen_kwargs(args: argparse.Namespace) -> dict:
    """Hugging Face generate() kwargs for --temperature / --beam-size (empty = engine default)."""
    kw: dict = {}
    t = getattr(args, "temperature", None)
    if t is not None:
        kw["do_sample"] = t > 0
        if t > 0:
            kw["temperature"] = t
    if getattr(args, "beam_size", None):
        kw["num_beams"] = args.beam_size
    return kw


# --------------------------------------------------------------------------- #
# Vocabulary dictionary (.dictionary)
# --------------------------------------------------------------------------- #
def load_dictionary(path: Optional[str | Path]) -> Optional[str]:
    """Read a vocabulary file (one term per line, '#' comments) into a single hint string.

    Returns None when the file is missing or has no terms."""
    if not path:
        return None
    p = Path(path).expanduser()
    if not p.is_file():
        return None
    terms = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            terms.append(line)
    return ", ".join(terms) or None


def apply_dictionary(args: argparse.Namespace, spec: Optional[ModelSpec] = None) -> None:
    """Fill --prompt from --dictionary when the user gave no prompt and the engine can use one.

    Engines without a prompt input (parakeet, kyutai, nemotron, moonshine, sensevoice) skip the dictionary entirely, so they do
    not spam "ignored" notices on every run."""
    if getattr(args, "prompt", None) is not None:
        return
    if spec is not None and "prompt" not in spec.supports:
        return
    text = load_dictionary(getattr(args, "dictionary", None) or DEFAULT_DICTIONARY)
    if text:
        args.prompt = text
        src = Path(str(getattr(args, "dictionary", "") or DEFAULT_DICTIONARY)).name
        notice(f"vocabulary hints loaded from {src}: {text}")


_ONCE: set = set()


def notice(msg: str) -> None:
    if msg not in _ONCE:
        _ONCE.add(msg)
        log(msg)


def warn_unsupported(spec: ModelSpec, args: argparse.Namespace) -> None:
    for dest, flag in SHARED_OPTIONS.items():
        value = getattr(args, dest, None)
        if value is None or dest in spec.supports:
            continue
        if dest == "language" and spec.english_only and is_english(value):
            continue
        notice(f"[{spec.key}] {flag} {value} is ignored: this engine has no equivalent setting")


def prepare_runtime(spec: ModelSpec, args: argparse.Namespace) -> None:
    """Seed and CPU thread count for PyTorch engines (ONNX/whisper.cpp apply --threads themselves)."""
    if not spec.gpu:
        return
    if args.seed is None and not args.threads:
        return
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.seed is not None:
        torch.manual_seed(args.seed)


def with_decode_fallback(spec_key: str, tuned, plain):
    """Retry without optional generation kwargs only for recognizable argument/config errors."""
    try:
        return tuned()
    except TypeError as e:
        message = str(e).lower()
        if not any(term in message for term in ("unexpected keyword", "unexpected argument",
                                                "invalid keyword", "bad kwarg", "takes no keyword")):
            raise
        notice(f"[{spec_key}] decoding options not accepted by this model (TypeError: {e}); using defaults")
        return plain()
    except NotImplementedError as e:
        notice(f"[{spec_key}] decoding options not accepted by this model (NotImplementedError: {e}); using defaults")
        return plain()
    except ValueError as e:
        message = str(e).lower()
        # A prompt/context overflow or malformed input is not fixed by dropping sampling kwargs.
        if any(term in message for term in ("decoder_input_ids", "max_target_positions", "input_values",
                                            "input_features", "audio length", "shape")):
            raise
        if not any(term in message for term in ("generation config", "generation mode", "num_beams",
                                                "do_sample", "temperature", "not supported")):
            raise
        notice(f"[{spec_key}] decoding options not accepted by this model (ValueError: {e}); using defaults")
        return plain()


def configure_env(args: argparse.Namespace) -> None:
    """Configure cache/offline behavior before importing model libraries."""
    if getattr(args, "model_cache", None):
        cache = args.model_cache.expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache)
        os.environ["HF_HUB_CACHE"] = str(cache / "hub")
    if getattr(args, "offline", False):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    if args.gpu_index is not None:
        os.environ["HIP_VISIBLE_DEVICES"] = str(args.gpu_index)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
    if args.hsa_override:
        os.environ["HSA_OVERRIDE_GFX_VERSION"] = args.hsa_override
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# --------------------------------------------------------------------------- #
# Audio in
# --------------------------------------------------------------------------- #
def _read_wav(path: Path) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        raise RuntimeError(f"{path.name} is {sr} Hz, expected {SR}")
    return x


def load_source(src: Path, kind: str, args: argparse.Namespace) -> np.ndarray:
    """mic.wav / nvda.wav of this recording (created by preprocess.split_one if missing or stale)."""
    preprocess.split_one(src, args.mic_track, args.nvda_track, force=False)
    return _read_wav(layout.wav_path(src, kind))


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def split_chunks(x: np.ndarray, max_s: float, search_s: float = 4.0) -> list[tuple[int, int]]:
    """Hard-limit splitter: cuts at the quietest 20 ms frame in the last `search_s` seconds."""
    n, max_n, frame = len(x), int(max_s * SR), int(0.02 * SR)
    out, start = [], 0
    while start < n:
        end = min(start + max_n, n)
        if end < n:
            lo = max(start + int((max_s - search_s) * SR), start + SR)
            seg = x[lo:end]
            nfr = len(seg) // frame
            if nfr > 0:
                energy = np.square(seg[: nfr * frame]).reshape(nfr, frame).mean(axis=1)
                end = lo + int(energy.argmin()) * frame + frame // 2
        end = max(end, start + 1)
        out.append((start, end))
        start = end
    return out


def segment_speech(x: np.ndarray, *, max_s: float, target_s: float, silence_db: float,
                   min_gap_s: float = 0.5, min_speech_s: float = 0.2,
                   pad_s: float = 0.15) -> list[tuple[int, int]]:
    """Energy VAD -> speech regions -> packed into chunks of ~target_s at pauses.
    Returns (start, end) sample indices. Silent stretches are not returned at all."""
    frame = int(0.03 * SR)
    nfr = len(x) // frame
    if nfr == 0:
        return []
    f = x[: nfr * frame].reshape(nfr, frame).astype(np.float64)
    e = 10.0 * np.log10(np.mean(f * f, axis=1) + 1e-12)
    thr = max(silence_db, float(np.percentile(e, 10)) + 10.0)  # adapts to a noisy mic
    idx = np.flatnonzero(e > thr)
    if idx.size == 0:
        return []

    brk = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[brk + 1]]
    ends = np.r_[idx[brk], idx[-1]] + 1

    gap_f = max(1, int(min_gap_s * SR / frame))
    merged: list[list[int]] = []
    for s, en in zip(starts, ends):
        if merged and s - merged[-1][1] < gap_f:
            merged[-1][1] = int(en)
        else:
            merged.append([int(s), int(en)])

    pad = int(pad_s * SR)
    regions = [(max(0, s * frame - pad), min(len(x), en * frame + pad))
               for s, en in merged if (en - s) * frame >= min_speech_s * SR]

    target, max_n = int(target_s * SR), int(max_s * SR)
    packed: list[list[int]] = []
    for s, en in regions:
        if packed and en - packed[-1][0] <= target:
            packed[-1][1] = en
        else:
            packed.append([s, en])

    out: list[tuple[int, int]] = []
    for a, b in packed:
        if b - a > max_n:
            out += [(a + c, a + d) for c, d in split_chunks(x[a:b], max_s)]
        else:
            out.append((a, b))
    return out


# --------------------------------------------------------------------------- #
# Device handling with CPU fallback
# --------------------------------------------------------------------------- #
def resolve_device(pref: str, gpu_ok: bool = True) -> str:
    if pref == "cpu":
        return "cpu"
    if not gpu_ok:
        log("this model runs through ONNX Runtime (no PyTorch), CPU only")
        return "cpu"
    import torch
    hip = getattr(torch.version, "hip", None)
    cuda = getattr(torch.version, "cuda", None)
    if not hip and not cuda:
        log(f"PyTorch {torch.__version__} is a CPU build (no CUDA or ROCm runtime detected).")
    if torch.cuda.is_available():  # NVIDIA CUDA and AMD ROCm builds share this PyTorch API
        backend = "ROCm/HIP " + hip if hip else "CUDA " + str(cuda)
        log(f"GPU: {torch.cuda.get_device_name(0)} ({backend})")
        return "cuda"
    log("PyTorch sees no usable GPU - using CPU")
    return "cpu"


def _free_gpu() -> None:
    gc.collect()
    if "torch" in sys.modules:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def is_device_error(exc: Exception) -> bool:
    """Return True only for failures that plausibly benefit from retrying on the CPU."""
    if isinstance(exc, MemoryError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    message = str(exc).lower()
    markers = (
        "out of memory", "hip error", "hip runtime", "cuda error", "cuda runtime",
        "device-side assert", "invalid device function", "no kernel image",
        "rocblas", "miopen", "cublas", "hipblas", "gpu driver", "device is lost",
        "launch failed", "memory access fault", "hsa_status_error",
    )
    return any(marker in message for marker in markers)


class Engine:
    """Loads the model on the GPU if possible; any failure drops to CPU and stays there."""

    def __init__(self, spec: ModelSpec, args: argparse.Namespace):
        self.spec, self.args = spec, args
        self.model_id = args.model_id or spec.default_model_id
        self.fallback_ok = not args.no_cpu_fallback
        self.device = resolve_device(args.device, spec.gpu)
        self.fell_back = False
        self.model: Any = None
        warn_unsupported(spec, args)
        prepare_runtime(spec, args)
        self._load()

    def _load(self) -> None:
        while True:
            t0 = time.time()
            try:
                self.model = self.spec.load(self.model_id, self.device, self.args)
                log(f"loaded {self.model_id} on {self.device} in {time.time() - t0:.1f}s")
                return
            except Exception as e:  # noqa: BLE001 - classify before deciding to retry on CPU
                if self.device == "cpu" or not self.fallback_ok or not is_device_error(e):
                    raise
                self._drop_to_cpu(f"load failed: {type(e).__name__}: {e}")

    def _drop_to_cpu(self, why: str) -> None:
        log(f"GPU problem ({why}) -> falling back to CPU (slower)")
        self.model = None
        _free_gpu()
        self.device = "cpu"
        self.fell_back = True

    def transcribe(self, wav: np.ndarray) -> tuple[str, Optional[dict]]:
        try:
            return self.spec.infer(self.model, wav, self.device, self.args)
        except Exception as e:  # noqa: BLE001
            if self.device == "cpu" or not self.fallback_ok or not is_device_error(e):
                raise
            if "out of memory" in str(e).lower():  # transient OOM: flush and retry once on GPU
                _free_gpu()
                try:
                    return self.spec.infer(self.model, wav, self.device, self.args)
                except Exception as e2:  # noqa: BLE001
                    if not is_device_error(e2):
                        raise
                    e = e2
            self._drop_to_cpu(f"inference failed: {type(e).__name__}: {e}")
            self._load()  # reloads on CPU
            return self.spec.infer(self.model, wav, self.device, self.args)


# --------------------------------------------------------------------------- #
# Output (whisper.cpp-compatible, beside the recording)
# --------------------------------------------------------------------------- #
def srt_ts(ms: int) -> str:
    h, rem = divmod(int(ms), 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def is_up_to_date(args: argparse.Namespace, src: Path) -> bool:
    marker = layout.engine_merged(src, args.tag, "txt")
    return marker.is_file() and marker.stat().st_size > 0 and marker.stat().st_mtime >= src.stat().st_mtime


def whispercpp_json(tag: str, model_id: str, segs: list[tuple[int, int, str]],
                    language: Optional[str], meta: dict) -> dict:
    return {
        "model": {"type": tag, "id": model_id},
        "params": {"language": language or "auto"},
        "result": {"language": language or "auto"},
        "transcription": [
            {"timestamps": {"from": srt_ts(a), "to": srt_ts(b)},
             "offsets": {"from": a, "to": b}, "text": " " + t}
            for a, b, t in segs],
        "pipeline": meta,  # extra block (device, rtf, ...) - ignored by whisper.cpp readers
    }


def write_merged(out_dir: Path, stem: str, labelled: list[tuple[str, list[tuple[int, int, str]]]]) -> int:
    """Same merge as whisperCPPPipeline.sh: drop annotation-only segments, sort by (start, source order)."""
    items = []
    for order, (label, segs) in enumerate(labelled):
        for a, b, t in segs:
            text = " ".join(t.split())
            if text and not ANNOTATION.match(text):
                items.append((a, b, order, label, text))
    items.sort(key=lambda s: (s[0], s[2]))
    srt = "".join(f"{i}\n{srt_ts(a)} --> {srt_ts(b)}\n[{lab}] {t}\n\n"
                  for i, (a, b, _, lab, t) in enumerate(items, 1))
    txt = "".join(f"[{lab}] {t}\n" for _, _, _, lab, t in items)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_atomic(out_dir / f"{stem}.merged.srt", srt)
    _write_atomic(out_dir / f"{stem}.merged.txt", txt)  # marker last
    return len(items)


# --------------------------------------------------------------------------- #
# Per-file driver
# --------------------------------------------------------------------------- #
def transcribe_source(engine: Engine, args: argparse.Namespace, wav: np.ndarray,
                      label: str) -> tuple[list[tuple[int, int, str]], Optional[str], dict]:
    dur = len(wav) / SR
    bounds = segment_speech(wav, max_s=args.chunk_s, target_s=min(args.target_s, args.chunk_s),
                            silence_db=args.silence_db, min_gap_s=args.min_gap_s)
    speech_s = sum(b - a for a, b in bounds) / SR
    log(f"[{label}] {dur:.0f}s of audio, {speech_s:.0f}s speech in {len(bounds)} chunk(s)")
    segs: list[tuple[int, int, str]] = []
    langs: Counter = Counter()
    t0 = time.time()
    for i, (a, b) in enumerate(bounds, 1):
        text, info = engine.transcribe(wav[a:b])
        info = info or {}
        if info.get("language"):
            langs[info["language"]] += 1
        subs = info.get("segments")
        if subs:  # model supplied its own finer timestamps
            for s, e, t in subs:
                if t.strip():
                    segs.append((int((a / SR + s) * 1000), int((a / SR + e) * 1000), t.strip()))
        elif text.strip():
            segs.append((int(a / SR * 1000), int(b / SR * 1000), text.strip()))
        if i % 10 == 0 or i == len(bounds):
            log(f"[{label}] {i}/{len(bounds)} chunks ({engine.device})")
    proc = time.time() - t0
    meta = {"audio_s": round(dur, 2), "speech_s": round(speech_s, 2), "proc_s": round(proc, 2),
            "rtf": round(proc / dur, 4) if dur else None}
    return segs, (langs.most_common(1)[0][0] if langs else args.language), meta


def process_file(spec: ModelSpec, args: argparse.Namespace, engine: Engine, src: Path) -> None:
    out_dir = layout.engine_dir(src, args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = [("mic", args.mic_track, args.mic_label), ("nvda", args.nvda_track, args.nvda_label)]
    labelled = []
    for kind, track, label in plan:
        wav = load_source(src, kind, args)
        segs, lang, meta = transcribe_source(engine, args, wav, label)
        del wav
        meta.update({"source_file": src.name, "audio_stream": track, "label": label,
                     "device": engine.device, "fell_back_to_cpu": engine.fell_back})
        _write_atomic(layout.engine_json(src, args.tag, kind),
                      json.dumps(whispercpp_json(args.tag, engine.model_id, segs, lang, meta),
                                 ensure_ascii=False, indent=2))
        labelled.append((label, segs))
    n = write_merged(out_dir, src.stem, labelled)
    log(f"merged {n} segments -> {out_dir}/{src.stem}.merged.txt / .merged.srt")


def run(spec: ModelSpec, argv: Optional[list[str]] = None) -> None:
    args = build_parser(spec).parse_args(argv)
    if args.language is None:
        args.language = "en"  # every recording is English; --language auto opts out
    apply_dictionary(args, spec)
    configure_env(args)
    if args.mic_track == args.nvda_track or min(args.mic_track, args.nvda_track) < 0:
        sys.exit("--mic-track and --nvda-track must be different non-negative integers")

    files = layout.expand_inputs(args.inputs)
    engine: Optional[Engine] = None
    done, skipped, failed = 0, 0, []
    t_all = time.time()

    for src in files:
        if not args.force and is_up_to_date(args, src):
            log(f"skipping (already transcribed): {src.name}")
            skipped += 1
            continue
        t0 = time.time()
        log(f"transcribing: {src.name}")
        try:
            if args.force:
                preprocess.split_one(src, args.mic_track, args.nvda_track, force=True)
            if engine is None:
                engine = Engine(spec, args)
            process_file(spec, args, engine, src)
            t = int(time.time() - t0)
            log(f"finished {src.name} in {t // 60}m{t % 60:02d}s"
                f" ({engine.device}{', fell back from GPU' if engine.fell_back else ''})")
            done += 1
        except Exception as e:  # noqa: BLE001
            log(f"FAILED: {src.name}: {e}")
            failed.append(src.name)

    t = int(time.time() - t_all)
    log(f"done in {t // 60}m{t % 60:02d}s: {done} transcribed, {skipped} skipped, {len(failed)} failed")
    if failed:
        sys.exit(1)