"""Shared plumbing for the model scripts (qwen / granite / whisper / parakeet).

Input   : OBS multitrack recordings (.mkv). Audio stream 0 is the playback MIX and is
          never decoded or transcribed. Stream 1 = mic, stream 2 = screen reader by
          default (same numbering as whisperCPPPipeline.sh --mic-track/--nvda-track).
Output  : written NEXT TO each recording, in the same shapes whisperCPPPipeline.sh
          --split-speakers produces, with the model key in the name so runs never
          overwrite each other or whisper.cpp's own files:

              <name>.<key>.mic.json     whisper.cpp "--output-json" layout
              <name>.<key>.nvda.json
              <name>.<key>.merged.srt   [LABEL] text, ordered by time
              <name>.<key>.merged.txt   (written last; also the "already done" marker)

Speed   : only speech regions are sent to the model (energy-based VAD), so silence is
          never transcribed (no hallucinated text, no wasted GPU time).
Device  : AMD GPU through a ROCm build of PyTorch first; on a load failure, HIP error
          or repeated out-of-memory it drops to CPU and carries on.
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

SR = 16000  # every model here wants 16 kHz mono
ANNOTATION = re.compile(r"^\s*[\[\(].*[\]\)]\s*$")  # "[BLANK_AUDIO]", "(music)", ...
KINDS = ("mic", "nvda")  # file-name tags, identical to the shell script


def log(*a: Any) -> None:
    print("[pipeline]", *a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Model spec
# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    key: str                  # "qwen", "granite", "whisper", "parakeet"
    default_model_id: str
    default_chunk_s: float    # hard per-call limit of the model
    load: Callable[[str, str, argparse.Namespace], Any]
    # infer(model, wav_f32_16k, device, args) -> (text, info)
    #   info may contain: "language": str, "segments": [(start_s, end_s, text), ...]
    #   (segment times relative to the chunk) when the model gives its own timestamps
    infer: Callable[[Any, np.ndarray, str, argparse.Namespace], tuple[str, Optional[dict]]]
    extra_args: Optional[Callable[[argparse.ArgumentParser], None]] = None
    gpu: bool = True          # False: model runs without PyTorch (e.g. ONNX) -> always CPU


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser(spec: ModelSpec) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=f"Transcribe OBS multitrack recordings with {spec.default_model_id}")
    p.add_argument("inputs", nargs="+", type=Path,
                   help=".mkv file(s) and/or folder(s) containing them (folders are not searched recursively)")
    p.add_argument("--mic-track", type=int, default=1,
                   help="0-based audio stream of the microphone (default 1; stream 0 = OBS mix is skipped)")
    p.add_argument("--nvda-track", type=int, default=2,
                   help="0-based audio stream of the screen reader / desktop audio (default 2)")
    p.add_argument("--mic-label", default="MRH")
    p.add_argument("--nvda-label", default="NVDA")
    p.add_argument("--force", action="store_true", help="re-transcribe even if output already exists")
    p.add_argument("--no-reuse-wavs", action="store_true",
                   help="always decode from the .mkv instead of reusing <name>.mic.wav/.nvda.wav "
                        "left by whisperCPPPipeline.sh")
    p.add_argument("--model-id", default=None, help=f"override (default {spec.default_model_id})")
    p.add_argument("--language", default=None,
                   help="spoken language (format is model specific; see the script's docstring)")
    p.add_argument("--max-new-tokens", type=int, default=None)

    g = p.add_argument_group("device")
    g.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto",
                   help="auto/gpu: AMD GPU first, CPU fallback; cpu: force CPU")
    g.add_argument("--no-cpu-fallback", action="store_true",
                   help="raise instead of falling back to CPU when the GPU fails")
    g.add_argument("--gpu-index", type=int, default=None,
                   help="sets HIP_VISIBLE_DEVICES; use it to pick the discrete GPU over the iGPU")
    g.add_argument("--hsa-override", default=None, metavar="X.Y.Z",
                   help="sets HSA_OVERRIDE_GFX_VERSION (e.g. 11.0.0) for GPUs ROCm doesn't officially list")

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


def configure_env(args: argparse.Namespace) -> None:
    """Must run BEFORE torch is imported."""
    if args.gpu_index is not None:
        os.environ["HIP_VISIBLE_DEVICES"] = str(args.gpu_index)
    if args.hsa_override:
        os.environ["HSA_OVERRIDE_GFX_VERSION"] = args.hsa_override
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def expand_inputs(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files += sorted(q for q in p.iterdir() if q.is_file() and q.suffix.lower() == ".mkv")
        elif p.is_file():
            files.append(p)
        else:
            sys.exit(f"not found: {p}")
    if not files:
        sys.exit("no .mkv files found in the given inputs")
    return files


# --------------------------------------------------------------------------- #
# Audio in
# --------------------------------------------------------------------------- #
def decode_track(path: Path, track: int) -> np.ndarray:
    """Decode ONE audio stream to 16 kHz mono float32. Other streams and the video
    are not mapped, so ffmpeg never decodes them."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn",
           "-map", f"0:a:{track}", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        err = "\n".join(l for l in r.stderr.decode(errors="replace").splitlines()
                        if not re.search(r"libopenh264|Unable to create decoder|Last message repeated", l))
        raise RuntimeError(
            f"cannot decode audio stream {track} of {path.name}. OBS 'mix plus split' files have "
            f"3 audio streams (0 = mix, 1 = mic, 2 = screen reader); check --mic-track/--nvda-track.\n{err}")
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def _read_wav(path: Path) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        raise RuntimeError(f"{path.name} is {sr} Hz, expected {SR}")
    return x


def load_source(src: Path, kind: str, track: int, args: argparse.Namespace) -> np.ndarray:
    """Prefer the WAVs whisperCPPPipeline.sh already made (identical samples for every
    model, no second decode); otherwise decode the track straight from the .mkv."""
    base = src.with_suffix("")
    wav = Path(f"{base}.{kind}.wav")
    marker = Path(f"{base}.split-tracks")
    if (not args.no_reuse_wavs and wav.is_file() and marker.is_file()
            and wav.stat().st_mtime >= src.stat().st_mtime
            and marker.read_text().strip() == f"mic={args.mic_track} nvda={args.nvda_track}"):
        log(f"reusing {wav.name}")
        return _read_wav(wav)
    return decode_track(src, track)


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
    if not hip:
        log(f"WARNING: torch {torch.__version__} is NOT a ROCm build (torch.version.hip is None). "
            f"uv probably resolved torch from PyPI instead of the pytorch-rocm index - "
            f"run `uv run scripts/check_rocm.py`.")
    if torch.cuda.is_available():  # ROCm/HIP builds are exposed through the cuda API
        log(f"GPU: {torch.cuda.get_device_name(0)} ({'ROCm/HIP ' + hip if hip else 'CUDA'})")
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


class Engine:
    """Loads the model on the GPU if possible; any failure drops to CPU and stays there."""

    def __init__(self, spec: ModelSpec, args: argparse.Namespace):
        self.spec, self.args = spec, args
        self.model_id = args.model_id or spec.default_model_id
        self.fallback_ok = not args.no_cpu_fallback
        self.device = resolve_device(args.device, spec.gpu)
        self.fell_back = False
        self.model: Any = None
        self._load()

    def _load(self) -> None:
        while True:
            t0 = time.time()
            try:
                self.model = self.spec.load(self.model_id, self.device, self.args)
                log(f"loaded {self.model_id} on {self.device} in {time.time() - t0:.1f}s")
                return
            except Exception as e:  # noqa: BLE001 - HIP/ROCm errors come in many shapes
                if self.device == "cpu" or not self.fallback_ok:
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
            if self.device == "cpu" or not self.fallback_ok:
                raise
            if "out of memory" in str(e).lower():  # transient OOM: flush and retry once on GPU
                _free_gpu()
                try:
                    return self.spec.infer(self.model, wav, self.device, self.args)
                except Exception as e2:  # noqa: BLE001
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


def output_prefix(spec: ModelSpec, src: Path) -> Path:
    return src.parent / f"{src.stem}.{spec.key}"


def is_up_to_date(spec: ModelSpec, src: Path) -> bool:
    marker = Path(f"{output_prefix(spec, src)}.merged.txt")
    return marker.is_file() and marker.stat().st_size > 0 and marker.stat().st_mtime >= src.stat().st_mtime


def whispercpp_json(spec: ModelSpec, model_id: str, segs: list[tuple[int, int, str]],
                    language: Optional[str], meta: dict) -> dict:
    return {
        "model": {"type": spec.key, "id": model_id},
        "params": {"language": language or "auto"},
        "result": {"language": language or "auto"},
        "transcription": [
            {"timestamps": {"from": srt_ts(a), "to": srt_ts(b)},
             "offsets": {"from": a, "to": b}, "text": " " + t}
            for a, b, t in segs],
        "pipeline": meta,  # extra block (device, rtf, ...) - ignored by whisper.cpp readers
    }


def write_merged(prefix: Path, labelled: list[tuple[str, list[tuple[int, int, str]]]]) -> int:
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
    _write_atomic(Path(f"{prefix}.merged.srt"), srt)
    _write_atomic(Path(f"{prefix}.merged.txt"), txt)  # marker last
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
    prefix = output_prefix(spec, src)
    plan = [("mic", args.mic_track, args.mic_label), ("nvda", args.nvda_track, args.nvda_label)]
    labelled = []
    for kind, track, label in plan:
        wav = load_source(src, kind, track, args)
        segs, lang, meta = transcribe_source(engine, args, wav, label)
        del wav
        meta.update({"source_file": src.name, "audio_stream": track, "label": label,
                     "device": engine.device, "fell_back_to_cpu": engine.fell_back})
        _write_atomic(Path(f"{prefix}.{kind}.json"),
                      json.dumps(whispercpp_json(spec, engine.model_id, segs, lang, meta),
                                 ensure_ascii=False, indent=2))
        labelled.append((label, segs))
    n = write_merged(prefix, labelled)
    log(f"merged {n} segments -> {prefix.name}.merged.txt / .merged.srt")


def run(spec: ModelSpec, argv: Optional[list[str]] = None) -> None:
    args = build_parser(spec).parse_args(argv)
    configure_env(args)
    if args.mic_track == args.nvda_track or min(args.mic_track, args.nvda_track) < 0:
        sys.exit("--mic-track and --nvda-track must be different non-negative integers")

    files = expand_inputs(args.inputs)
    engine: Optional[Engine] = None
    done, skipped, failed = 0, 0, []
    t_all = time.time()

    for src in files:
        if not args.force and is_up_to_date(spec, src):
            log(f"skipping (already transcribed): {src.name}")
            skipped += 1
            continue
        t0 = time.time()
        log(f"transcribing: {src.name}")
        try:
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
