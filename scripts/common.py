"""Shared plumbing for the 3-channel ASR scripts (qwen / nemotron / granite).

Each model script only defines a ModelSpec (how to load, how to transcribe one
chunk). Everything else lives here:

  * ffmpeg extraction of 3 mono 16 kHz streams (one 3-channel stream, or 3 tracks)
  * silence gating (so a quiet channel doesn't produce hallucinated text)
  * silence-aware chunking (cuts at the quietest moment, not mid-word)
  * AMD ROCm GPU first, automatic CPU fallback on load failure / HIP error / OOM
  * unified JSON + per-channel .txt + merged chronological .txt output
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

SR = 16000  # every model here wants 16 kHz mono


def log(*a: Any) -> None:
    print("[pipeline]", *a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Model spec
# --------------------------------------------------------------------------- #
@dataclass
class ModelSpec:
    key: str                 # short name used in filenames: "qwen", "nemotron", "granite"
    default_model_id: str
    default_chunk_s: float
    # load(model_id, device, args) -> any object ("device" is "cuda" or "cpu";
    # on ROCm builds of PyTorch the GPU is still called "cuda")
    load: Callable[[str, str, argparse.Namespace], Any]
    # infer(model, wav_float32_16k, device, args) -> (text, info_dict_or_None)
    infer: Callable[[Any, np.ndarray, str, argparse.Namespace], tuple[str, Optional[dict]]]
    extra_args: Optional[Callable[[argparse.ArgumentParser], None]] = None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser(spec: ModelSpec) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=f"3-channel transcription with {spec.default_model_id}")
    p.add_argument("input", type=Path, help="recording (wav/flac/mkv/mp4/... anything ffmpeg reads)")
    p.add_argument("--layout", choices=["channels", "tracks"], default="tracks",
                   help="channels: ONE audio stream with 3 channels (default). "
                        "tracks: THREE separate mono audio streams (e.g. OBS multitrack mkv).")
    p.add_argument("--n-channels", type=int, default=3)
    p.add_argument("--names", default="ch1,ch2,ch3",
                   help="comma-separated labels for the channels, e.g. host,guest,game")
    p.add_argument("--stream", type=int, default=0,
                   help="(layout=channels) which audio stream holds the 3 channels")
    p.add_argument("--outdir", type=Path, default=Path("out") / spec.key)
    p.add_argument("--model-id", default=None, help=f"override (default {spec.default_model_id})")
    p.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto",
                   help="auto/gpu try the AMD GPU first and fall back to CPU; cpu forces CPU")
    p.add_argument("--no-cpu-fallback", action="store_true",
                   help="raise instead of falling back to CPU when the GPU fails")
    p.add_argument("--gpu-index", type=int, default=None,
                   help="sets HIP_VISIBLE_DEVICES - use this to pick the discrete GPU over the iGPU")
    p.add_argument("--hsa-override", default=None, metavar="X.Y.Z",
                   help="sets HSA_OVERRIDE_GFX_VERSION (e.g. 11.0.0) for GPUs ROCm doesn't officially list")
    p.add_argument("--chunk-s", type=float, default=spec.default_chunk_s,
                   help="max seconds per chunk (cut at the quietest point near the limit)")
    p.add_argument("--silence-db", type=float, default=-50.0,
                   help="skip chunks quieter than this RMS level in dBFS")
    p.add_argument("--language", default=None, help="spoken language (meaning is model specific; see --help of each script)")
    p.add_argument("--max-new-tokens", type=int, default=None)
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


# --------------------------------------------------------------------------- #
# Audio
# --------------------------------------------------------------------------- #
def _probe_audio(path: Path) -> list[int]:
    """Channel count of each audio stream."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=channels",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {out.stderr.strip()}")
    return [int(x) for x in out.stdout.split() if x.strip().isdigit()]


def decode_channels(path: Path, layout: str, n: int, stream: int) -> list[np.ndarray]:
    streams = _probe_audio(path)
    if not streams:
        raise RuntimeError(f"no audio streams found in {path}")
    if layout == "channels":
        if stream >= len(streams) or streams[stream] < n:
            raise RuntimeError(
                f"--layout channels needs audio stream {stream} to have >= {n} channels; "
                f"file has streams with channels={streams}. Try --layout tracks if the "
                f"3 sources are separate tracks.")
    else:
        if len(streams) < n:
            raise RuntimeError(f"--layout tracks needs >= {n} audio streams; file has {len(streams)}")

    waves = []
    for i in range(n):
        if layout == "channels":
            cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", f"0:a:{stream}",
                   "-af", f"pan=mono|c0=c{i}", "-ar", str(SR), "-f", "f32le", "-"]
        else:
            cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", f"0:a:{i}",
                   "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on channel {i}: {r.stderr.decode(errors='replace')}")
        waves.append(np.frombuffer(r.stdout, dtype=np.float32).copy())
    return waves


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    return 20.0 * math.log10(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9)


def split_chunks(x: np.ndarray, max_s: float, search_s: float = 4.0) -> list[tuple[int, int]]:
    """Chunk boundaries (sample idx). Each cut lands on the quietest 20 ms frame
    in the last `search_s` seconds before the length limit."""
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


# --------------------------------------------------------------------------- #
# Device handling with CPU fallback
# --------------------------------------------------------------------------- #
def resolve_device(pref: str) -> str:
    if pref == "cpu":
        return "cpu"
    import torch
    if torch.cuda.is_available():  # ROCm/HIP builds also report through the cuda API
        hip = getattr(torch.version, "hip", None)
        log(f"GPU: {torch.cuda.get_device_name(0)} ({'ROCm/HIP ' + hip if hip else 'CUDA'})")
        return "cuda"
    log("no usable GPU found by PyTorch (is this a ROCm build? see README) - using CPU")
    return "cpu"


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class Engine:
    """Loads the model on the GPU if possible; any failure drops to CPU and stays there."""

    def __init__(self, spec: ModelSpec, args: argparse.Namespace):
        self.spec, self.args = spec, args
        self.model_id = args.model_id or spec.default_model_id
        self.fallback_ok = not args.no_cpu_fallback
        self.device = resolve_device(args.device)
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
            if "out of memory" in str(e).lower():  # transient OOM: flush and try once more on GPU
                _free_gpu()
                try:
                    return self.spec.infer(self.model, wav, self.device, self.args)
                except Exception as e2:  # noqa: BLE001
                    e = e2
            self._drop_to_cpu(f"inference failed: {type(e).__name__}: {e}")
            self._load()  # reloads on CPU
            return self.spec.infer(self.model, wav, self.device, self.args)


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def ts(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def write_outputs(spec: ModelSpec, args: argparse.Namespace, engine: Engine, result: dict) -> Path:
    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.input.stem}.{spec.key}"
    json_path = args.outdir / f"{stem}.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    merged = []
    for name, ch in result["channels"].items():
        (args.outdir / f"{stem}.{name}.txt").write_text(ch["text"] + "\n", encoding="utf-8")
        merged += [(s["start"], name, s["text"]) for s in ch["segments"]]
    merged.sort(key=lambda t: t[0])
    (args.outdir / f"{stem}.merged.txt").write_text(
        "\n".join(f"[{ts(s)}] {n}: {t}" for s, n, t in merged) + "\n", encoding="utf-8")
    return json_path


# --------------------------------------------------------------------------- #
# Main driver
# --------------------------------------------------------------------------- #
def run(spec: ModelSpec, argv: Optional[list[str]] = None) -> None:
    args = build_parser(spec).parse_args(argv)
    configure_env(args)

    names = [n.strip() for n in args.names.split(",")]
    if len(names) != args.n_channels:
        sys.exit(f"--names has {len(names)} entries but --n-channels is {args.n_channels}")

    log(f"decoding {args.input} ({args.layout}, {args.n_channels} channels)")
    waves = decode_channels(args.input, args.layout, args.n_channels, args.stream)

    engine = Engine(spec, args)
    result: dict = {
        "model": spec.key, "model_id": engine.model_id, "source": str(args.input),
        "layout": args.layout, "channels": {},
    }

    for name, wav in zip(names, waves):
        dur = len(wav) / SR
        segments, t0 = [], time.time()
        bounds = split_chunks(wav, args.chunk_s)
        log(f"[{name}] {dur:.1f}s audio, {len(bounds)} chunk(s), level {rms_db(wav):.1f} dBFS")
        for i, (a, b) in enumerate(bounds, 1):
            chunk = wav[a:b]
            if rms_db(chunk) < args.silence_db:
                continue
            text, info = engine.transcribe(chunk)
            text = (text or "").strip()
            if text:
                seg = {"start": round(a / SR, 2), "end": round(b / SR, 2), "text": text}
                if info:
                    seg.update(info)
                segments.append(seg)
            log(f"[{name}] chunk {i}/{len(bounds)} done ({engine.device})")
        proc = time.time() - t0
        result["channels"][name] = {
            "text": " ".join(s["text"] for s in segments),
            "segments": segments,
            "audio_s": round(dur, 2),
            "proc_s": round(proc, 2),
            "rtf": round(proc / dur, 4) if dur else None,
        }

    result["device"] = engine.device
    result["fell_back_to_cpu"] = engine.fell_back
    path = write_outputs(spec, args, engine, result)
    log(f"wrote {path} (+ per-channel and merged .txt) | final device: {engine.device}"
        f"{' (fell back)' if engine.fell_back else ''}")
