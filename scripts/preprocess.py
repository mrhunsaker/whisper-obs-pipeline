"""Media preprocessing: a Python port of the conversion steps in whisperCPPPipeline.sh.

  * split_one()  = convert_split_one: <name>.<ext> -> <name>/audio/mic.wav + nvda.wav
                   (16 kHz mono PCM). OBS multitrack files use separate audio streams
                   (0 = mix, 1 = mic, 2 = screen reader by default); only the two requested
                   streams are mapped, so the mix is never decoded. A single stereo stream is
                   split by channel instead, as in the shell script.
  * remux_one()    = remux_one: <name>.mkv -> <name>.mp4 without re-encoding, all tracks kept.

Both skip work that is already up to date (same checks as the shell script) unless force=True.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import layout

_NOISE = re.compile(r"libopenh264|Unable to create decoder|Last message repeated")


def log(*a) -> None:
    print("[preprocess]", *a, file=sys.stderr, flush=True)


def _ff(args: list[str]) -> tuple[bool, str]:
    r = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *args],
                       capture_output=True, text=True, errors="replace")
    err = "\n".join(l for l in r.stderr.splitlines() if not _NOISE.search(l))
    return r.returncode == 0, err


def count_audio_streams(src: Path, limit: int = 16) -> int:
    """ffmpeg only (ffprobe can fail on files whose video decoder is missing): a stream
    'exists' if mapping it works."""
    k = 0
    while k < limit:
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "quiet", "-i", str(src), "-map", f"0:a:{k}",
                            "-t", "0.05", "-f", "null", "-"], capture_output=True)
        if r.returncode != 0:
            break
        k += 1
    return k


def _newer(a: Path, b: Path) -> bool:
    return a.is_file() and a.stat().st_size > 0 and a.stat().st_mtime >= b.stat().st_mtime


def split_up_to_date(src: Path, mic_track: int, nvda_track: int) -> bool:
    marker = layout.marker_path(src)
    return (_newer(layout.wav_path(src, "mic"), src) and _newer(layout.wav_path(src, "nvda"), src)
            and marker.is_file() and marker.read_text().strip() == f"mic={mic_track} nvda={nvda_track}")


def split_one(src: Path, mic_track: int = 1, nvda_track: int = 2, force: bool = False) -> str:
    """Returns 'skipped' or 'converted'; raises RuntimeError on failure."""
    if not force and split_up_to_date(src, mic_track, nvda_track):
        return "skipped"

    n = count_audio_streams(src)
    adir = layout.audio_dir(src)
    adir.mkdir(parents=True, exist_ok=True)
    mic, nv = layout.wav_path(src, "mic"), layout.wav_path(src, "nvda")
    mic_part, nv_part = Path(f"{mic}.part"), Path(f"{nv}.part")
    pcm = ["-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav"]

    if n >= 2:
        if mic_track >= n or nvda_track >= n:
            raise RuntimeError(f"{src.name} has {n} audio streams; track index out of range "
                               f"(mic={mic_track}, nvda={nvda_track})")
        log(f"splitting {src.name} ({n} audio streams: mic=a:{mic_track}, nvda=a:{nvda_track})")
        maps = ["-vn", "-map", f"0:a:{mic_track}", "-ac", "1", *pcm, str(mic_part),
                "-vn", "-map", f"0:a:{nvda_track}", "-ac", "1", *pcm, str(nv_part)]
    elif n == 1:
        # pan silently yields junk for a missing channel, so check for mono first.
        r = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(src)],
                           capture_output=True, text=True, errors="replace")
        layout_line = next((l for l in r.stderr.splitlines() if re.search(r"Stream #0:\d+.*Audio:", l)), "")
        if "mono" in layout_line or "1 channels" in layout_line or mic_track > 1 or nvda_track > 1:
            raise RuntimeError(f"{src.name} has a single mono audio stream (or an invalid channel); cannot split")
        log(f"splitting {src.name} (1 audio stream: mic=channel {mic_track}, nvda=channel {nvda_track})")
        maps = ["-vn", "-map", "0:a:0", "-af", f"pan=mono|c0=c{mic_track}", *pcm, str(mic_part),
                "-vn", "-map", "0:a:0", "-af", f"pan=mono|c0=c{nvda_track}", *pcm, str(nv_part)]
    else:
        raise RuntimeError(f"ffmpeg found no audio stream in {src.name}")

    ok, err = _ff(["-i", str(src), *maps])
    if not ok:
        mic_part.unlink(missing_ok=True)
        nv_part.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed on {src.name}: {err}")
    os.replace(mic_part, mic)
    os.replace(nv_part, nv)
    layout.marker_path(src).write_text(f"mic={mic_track} nvda={nvda_track}\n")
    return "converted"


def remux_one(src: Path, force: bool = False) -> str:
    """<name>.mkv -> <name>.mp4 (no re-encode; every video and audio track kept)."""
    dst = src.with_suffix(".mp4")
    if not force and _newer(dst, src):
        return "skipped"
    tmp = Path(f"{dst}.part")
    ok, err = _ff(["-i", str(src), "-map", "0:v?", "-map", "0:a?", "-c", "copy",
                   "-movflags", "+faststart", "-f", "mp4", str(tmp)])
    note = "converted"
    if not ok:  # an audio codec that cannot live in MP4 (e.g. PCM): re-encode audio only
        ok, err = _ff(["-i", str(src), "-map", "0:v?", "-map", "0:a?", "-c:v", "copy", "-c:a", "aac",
                       "-b:a", "192k", "-movflags", "+faststart", "-f", "mp4", str(tmp)])
        note = "converted (audio re-encoded to AAC)"
    if not ok:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"MP4 remux failed for {src.name}: {err}")
    os.replace(tmp, dst)
    return note


def preprocess_folder(files: list[Path], mic_track: int = 1, nvda_track: int = 2, force: bool = False,
                      to_mp4: bool = True, jobs: int = 4, dry_run: bool = False,
                      report: Optional[Callable[[str], None]] = None) -> dict:
    """Split every file into mic/nvda WAVs (parallel), then remux .mkv -> .mp4.
    Returns {"split": {...}, "remux": {...}, "failed": [...]}."""
    report = report or log
    res: dict = {"split": {}, "remux": {}, "failed": []}

    if dry_run:
        for f in files:
            state = "up to date" if (not force and split_up_to_date(f, mic_track, nvda_track)) else "would split"
            report(f"{f.name}: {state} -> {layout.audio_dir(f)}")
            if to_mp4 and f.suffix.lower() == ".mkv":
                report(f"{f.name}: would remux to {f.with_suffix('.mp4').name}"
                       if force or not _newer(f.with_suffix(".mp4"), f) else f"{f.name}: mp4 up to date")
        return res

    def _split(f: Path):
        try:
            return f, split_one(f, mic_track, nvda_track, force), None
        except Exception as e:  # noqa: BLE001
            return f, None, str(e)

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        for f, status, err in ex.map(_split, files):
            if err:
                report(f"FAILED split: {f.name}: {err}")
                res["failed"].append(f.name)
            else:
                res["split"][f.name] = status
                report(f"{f.name}: split {status}")

    if to_mp4:
        mkvs = [f for f in files if f.suffix.lower() == ".mkv"]

        def _remux(f: Path):
            try:
                return f, remux_one(f, force), None
            except Exception as e:  # noqa: BLE001
                return f, None, str(e)

        with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            for f, status, err in ex.map(_remux, mkvs):
                if err:
                    report(f"FAILED remux: {f.name}: {err}")
                    res["failed"].append(f.name)
                else:
                    res["remux"][f.name] = status
                    report(f"{f.name}: mp4 {status}")
    return res
