"""Where everything lives. One recording `<dir>/<name>.mkv` gets:

    <dir>/<name>.mkv                      the recording (untouched)
    <dir>/<name>.mp4                      playback remux (optional, like whisperCPPPipeline.sh)
    <dir>/<name>.final.txt / .final.srt   the fused final transcript   <- the deliverable
    <dir>/<name>/                         everything else for this recording:
        audio/mic.wav, audio/nvda.wav     16 kHz mono WAVs split from the tracks (+ split-tracks marker)
        <engine>/<name>.mic.json          one sub folder per engine, whisper.cpp-style outputs
        <engine>/<name>.nvda.json
        <engine>/<name>.merged.srt / .merged.txt
        final/<name>.mic.json, ...        the fused result per track + decisions.json (audit trail)
        compare.md / compare.json         engine comparison
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

# Same list as whisperCPPPipeline.sh's list_media.
MEDIA_EXTS = (".mp4", ".mkv", ".mov", ".webm", ".m4a", ".mp3", ".aac", ".flac", ".ogg", ".opus")
KINDS = ("mic", "nvda")


def list_media(folder: Path) -> list[Path]:
    """Media files directly inside `folder`. A same-named .mp4 next to an .mkv is that
    file's playback remux, so it is skipped (as in the shell script)."""
    out = []
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in MEDIA_EXTS:
            continue
        if p.suffix.lower() == ".mp4" and p.with_suffix(".mkv").exists():
            continue
        out.append(p)
    return out


def expand_inputs(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        if p.is_dir():
            files += list_media(p)
        elif p.is_file():
            files.append(p)
        else:
            raise SystemExit(f"not found: {p}")
    if not files:
        raise SystemExit("no media files found in the given inputs")
    return files


def rec_dir(src: Path) -> Path:
    return src.parent / src.stem


def audio_dir(src: Path) -> Path:
    return rec_dir(src) / "audio"


def wav_path(src: Path, kind: str) -> Path:
    return audio_dir(src) / f"{kind}.wav"


def marker_path(src: Path) -> Path:
    return audio_dir(src) / "split-tracks"


def engine_dir(src: Path, tag: str) -> Path:
    return rec_dir(src) / tag


def engine_json(src: Path, tag: str, kind: str) -> Path:
    return engine_dir(src, tag) / f"{src.stem}.{kind}.json"


def engine_merged(src: Path, tag: str, ext: str) -> Path:
    return engine_dir(src, tag) / f"{src.stem}.merged.{ext}"


def final_txt(src: Path) -> Path:
    return src.parent / f"{src.stem}.final.txt"


def final_srt(src: Path) -> Path:
    return src.parent / f"{src.stem}.final.srt"


def find_engine_json(src: Path, tag: str, kind: str) -> Optional[Path]:
    p = engine_json(src, tag, kind)
    if p.is_file():
        return p
    if tag == "whispercpp":  # older runs of whisperCPPPipeline.sh wrote beside the recording
        legacy = src.parent / f"{src.stem}.{kind}.json"
        if legacy.is_file():
            return legacy
    return None
