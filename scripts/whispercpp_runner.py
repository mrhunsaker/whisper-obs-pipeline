"""whisper.cpp stage, ported from the transcription loop of whisperCPPPipeline.sh.

Runs `whisper-cli` on <name>/audio/mic.wav and nvda.wav and writes the results into
<name>/whispercpp/ (<name>.mic.json, <name>.nvda.json, <name>.merged.srt, <name>.merged.txt),
the same files the shell script's --split-speakers mode makes, just in the engine sub folder.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import common
import layout

TAG = "whispercpp"


def log(*a) -> None:
    print("[whisper.cpp]", *a, file=sys.stderr, flush=True)


def find_vad_model(whisper_home: Path) -> Optional[Path]:
    cands = sorted((whisper_home / "models").glob("ggml-silero*.bin"))
    return cands[-1] if cands else None


def _cli_has_flag(cli: Path, flag: str) -> bool:
    r = subprocess.run([str(cli), "--help"], capture_output=True, text=True, errors="replace")
    return flag in (r.stdout + r.stderr)


def build_args(whisper_home: Path, model: str, language: str = "en", vad_model: Optional[Path] = None,
               no_gpu: bool = False, device: Optional[int] = None, threads: Optional[int] = None,
               beam_size: Optional[int] = None, prompt: str = "", temperature: Optional[float] = None,
               no_speech_threshold: Optional[float] = None, logprob_threshold: Optional[float] = None,
               compression_ratio_threshold: Optional[float] = None) -> tuple[Path, list[str]]:
    """The shared decoding options mapped onto whisper-cli's own flags:

        --temperature N                -> --temperature N (and --temperature-inc 0 when N is 0, so 0 really
                                          means deterministic: whisper.cpp otherwise retries hotter)
        --beam-size N                  -> --beam-size N
        --prompt TEXT                  -> --prompt TEXT
        --threads N                    -> --threads N
        --no-speech-threshold X        -> --no-speech-thold X
        --logprob-threshold X          -> --logprob-thold X
        --compression-ratio-threshold  -> --entropy-thold X
    """
    cli = whisper_home / "build" / "bin" / "whisper-cli"
    if not cli.is_file():
        raise RuntimeError(f"whisper-cli not found at {cli} (build whisper.cpp first)")
    model_path = Path(model).expanduser() if "/" in model else whisper_home / "models" / model
    if not model_path.is_file():
        short = model_path.name.removeprefix("ggml-").removesuffix(".bin")
        raise RuntimeError(f"model not found: {model_path}\n  download with: "
                           f"(cd {whisper_home} && ./models/download-ggml-model.sh {short})")
    args = ["--model", str(model_path), "--language", language]
    if no_gpu:
        args.append("--no-gpu")
    if threads:
        args += ["--threads", str(threads)]
    if beam_size:
        args += ["--beam-size", str(beam_size)]
    if temperature is not None:
        args += ["--temperature", str(temperature)]
        if temperature == 0:
            args += ["--temperature-inc", "0"]
    if no_speech_threshold is not None:
        args += ["--no-speech-thold", str(no_speech_threshold)]
    if logprob_threshold is not None:
        args += ["--logprob-thold", str(logprob_threshold)]
    if compression_ratio_threshold is not None:
        args += ["--entropy-thold", str(compression_ratio_threshold)]
    if vad_model:
        if not vad_model.is_file():
            raise RuntimeError(f"VAD model not found: {vad_model}")
        args += ["--vad", "--vad-model", str(vad_model)]
    if device is not None:
        if _cli_has_flag(cli, "--device"):
            args += ["--device", str(device)]
        else:
            log(f"this whisper-cli has no --device flag; ignoring --device {device}")
    if prompt:
        args += ["--prompt", prompt]
        if _cli_has_flag(cli, "--carry-initial-prompt"):
            args.append("--carry-initial-prompt")
    return cli, args


def read_segments(json_path: Path) -> list[tuple[int, int, str]]:
    data = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
    segs = []
    for seg in data.get("transcription", []):
        text = " ".join(seg.get("text", "").split())
        if text:
            off = seg["offsets"]
            segs.append((int(off["from"]), int(off["to"]), text))
    return segs


def is_up_to_date(src: Path) -> bool:
    marker = layout.engine_merged(src, TAG, "txt")
    return marker.is_file() and marker.stat().st_size > 0 and marker.stat().st_mtime >= src.stat().st_mtime


def transcribe_recording(src: Path, cli: Path, cli_args: list[str], mic_label: str, nvda_label: str,
                         force: bool = False, runner=subprocess.run) -> str:
    """Returns 'skipped' or 'transcribed'. The WAVs must already exist (preprocess step)."""
    if not force and is_up_to_date(src):
        return "skipped"
    out_dir = layout.engine_dir(src, TAG)
    out_dir.mkdir(parents=True, exist_ok=True)
    labelled = []
    t0 = time.time()
    for kind, label in (("mic", mic_label), ("nvda", nvda_label)):
        wav = layout.wav_path(src, kind)
        if not wav.is_file():
            raise RuntimeError(f"missing {wav} (run the preprocess step first)")
        prefix = out_dir / f"{src.stem}.{kind}"
        log(f"[{label}] {src.name}")
        r = runner([str(cli), *cli_args, "--output-json", "--file", str(wav), "--output-file", str(prefix)])
        if r.returncode != 0:
            raise RuntimeError(f"whisper-cli failed on {wav.name} (exit {r.returncode})")
        labelled.append((label, read_segments(Path(f"{prefix}.json"))))
    common.write_merged(out_dir, src.stem, labelled)
    log(f"finished {src.name} in {int(time.time() - t0)}s")
    return "transcribed"
