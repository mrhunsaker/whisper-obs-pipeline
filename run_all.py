#!/usr/bin/env python3
"""run_all.py - the whole pipeline for a folder of recordings, in one command.

    uv run translate ~/Videos/recordings

("translate" is the command defined in pyproject.toml; "transcribe" is an alias, and
 `uv run run_all.py ...` or `python run_all.py ...` work too.)

For every recording in the folder (mkv mp4 mov webm m4a mp3 aac flac ogg opus):

  1. preprocess   split the audio tracks into <name>/audio/mic.wav + nvda.wav (16 kHz mono) and
                  remux .mkv -> .mp4 for playback. OBS
                  multitrack: stream 0 = playback mix (never decoded), 1 = mic, 2 = screen reader.
  2. transcribe   every engine, one process at a time (frees the GPU between models), each into
                  its own sub folder <name>/<engine>/ : whisper, granite, granite41, parakeet,
                  kyutai, nemotron, qwen (seven default engines; optional Distil-Whisper, Qwen3-ASR 0.6B, Moonshine and SenseVoice).
  3. compare      <name>/compare.md - WER (if you supply a reference) or agreement between engines.
  4. fuse         an agreement vote across all engines, with a small Granite model (default; Qwen
                  with --judge qwen) deciding only the contested spots -> <name>.final.txt / .final.srt beside the recording.

Configuration: a repo-root .env file (KEY=VALUE lines, '#' comments) is loaded before the
arguments are parsed and supplies defaults for any option via WOP_<OPTION> (underscored,
upper case): WOP_DEVICE, WOP_LANGUAGE, WOP_ENGINES, WOP_SKIP_ENGINES, WOP_PROMPT, WOP_JUDGE,
WOP_TARGET_S, WOP_JOBS, WOP_MIN_CONF, ... Flags given on the command line
still win. Command-line flags always override .env.

Vocabulary: a repo-root .dictionary file (one term per line, '#' comments) is used as the
--prompt vocabulary hint for engines that support one (whisper, distil, qwen and granite). Parakeet, Kyutai, Nemotron, Moonshine and SenseVoice skip vocabulary hints.
Override with --prompt; point elsewhere with --dictionary.

Finished work is skipped on re-runs (use --force to redo). One engine failing never stops the rest.

Examples
    uv run translate ~/Videos/recordings --engines sensevoice,granite41,parakeet       # subset
    uv run translate ~/Videos/recordings --steps preprocess                      # only split audio
    uv run translate ~/Videos/recordings --steps fuse --judge qwen               # re-fuse with another judge
    uv run translate ~/Videos/recordings --dry-run                               # show the plan
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import common  # noqa: E402
import engines as engine_registry  # noqa: E402
import layout  # noqa: E402
import preprocess  # noqa: E402

STEPS = ("preprocess", "transcribe", "compare", "fuse")


ANSI_BLUE = "\033[34m"
ANSI_YELLOW = "\033[33m"
ANSI_GREEN = "\033[32m"
ANSI_RED = "\033[31m"
ANSI_RESET = "\033[0m"


def colorize(value: str, color: str, *, enabled: bool | None = None) -> str:
    """Apply terminal color when stdout is interactive (or explicitly requested)."""
    if enabled is None:
        enabled = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    return f"{color}{value}{ANSI_RESET}" if enabled else value


def log(*a) -> None:
    print("[run_all]", *a, flush=True)


def step_banner(number: int, name: str, description: str) -> None:
    """Print a consistent, easy-to-scan banner before a major pipeline step."""
    width = 88
    use_color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    log()
    log(colorize("=" * width, ANSI_BLUE, enabled=use_color))
    log(colorize(f"STEP {number}/4 | {name.upper()}", ANSI_BLUE, enabled=use_color))
    log(colorize(description, ANSI_BLUE, enabled=use_color))
    log(colorize("=" * width, ANSI_BLUE, enabled=use_color))


def load_env(path: Path = ROOT / ".env") -> None:
    """Load KEY=VALUE lines from .env into os.environ (existing environment wins).

    Loaded before parsing so WOP_* option defaults are available to argparse."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip())


def apply_env_defaults(p: argparse.ArgumentParser, prefix: str = "WOP_") -> None:
    """Let any option be defaulted from an environment variable WOP_<DEST>.

    WOP_ENGINES, WOP_DEVICE, WOP_LANGUAGE, WOP_PROMPT, WOP_JUDGE, WOP_TARGET_S, WOP_JOBS,
    WOP_MIN_CONF, WOP_FORCE=1, ... Values are coerced with the option's
    own type; store-true flags accept 1/true/yes/on. Command-line flags still override."""
    for act in p._actions:
        if act.dest in ("help",):
            continue
        raw = os.environ.get(prefix + act.dest.upper())
        if raw is None or raw == "":
            continue
        try:
            if getattr(act, "nargs", None) == 0:  # store_true / store_false
                if raw.strip().lower() in ("1", "true", "yes", "on"):
                    act.default = act.const
            elif act.type is not None:
                act.default = act.type(raw)
            else:
                act.default = raw
        except (ValueError, TypeError):
            log(f"ignoring {prefix}{act.dest.upper()}={raw!r}: not a valid value for --{act.dest.replace('_', '-')}") 


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="translate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", nargs="?", type=Path, default=Path("."),
                   help="folder with the recordings (not searched recursively; default: current folder)")
    p.add_argument("--steps", default=",".join(STEPS), help=f"comma-separated subset of: {', '.join(STEPS)}")
    p.add_argument("--engines", default="default",
                   help=f"default runs the core engines; all also includes optional engines; "
                        f"or provide a comma-separated subset of: {', '.join(engine_registry.ALL_TAGS)}")
    p.add_argument("--skip-engines", default="", help="engines to leave out")
    p.add_argument("--force", action="store_true", help="redo everything even if up to date")
    p.add_argument("--dry-run", action="store_true", help="print what would run, run nothing")
    p.add_argument("--download-models", action="store_true",
                   help="download/cache the selected ASR models and fusion judge, then exit")
    p.add_argument("--offline", action="store_true",
                   help="disable model downloads and require all selected model files to be cached")
    p.add_argument("--model-cache", type=Path, default=None,
                   help="Hugging Face cache root (sets HF_HOME; reusable across projects)")
    p.add_argument("--stop-on-error", action="store_true", help="stop at the first failing engine")
    p.add_argument("--min-battery", type=int, default=None, metavar="PERCENT",
                   help="do not start another ASR engine when battery is below this percentage (0-100; disabled by default)")

    g = p.add_argument_group("recording layout (OBS multitrack: 0 = mix, 1 = mic, 2 = screen reader)")
    g.add_argument("--mic-track", type=int, default=1)
    g.add_argument("--nvda-track", type=int, default=2)
    g.add_argument("--mic-label", default="MRH")
    g.add_argument("--nvda-label", default="NVDA")
    g.add_argument("--no-mp4", action="store_true", help="do not remux .mkv to .mp4")
    g.add_argument("--target-s", type=float, default=None,
                   help="chunk length in seconds for the Python engines (default 15): smaller = finer "
                        "[MRH]/[NVDA] interleaving, larger = more context per model call")
    g.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 2), help="parallel ffmpeg jobs")

    g = p.add_argument_group("GPU (applies to every PyTorch engine and the fusion LLM)")
    g.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto",
                   help="auto/gpu: use an available CUDA or ROCm GPU, with CPU fallback; cpu: force CPU")
    g.add_argument("--gpu-index", type=int, default=None, help="select a GPU by index (CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES)")
    g.add_argument("--hsa-override", default=None, metavar="X.Y.Z", help="ROCm on Linux only: HSA_OVERRIDE_GFX_VERSION, e.g. 11.0.0")
    g.add_argument("--no-cpu-fallback", action="store_true")

    common.add_decoding_args(p)
    p.set_defaults(language="en")

    g = p.add_argument_group("fusion")
    g.add_argument("--judge", default="granite",
                   help="LLM decision maker: granite (Granite 4.0 micro, default), qwen (Qwen3-1.7B), "
                        "qwen-4b, or any Hugging Face causal-LM id")
    g.add_argument("--no-llm", action="store_true", help="fuse by majority/priority only")
    g.add_argument("--judge-all", action="store_true", help="let the LLM review every disagreement, not just ties")
    g.add_argument("--min-conf", type=float, default=0.5)

    apply_env_defaults(p)  # last: env defaults may override the argparse defaults above
    return p


def device_flags(a) -> list[str]:
    f = ["--device", a.device]
    if a.gpu_index is not None:
        f += ["--gpu-index", str(a.gpu_index)]
    if a.hsa_override:
        f += ["--hsa-override", a.hsa_override]
    if a.no_cpu_fallback:
        f.append("--no-cpu-fallback")
    return f


def decode_flags(a, *, supports_prompt: bool = True) -> list[str]:
    """The shared decoding options the user set, limited to options the engine accepts."""
    flags: list[str] = []
    for dest, flag in common.SHARED_OPTIONS.items():
        if dest == "prompt" and not supports_prompt:
            continue
        value = getattr(a, dest, None)
        if value is not None:
            flags += [flag, str(value)]
    return flags


def python_engine_cmd(defn, a) -> list[str]:
    cmd = [sys.executable, str(SCRIPTS / defn.script), str(a.folder), "--tag", defn.tag,
           "--mic-track", str(a.mic_track), "--nvda-track", str(a.nvda_track),
           "--mic-label", a.mic_label, "--nvda-label", a.nvda_label, *defn.args, *device_flags(a),
           *decode_flags(a, supports_prompt=defn.supports_prompt)]
    if a.target_s is not None:
        cmd += ["--target-s", str(a.target_s)]
    if a.offline:
        cmd.append("--offline")
    if a.model_cache:
        cmd += ["--model-cache", str(a.model_cache.expanduser().resolve())]
    if a.force:
        cmd.append("--force")
    return cmd


def format_command(cmd: list[str]) -> str:
    """Keep long vocabulary dictionaries from overwhelming the terminal log."""
    shown = []
    i = 0
    while i < len(cmd):
        value = cmd[i]
        if value == "--prompt" and i + 1 < len(cmd):
            prompt = cmd[i + 1]
            shown.extend((value, f"<dictionary omitted: {len(prompt)} characters>"))
            i += 2
            continue
        shown.append(value)
        i += 1
    return " ".join(f'"{c}"' if " " in c else c for c in shown)


def run_cmd(cmd: list[str], dry: bool) -> int:
    log("$ " + format_command(cmd))
    if dry:
        return 0
    return subprocess.run(cmd).returncode


def step_preprocess(a, files) -> list[str]:
    step_banner(1, "PREPROCESS", "Extract microphone and screen-reader audio tracks; normalize them for transcription and optionally remux MKV to MP4.")
    res = preprocess.preprocess_folder(files, a.mic_track, a.nvda_track, a.force, not a.no_mp4,
                                       a.jobs, a.dry_run, report=log)
    return res["failed"]


def get_battery_percent() -> int:
    """Return a conservative battery percentage, or raise if the OS cannot report it."""
    system = platform.system()
    if system == "Linux":
        capacities = []
        for battery in Path("/sys/class/power_supply").glob("BAT*"):
            try:
                capacities.append(int((battery / "capacity").read_text().strip()))
            except (OSError, ValueError):
                continue
        if capacities:
            return min(capacities)
    elif system == "Windows":
        import ctypes

        class SYSTEM_POWER_STATUS(ctypes.Structure):
            _fields_ = [
                ("ACLineStatus", ctypes.c_byte),
                ("BatteryFlag", ctypes.c_byte),
                ("BatteryLifePercent", ctypes.c_byte),
                ("SystemStatusFlag", ctypes.c_byte),
                ("BatteryLifeTime", ctypes.c_ulong),
                ("BatteryFullLifeTime", ctypes.c_ulong),
            ]

        status = SYSTEM_POWER_STATUS()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            if status.BatteryLifePercent != 255:
                return int(status.BatteryLifePercent)
    elif system == "Darwin":
        try:
            result = subprocess.run(
                ["pmset", "-g", "batt"], check=True, capture_output=True, text=True, timeout=5
            )
            match = re.search(r"(?m)^.*?([0-9]{1,3})%;", result.stdout)
            if match:
                return int(match.group(1))
        except (OSError, subprocess.SubprocessError):
            pass
    raise RuntimeError(f"battery percentage is unavailable on {system}")


def battery_allows_next(threshold: int | None) -> bool:
    """Check the battery immediately before launching the next engine subprocess."""
    if threshold is None:
        return True
    try:
        percent = get_battery_percent()
    except RuntimeError as exc:
        log(f"BATTERY GUARD | cannot verify battery level ({exc}); stopping before next engine")
        return False
    log(f"BATTERY GUARD | {percent}% remaining (minimum: {threshold}%)")
    if percent < threshold:
        log(f"BATTERY GUARD | below {threshold}%; not starting another engine")
        return False
    return True


def step_transcribe(a, files, tags, health=None) -> list[str]:
    step_banner(2, "TRANSCRIBE", f"Run the selected speech-recognition engines one at a time and save each engine's transcript separately. Engines: {', '.join(tags)}.")
    failed = []
    for index, tag in enumerate(tags, 1):
        if not battery_allows_next(a.min_battery):
            failed.append("battery_guard")
            break
        defn = engine_registry.ENGINES[tag]
        width = 88
        use_color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        log(colorize("=" * width, ANSI_YELLOW, enabled=use_color))
        log(colorize(f"ENGINE {index}/{len(tags)} | {tag.upper()} | {defn.note}",
                     ANSI_YELLOW, enabled=use_color))
        log(colorize("=" * width, ANSI_YELLOW, enabled=use_color))
        t0 = time.time()
        exit_code = 1
        try:
            exit_code = run_cmd(python_engine_cmd(defn, a), a.dry_run)
            ok = exit_code == 0
        except Exception as e:  # noqa: BLE001
            log(f"{tag}: FAILED: {e}")
            ok = False
        elapsed = int(time.time() - t0)
        if health is not None:
            health[tag] = {"exit_code": exit_code, "dry_run": a.dry_run}
        if not ok:
            failed.append(tag)
            log(f"ENGINE RESULT | {tag} | FAILED | {elapsed}s | continuing with remaining engines")
        else:
            log(f"ENGINE RESULT | {tag} | OK | {elapsed}s")
        log("-" * width)
        if not ok and a.stop_on_error:
            break
    return failed


def step_compare(a, tags) -> int:
    step_banner(3, "COMPARE", "Compare the engine transcripts, producing compare.md with word-error rate when a reference is available and agreement metrics otherwise.")
    return run_cmd([sys.executable, str(SCRIPTS / "compare_models.py"), str(a.folder),
                    "--engines", ",".join(tags), "--mic-label", a.mic_label, "--nvda-label", a.nvda_label],
                   a.dry_run)


def step_fuse(a, tags) -> int:
    step_banner(4, "FUSE", "Combine engine transcripts using agreement voting; use the selected LLM judge to resolve contested words and write the final TXT/SRT.")
    cmd = [sys.executable, str(SCRIPTS / "fuse_transcripts.py"), str(a.folder), "--engines", ",".join(tags),
           "--judge", a.judge,
           "--min-conf", str(a.min_conf), "--mic-label", a.mic_label, "--nvda-label", a.nvda_label,
           *device_flags(a)]
    if a.threads:
        cmd += ["--threads", str(a.threads)]
    if a.no_llm:
        cmd.append("--no-llm")
    if a.judge_all:
        cmd.append("--judge-all")
    if a.force:
        cmd.append("--force")
    return run_cmd(cmd, a.dry_run)


def has_engine_output(src, tag) -> bool:
    marker = layout.engine_merged(src, tag, "txt")
    return marker.is_file() and marker.stat().st_size > 0 and marker.stat().st_mtime >= src.stat().st_mtime


def summary(files, tags=None, health=None) -> None:
    width = 88
    use_color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    log()
    log(colorize("=" * width, ANSI_BLUE, enabled=use_color))
    log(colorize("SUMMARY", ANSI_BLUE, enabled=use_color))
    log(colorize("Review per-recording outputs and engine health before the final SUCCESS/ERRORS status.", ANSI_BLUE, enabled=use_color))
    log(colorize("=" * width, ANSI_BLUE, enabled=use_color))
    for f in files:
        present = [t for t in engine_registry.ALL_TAGS if has_engine_output(f, t)]
        fin = layout.final_txt(f)
        log(f"{f.name}: engines with output: {', '.join(present) or 'none'}"
            f" | final: {fin.name if fin.is_file() else 'not made'}")

    if health:
        log("engine health")
        for tag in (tags or health):
            if tag not in health:
                continue
            state = health[tag]
            produced = sum(has_engine_output(f, tag) for f in files)
            total = len(files)
            if state["dry_run"]:
                status = "PLANNED"
            elif state["exit_code"] != 0:
                status = "PARTIAL" if produced else "FAILED"
            elif produced == total:
                status = "OK"
            elif produced:
                status = "PARTIAL"
            else:
                status = "NO OUTPUT"
            detail = f"{produced}/{total} recordings"
            if state["exit_code"] != 0:
                detail += f", exit code {state['exit_code']}"
            log(f"  {tag}: {status} ({detail})")


def main(argv=None) -> int:
    load_env()  # before parsing, so WOP_* defaults apply
    a = build_parser().parse_args(argv)
    if a.model_cache:
        cache = a.model_cache.expanduser().resolve()
        cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(cache)
        os.environ["HF_HUB_CACHE"] = str(cache / "hub")
    if a.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    if a.download_models:
        selected = (engine_registry.DEFAULT_TAGS if a.engines == "default" else
                    engine_registry.ALL_TAGS if a.engines == "all" else
                    [tag.strip() for tag in a.engines.split(",") if tag.strip()])
        skipped = {tag.strip() for tag in a.skip_engines.split(",") if tag.strip()}
        selected = [tag for tag in selected if tag not in skipped]
        cmd = [sys.executable, str(SCRIPTS / "download_models.py"),
               "--engines", ",".join(selected), "--judge", a.judge]
        if a.no_llm:
            cmd.append("--no-judge")
        if a.model_cache:
            cmd += ["--model-cache", str(a.model_cache.expanduser().resolve())]
        return run_cmd(cmd, a.dry_run)

    a.folder = a.folder.expanduser().resolve()
    if not a.folder.is_dir():
        log(f"not a folder: {a.folder}")
        return 2
    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        log(f"unknown step(s): {', '.join(bad)}")
        return 2
    if a.engines == "all":
        tags = engine_registry.ALL_TAGS
    elif a.engines == "default":
        tags = engine_registry.DEFAULT_TAGS
    else:
        tags = [e.strip() for e in a.engines.split(",") if e.strip()]
    tags = [t for t in tags if t not in {e.strip() for e in a.skip_engines.split(",")}]
    unknown = [t for t in tags if t not in engine_registry.ENGINES]
    if unknown:
        log(f"unknown engine(s): {', '.join(unknown)}")
        return 2
    if a.min_battery is not None and not 0 <= a.min_battery <= 100:
        log("--min-battery must be between 0 and 100")
        return 2
    if a.mic_track == a.nvda_track:
        log("--mic-track and --nvda-track must differ")
        return 2

    # Resolve vocabulary once; python_engine_cmd only forwards it to engines that support prompts.
    if a.prompt is None:
        a.prompt = common.load_dictionary(a.dictionary)

    files = layout.list_media(a.folder)
    if not files:
        log(f"no media files in {a.folder}")
        return 1
    log(f"{len(files)} recording(s) in {a.folder}: " + ", ".join(f.name for f in files))

    t0 = time.time()
    failures: list[str] = []
    engine_health = {}
    if "preprocess" in steps:
        failures += [f"preprocess:{n}" for n in step_preprocess(a, files)]
    battery_stopped = False
    if "transcribe" in steps:
        transcribe_failures = step_transcribe(a, files, tags, engine_health)
        battery_stopped = "battery_guard" in transcribe_failures
        failures += [("battery_guard" if t == "battery_guard" else f"engine:{t}")
                     for t in transcribe_failures]
    # Do not start downstream work after the battery guard stops the engine sequence.
    if not battery_stopped and "compare" in steps and step_compare(a, tags) != 0:
        failures.append("compare")
    if not battery_stopped and "fuse" in steps and step_fuse(a, tags) != 0:
        failures.append("fuse")

    summary(files, tags, engine_health)
    t = int(time.time() - t0)
    if failures:
        detail = f" | problems: {', '.join(failures)}"
        statement = f"ERRORS | finished in {t // 60}m{t % 60:02d}s{detail}"
        print(colorize(statement, ANSI_RED), flush=True)
        return 1
    statement = f"SUCCESS | finished in {t // 60}m{t % 60:02d}s"
    print(colorize(statement, ANSI_GREEN), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
