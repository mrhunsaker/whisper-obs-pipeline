#!/usr/bin/env python3
"""run_all.py - the whole pipeline for a folder of recordings, in one command.

    uv run translate ~/Videos/recordings --whisper-home ~/whisper.cpp

("translate" is the command defined in pyproject.toml; "transcribe" is an alias, and
 `uv run run_all.py ...` or `python run_all.py ...` work too.)

For every recording in the folder (mkv mp4 mov webm m4a mp3 aac flac ogg opus):

  1. preprocess   split the audio tracks into <name>/audio/mic.wav + nvda.wav (16 kHz mono) and
                  remux .mkv -> .mp4 for playback. Same steps as whisperCPPPipeline.sh. OBS
                  multitrack: stream 0 = playback mix (never decoded), 1 = mic, 2 = screen reader.
  2. transcribe   every engine, one process at a time (frees the GPU between models), each into
                  its own sub folder <name>/<engine>/ :  whispercpp, whisper, qwen, granite,
                  granite41, parakeet, kyutai (all of them by default).
  3. compare      <name>/compare.md - WER (if you supply a reference) or agreement between engines.
  4. fuse         an agreement vote across all engines, with a small Granite model (default; Qwen
                  with --judge qwen) deciding only the contested spots -> <name>.final.txt / .final.srt beside the recording.

Configuration: a repo-root .env file (KEY=VALUE lines, '#' comments) is loaded before the
arguments are parsed and supplies defaults for any option via WOP_<OPTION> (underscored,
upper case): WOP_DEVICE, WOP_LANGUAGE, WOP_ENGINES, WOP_SKIP_ENGINES, WOP_PROMPT, WOP_JUDGE,
WOP_TARGET_S, WOP_JOBS, WOP_WHISPER_HOME, WOP_MIN_CONF, ... Flags given on the command line
still win. WHISPER_HOME is read as-is for backwards compatibility. Command-line flags always
override .env.

Vocabulary: a repo-root .dictionary file (one term per line, '#' comments) is used as the
--prompt vocabulary hint for engines that support one (whisper, whispercpp, qwen, granite).
Override with --prompt; point elsewhere with --dictionary.

Finished work is skipped on re-runs (use --force to redo). One engine failing never stops the rest.

Examples
    uv run run_all.py ~/Videos/recordings --whisper-home ~/whisper.cpp
    uv run translate ~/Videos/recordings --engines qwen,granite41,parakeet       # subset
    uv run translate ~/Videos/recordings --steps preprocess                      # only split audio
    uv run translate ~/Videos/recordings --steps fuse --judge qwen               # re-fuse with another judge
    uv run translate ~/Videos/recordings --dry-run                               # show the plan
"""
from __future__ import annotations

import argparse
import os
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
import whispercpp_runner  # noqa: E402

STEPS = ("preprocess", "transcribe", "compare", "fuse")


def log(*a) -> None:
    print("[run_all]", *a, flush=True)


def load_env(path: Path = ROOT / ".env") -> None:
    """Load KEY=VALUE lines from .env into os.environ (existing environment wins).

    Loaded BEFORE the arguments are parsed, so both WHISPER_HOME and the WOP_* option
    defaults below pick the file's values up."""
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
    WOP_WHISPER_HOME, WOP_MIN_CONF, WOP_FORCE=1, ... Values are coerced with the option's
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
    p.add_argument("--engines", default="all",
                   help=f"comma-separated subset of: {', '.join(engine_registry.ALL_TAGS)} (default: all)")
    p.add_argument("--skip-engines", default="", help="engines to leave out")
    p.add_argument("--force", action="store_true", help="redo everything even if up to date")
    p.add_argument("--dry-run", action="store_true", help="print what would run, run nothing")
    p.add_argument("--stop-on-error", action="store_true", help="stop at the first failing engine")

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

    g = p.add_argument_group("AMD GPU (applies to every PyTorch engine and the fusion LLM)")
    g.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto",
                   help="auto/gpu: ROCm GPU first, automatic CPU fallback; cpu: force CPU")
    g.add_argument("--gpu-index", type=int, default=None, help="HIP_VISIBLE_DEVICES: pick the discrete GPU")
    g.add_argument("--hsa-override", default=None, metavar="X.Y.Z", help="HSA_OVERRIDE_GFX_VERSION, e.g. 11.0.0")
    g.add_argument("--no-cpu-fallback", action="store_true")

    g = p.add_argument_group("whisper.cpp")
    g.add_argument("--whisper-home", type=Path, default=os.environ.get("WHISPER_HOME"),
                   help="whisper.cpp directory (or set WHISPER_HOME). Without it the whispercpp engine is skipped")
    g.add_argument("--whisper-model", default="ggml-large-v3.bin")
    g.add_argument("--vad-model", type=Path, default=None, help="default: ggml-silero*.bin in whisper-home/models")
    g.add_argument("--whisper-device", type=int, default=None, help="whisper.cpp GPU index (--device)")
    g.add_argument("--whisper-no-gpu", action="store_true")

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


def decode_flags(a) -> list[str]:
    """The shared decoding options the user set, as CLI flags for the engine scripts."""
    flags: list[str] = []
    for dest, flag in common.SHARED_OPTIONS.items():
        value = getattr(a, dest, None)
        if value is not None:
            flags += [flag, str(value)]
    return flags


def python_engine_cmd(defn, a) -> list[str]:
    cmd = [sys.executable, str(SCRIPTS / defn.script), str(a.folder), "--tag", defn.tag,
           "--mic-track", str(a.mic_track), "--nvda-track", str(a.nvda_track),
           "--mic-label", a.mic_label, "--nvda-label", a.nvda_label, *defn.args, *device_flags(a),
           *decode_flags(a)]
    if a.target_s is not None:
        cmd += ["--target-s", str(a.target_s)]
    if a.force:
        cmd.append("--force")
    return cmd


def run_cmd(cmd: list[str], dry: bool) -> int:
    log("$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if dry:
        return 0
    return subprocess.run(cmd).returncode


def step_preprocess(a, files) -> list[str]:
    log("== 1/4 preprocess: split audio tracks" + ("" if a.no_mp4 else " + remux mkv to mp4"))
    res = preprocess.preprocess_folder(files, a.mic_track, a.nvda_track, a.force, not a.no_mp4,
                                       a.jobs, a.dry_run, report=log)
    return res["failed"]


def step_whispercpp(a, files) -> bool:
    if a.whisper_home is None:
        log("whispercpp: skipped (give --whisper-home or set WHISPER_HOME)")
        return True
    home = a.whisper_home.expanduser().resolve()
    vad = a.vad_model or whispercpp_runner.find_vad_model(home)
    if vad is None:
        log("whispercpp: no VAD model found; silent stretches may produce hallucinated text. "
            "Get one with: (cd whisper.cpp && ./models/download-vad-model.sh silero-v5.1.2)")
    if a.dry_run:
        for f in files:
            log(f"whispercpp: would transcribe {f.name} -> {layout.engine_dir(f, 'whispercpp')}")
        return True
    cli, cli_args = whispercpp_runner.build_args(
        home, a.whisper_model, common.language_code(a.language) or "en", vad,
        a.whisper_no_gpu or a.device == "cpu", a.whisper_device, a.threads, a.beam_size, a.prompt or "",
        a.temperature, a.no_speech_threshold, a.logprob_threshold, a.compression_ratio_threshold)
    ok = True
    for f in files:
        try:
            status = whispercpp_runner.transcribe_recording(f, cli, cli_args, a.mic_label, a.nvda_label, a.force)
            log(f"whispercpp: {f.name}: {status}")
        except Exception as e:  # noqa: BLE001
            log(f"whispercpp: FAILED {f.name}: {e}")
            ok = False
    return ok


def step_transcribe(a, files, tags) -> list[str]:
    log(f"== 2/4 transcribe: {', '.join(tags)}")
    failed = []
    for tag in tags:
        defn = engine_registry.ENGINES[tag]
        log(f"-- {tag}: {defn.note}")
        t0 = time.time()
        try:
            if defn.kind == "whispercpp":
                ok = step_whispercpp(a, files)
            else:
                ok = run_cmd(python_engine_cmd(defn, a), a.dry_run) == 0
        except Exception as e:  # noqa: BLE001
            log(f"{tag}: FAILED: {e}")
            ok = False
        if not ok:
            failed.append(tag)
            log(f"-- {tag}: FAILED (continuing with the other engines)")
            if a.stop_on_error:
                break
        else:
            log(f"-- {tag}: done in {int(time.time() - t0)}s")
    return failed


def step_compare(a, tags) -> int:
    log("== 3/4 compare engines")
    return run_cmd([sys.executable, str(SCRIPTS / "compare_models.py"), str(a.folder),
                    "--engines", ",".join(tags), "--mic-label", a.mic_label, "--nvda-label", a.nvda_label],
                   a.dry_run)


def step_fuse(a, tags) -> int:
    log("== 4/4 fuse: agreement vote + LLM tie-breaks -> <name>.final.txt")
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


def summary(files) -> None:
    log("== summary")
    for f in files:
        present = [t for t in engine_registry.ALL_TAGS if layout.engine_merged(f, t, "txt").is_file()]
        fin = layout.final_txt(f)
        log(f"{f.name}: engines with output: {', '.join(present) or 'none'}"
            f" | final: {fin.name if fin.is_file() else 'not made'}")


def main(argv=None) -> int:
    load_env()  # before parsing, so WHISPER_HOME and WOP_* defaults apply
    a = build_parser().parse_args(argv)
    a.folder = a.folder.expanduser().resolve()
    if not a.folder.is_dir():
        log(f"not a folder: {a.folder}")
        return 2
    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if bad:
        log(f"unknown step(s): {', '.join(bad)}")
        return 2
    tags = engine_registry.ALL_TAGS if a.engines == "all" else [e.strip() for e in a.engines.split(",") if e.strip()]
    tags = [t for t in tags if t not in {e.strip() for e in a.skip_engines.split(",")}]
    unknown = [t for t in tags if t not in engine_registry.ENGINES]
    if unknown:
        log(f"unknown engine(s): {', '.join(unknown)}")
        return 2
    if a.mic_track == a.nvda_track:
        log("--mic-track and --nvda-track must differ")
        return 2

    # vocabulary hints for whisper.cpp (the Python engines apply .dictionary themselves in
    # common.run; parakeet and kyutai have no prompt input and skip it)
    if a.prompt is None:
        a.prompt = common.load_dictionary(a.dictionary)

    files = layout.list_media(a.folder)
    if not files:
        log(f"no media files in {a.folder}")
        return 1
    log(f"{len(files)} recording(s) in {a.folder}: " + ", ".join(f.name for f in files))

    t0 = time.time()
    failures: list[str] = []
    if "preprocess" in steps:
        failures += [f"preprocess:{n}" for n in step_preprocess(a, files)]
    if "transcribe" in steps:
        failures += [f"engine:{t}" for t in step_transcribe(a, files, tags)]
    if "compare" in steps and step_compare(a, tags) != 0:
        failures.append("compare")
    if "fuse" in steps and step_fuse(a, tags) != 0:
        failures.append("fuse")

    summary(files)
    t = int(time.time() - t0)
    log(f"finished in {t // 60}m{t % 60:02d}s" + (f" with problems: {', '.join(failures)}" if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())