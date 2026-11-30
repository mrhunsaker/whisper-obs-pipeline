"""Generate docs/reference/cli.md from the real argparse definitions (run by mkdocs-gen-files).

The reference is built at documentation-build time, so it can never drift from the code.
Importing the scripts needs numpy and rapidfuzz only: torch and models are imported lazily.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

import mkdocs_gen_files

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
os.environ.setdefault("COLUMNS", "100")

import common  # noqa: E402

ENGINE_SCRIPTS = [
    ("granite_pipeline", "IBM Granite Speech (5.0 and 4.1)"),
    ("distil_pipeline", "Distil-Whisper large-v3"),
    ("funasr_pipeline", "Fun-ASR-Nano"),
    ("vibevoice_pipeline", "Microsoft VibeVoice-ASR"),
    ("nemotron_pipeline", "NVIDIA Nemotron 3.5 ASR"),
    ("canary_qwen_pipeline", "NVIDIA Canary-Qwen 2.5B (NeMo)"),
    ("seaco_pipeline", "FunASR SeACo-Paraformer"),
    ("whisper_pipeline", "OpenAI Whisper (PyTorch)"),
    ("parakeet_pipeline", "NVIDIA Parakeet TDT"),
    ("kyutai_pipeline", "Kyutai STT"),
]
GROUP_TITLES = {"positional arguments": "Arguments", "options": "Options"}
DEFAULT_TEXT = {"jobs": "up to 4 (CPU count)"}

# whisper.cpp is maintained by the shell-pipeline integration, not the Python engine
# registry. Keep its shared-option capabilities here for the generated comparison table.
WHISPERCPP_SUPPORTS = frozenset({
    "language", "temperature", "beam_size", "prompt", "threads",
    "no_speech_threshold", "logprob_threshold", "compression_ratio_threshold",
})


def esc(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def default_text(action: argparse.Action) -> str:
    if action.dest in DEFAULT_TEXT:
        return DEFAULT_TEXT[action.dest]
    d = action.default
    if d in (None, False, argparse.SUPPRESS) or action.option_strings == []:
        return ""
    return f"`{d}`"


def table(parser: argparse.ArgumentParser, skip: set[str] = frozenset()) -> str:
    out: list[str] = []
    for group in parser._action_groups:  # noqa: SLF001 - stable, and the only way to keep the groups
        acts = [a for a in group._group_actions if a.dest != "help" and a.dest not in skip]  # noqa: SLF001
        if not acts:
            continue
        out += [f"### {GROUP_TITLES.get(group.title, group.title[0].upper() + group.title[1:])}", "",
                "| Option | Default | Description |", "|---|---|---|"]
        for a in acts:
            name = ", ".join(f"`{s}`" for s in a.option_strings) or f"`{a.dest}`"
            if a.option_strings and a.nargs != 0:
                name += f" `{a.metavar or a.dest.upper()}`"
            desc = esc(a.help or "")
            if a.choices:
                desc += f" Choices: {', '.join(f'`{c}`' for c in a.choices)}."
            out.append(f"| {name} | {default_text(a)} | {desc} |")
        out.append("")
    return "\n".join(out)


def usage(parser: argparse.ArgumentParser, prog: str) -> str:
    parser.prog = prog
    return "```text\n" + parser.format_usage().strip() + "\n```\n"


def build() -> str:
    run_all = importlib.import_module("run_all")
    fuse = importlib.import_module("fuse_transcripts")
    compare = importlib.import_module("compare_models")

    md = ["# Command-line options", "",
          "This page is generated from the scripts' own argument definitions when the site is built, "
          "so it always matches the code. Every script also prints the same information with `--help`.",
          "", "## translate (run_all.py)", "",
          "The omnibus command: preprocess, transcribe with every engine, compare, fuse. "
          "`uv run translate` is defined in `pyproject.toml` (alias: `uv run transcribe`) and runs "
          "`run_all.py`, which you can also call directly.", "",
          usage(run_all.build_parser(), "uv run translate"), table(run_all.build_parser())]

    # ---- engine scripts: common options once, per-engine differences in a table ----------------
    md += ["## Engine scripts", "",
           "`granite_pipeline.py`, `whisper_pipeline.py`, `funasr_pipeline.py`, `vibevoice_pipeline.py`, "
           "`nemotron_pipeline.py`, `canary_qwen_pipeline.py`, `seaco_pipeline.py`, `parakeet_pipeline.py` and `kyutai_pipeline.py` share one command line. `run_all.py` calls them for you; run one directly "
           "to work with a single engine.", ""]
    neutral = common.ModelSpec(key="engine", default_model_id="(engine default)", default_chunk_s=30.0,
                               load=lambda *a: None, infer=lambda *a: ("", None))
    base = common.build_parser(neutral)
    common_dests = {a.dest for a in base._actions}  # noqa: SLF001
    md += [usage(base, "uv run scripts/<engine>_pipeline.py"), table(base, skip={"chunk_s", "model_id"})]

    sup_rows = ["| Option | whisper.cpp | " + " | ".join(m for m, _ in [(s.rsplit("_pipeline", 1)[0], 0) for s, _ in ENGINE_SCRIPTS]) + " |",
                "|---|---|" + "---|" * len(ENGINE_SCRIPTS)]
    specs = [importlib.import_module(m).SPEC for m, _ in ENGINE_SCRIPTS]
    for dest, flag in common.SHARED_OPTIONS.items():
        cells = ["yes" if dest in WHISPERCPP_SUPPORTS else "ignored"]
        for sp in specs:
            if dest in sp.supports:
                cells.append("yes")
            elif dest == "language" and sp.english_only:
                cells.append("English only")
            else:
                cells.append("ignored")
        sup_rows.append(f"| `{flag}` | " + " | ".join(cells) + " |")
    md += ["### Which engines apply which shared option", "",
           "Every engine accepts every shared option. \"ignored\" means the engine has no equivalent setting: "
           "it prints one notice and carries on. How each option maps onto each engine's own terminology is "
           "described in [Speech engines](../guide/engines.md#shared-options-and-each-engines-own-terms).", "",
           *sup_rows, ""]
    md += ["### Per-engine defaults and extra options", "",
           "| Script | Default `--model-id` | Default `--chunk-s` | Extra options |", "|---|---|---|---|"]
    extras_md = []
    for modname, title in ENGINE_SCRIPTS:
        spec = importlib.import_module(modname).SPEC
        p = common.build_parser(spec)
        extra = [a for a in p._actions if a.dest not in common_dests]  # noqa: SLF001
        names = ", ".join(f"`{a.option_strings[0]}`" for a in extra) or "none"
        md.append(f"| `{modname}.py` ({title}) | `{spec.default_model_id}` | {spec.default_chunk_s:g} s | {names} |")
        if extra:
            rows = ["| Option | Default | Description |", "|---|---|---|"]
            for a in extra:
                nm = ", ".join(f"`{s}`" for s in a.option_strings)
                if a.nargs != 0:
                    nm += f" `{a.metavar or a.dest.upper()}`"
                desc = esc(a.help or "")
                if a.choices:
                    desc += f" Choices: {', '.join(f'`{c}`' for c in a.choices)}."
                rows.append(f"| {nm} | {default_text(a)} | {desc} |")
            extras_md += [f"#### {modname}.py extra options", "", *rows, ""]
    md += ["", *extras_md]

    md += ["## fuse_transcripts.py", "",
           "Builds `<name>.final.txt` / `.final.srt`. See [Fusing transcripts](../guide/fusion.md).", "",
           usage(fuse.build_parser(), "uv run scripts/fuse_transcripts.py"), table(fuse.build_parser())]
    md += ["## compare_models.py", "",
           "Scores the engines against each other or against a reference. See "
           "[Comparing engines](../guide/comparing.md).", "",
           usage(compare.build_parser(), "uv run scripts/compare_models.py"), table(compare.build_parser())]
    md += ["## check_rocm.py", "",
           "No options. `uv run scripts/check_rocm.py` verifies that PyTorch and torchaudio are ROCm builds, "
           "that no NVIDIA packages are installed, and that the GPU can run a matrix multiplication. "
           "Exit status 0 means everything is fine; 1 means a problem was printed.", ""]
    return "\n".join(md)


with mkdocs_gen_files.open("reference/cli.md", "w") as f:
    f.write(build())
mkdocs_gen_files.set_edit_path("reference/cli.md", "tools/gen_cli_docs.py")
