#!/usr/bin/env python3
"""Compare the transcripts different engines made of the same OBS recording.

Reads each engine's sub folder of a recording (see layout.py):

    <name>/whispercpp/<name>.mic.json, .nvda.json     whisper.cpp
    <name>/whisper/ qwen/ granite/ granite41/ parakeet/ kyutai/     the Python engines
    <name>/final/                                       the fused result (opt in with --engines ...,final)

and writes <name>/compare.md and <name>/compare.json.

Two kinds of score, per source (mic / nvda):

  * Against a reference (ground truth), if you give one: WER and CER, with the
    substitution / deletion / insertion split. Put the correct text in
    <name>/ref.mic.txt and <name>/ref.nvda.txt (auto-detected, in <name>/ or beside the recording) or pass --ref-mic/--ref-nvda.
  * Without a reference: pairwise disagreement between the engines and each engine's
    mean disagreement with all the others. The lowest is the "consensus" engine.
    This is a proxy, not accuracy: if every engine makes the same mistake it is invisible.

    uv run scripts/compare_models.py "2026-10-24 12-25-06.mkv"
    uv run scripts/compare_models.py ~/Videos/recordings --engines qwen,granite,parakeet,final
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from itertools import combinations
from pathlib import Path

from rapidfuzz.distance import Levenshtein

import engines as engine_registry
import layout
from textnorm import norm_text

ENGINES = engine_registry.ALL_TAGS + ["final"]
DEFAULT_ENGINES = engine_registry.ALL_TAGS
KINDS = layout.KINDS
ANNOTATION = re.compile(r"^\s*[\[\(].*[\]\)]\s*$")


# ----------------------------------------------------------------------------- #
# Loading
# ----------------------------------------------------------------------------- #
def load_json(path: Path) -> tuple[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    parts = []
    for seg in data.get("transcription", []):
        t = " ".join(seg.get("text", "").split())
        if t and not ANNOTATION.match(t):
            parts.append(t)
    return " ".join(parts), data.get("pipeline", {})


# ----------------------------------------------------------------------------- #
# Text normalisation + metrics
# ----------------------------------------------------------------------------- #
def norm(text: str) -> str:
    return norm_text(text)


def error_counts(ref: list, hyp: list) -> tuple[int, int, int]:
    ops = Levenshtein.editops(ref, hyp)
    s = sum(1 for o in ops if o.tag == "replace")
    d = sum(1 for o in ops if o.tag == "delete")
    i = sum(1 for o in ops if o.tag == "insert")
    return s, d, i


def score_vs_reference(ref_text: str, hyp_text: str) -> dict:
    r, h = norm(ref_text), norm(hyp_text)
    rw, hw = r.split(), h.split()
    s, d, i = error_counts(rw, hw)
    cer_dist = Levenshtein.distance(r, h)
    return {
        "ref_words": len(rw),
        "wer": round((s + d + i) / len(rw), 4) if rw else None,
        "subs": s, "dels": d, "ins": i,
        "cer": round(cer_dist / len(r), 4) if r else None,
    }


def disagreement(a_text: str, b_text: str) -> float | None:
    a, b = norm(a_text).split(), norm(b_text).split()
    if not a and not b:
        return 0.0
    return Levenshtein.distance(a, b) / max(1.0, (len(a) + len(b)) / 2)


# ----------------------------------------------------------------------------- #
# One recording
# ----------------------------------------------------------------------------- #
def compare_recording(src: Path, engines: list[str], ref_paths: dict[str, Path | None]) -> dict | None:
    texts: dict[str, dict[str, str]] = {k: {} for k in KINDS}
    meta: dict[str, dict[str, dict]] = {k: {} for k in KINDS}
    for eng in engines:
        for kind in KINDS:
            p = layout.find_engine_json(src, eng, kind)
            if p is not None:
                texts[kind][eng], meta[kind][eng] = load_json(p)

    result: dict = {"recording": src.name, "sources": {}}
    for kind in KINDS:
        have = texts[kind]
        if len(have) < 2 and not ref_paths.get(kind):
            continue
        entry: dict = {"engines": sorted(have), "scores": {}, "pairwise": {}}

        ref_file = ref_paths.get(kind)
        if not ref_file:
            ref_file = next((p for p in (layout.rec_dir(src) / f"ref.{kind}.txt",
                                         src.parent / f"{src.stem}.ref.{kind}.txt") if p.is_file()),
                            layout.rec_dir(src) / f"ref.{kind}.txt")
        ref_text = ref_file.read_text(encoding="utf-8") if ref_file.is_file() else None
        entry["reference"] = ref_file.name if ref_text is not None else None

        for eng, txt in have.items():
            m = meta[kind].get(eng, {})
            sc = {"words": len(norm(txt).split()), "rtf": m.get("rtf"), "device": m.get("device"),
                  "fell_back_to_cpu": m.get("fell_back_to_cpu")}
            if ref_text is not None:
                sc.update(score_vs_reference(ref_text, txt))
            entry["scores"][eng] = sc

        for a, b in combinations(sorted(have), 2):
            entry["pairwise"][f"{a}|{b}"] = round(disagreement(have[a], have[b]) or 0.0, 4)
        if len(have) >= 2:
            for eng in have:
                others = [v for k, v in entry["pairwise"].items() if eng in k.split("|")]
                entry["scores"][eng]["consensus_disagreement"] = round(sum(others) / len(others), 4)
            entry["closest_to_consensus"] = min(have, key=lambda e: entry["scores"][e]["consensus_disagreement"])
        if ref_text is not None:
            entry["best_vs_reference"] = min(
                (e for e in have if entry["scores"][e].get("wer") is not None),
                key=lambda e: entry["scores"][e]["wer"], default=None)
        result["sources"][kind] = entry
    return result if result["sources"] else None


# ----------------------------------------------------------------------------- #
# Report
# ----------------------------------------------------------------------------- #
def pct(x) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def render_md(res: dict, labels: dict[str, str]) -> str:
    out = [f"# Transcript comparison: {res['recording']}", ""]
    for kind, entry in res["sources"].items():
        out.append(f"## {labels.get(kind, kind)} ({kind})")
        out.append("")
        has_ref = entry.get("reference") is not None
        head = ["Engine", "Words"]
        if has_ref:
            head += ["WER", "CER", "S/D/I"]
        head += ["Disagreement vs others", "RTF", "Device"]
        out.append("| " + " | ".join(head) + " |")
        out.append("|" + "|".join("---" for _ in head) + "|")
        order = sorted(entry["scores"], key=lambda e: (entry["scores"][e].get("wer") if has_ref
                                                       else entry["scores"][e].get("consensus_disagreement", 9)) or 0)
        for eng in order:
            s = entry["scores"][eng]
            row = [eng, str(s["words"])]
            if has_ref:
                row += [pct(s.get("wer")), pct(s.get("cer")),
                        f"{s.get('subs', 0)}/{s.get('dels', 0)}/{s.get('ins', 0)}"]
            dev = s.get("device") or "?"
            if s.get("fell_back_to_cpu"):
                dev += " (fell back)"
            row += [pct(s.get("consensus_disagreement")),
                    "-" if s.get("rtf") is None else f"{s['rtf']:.3f}", dev]
            out.append("| " + " | ".join(row) + " |")
        out.append("")
        if has_ref and entry.get("best_vs_reference"):
            out.append(f"Lowest WER vs `{entry['reference']}`: **{entry['best_vs_reference']}**.")
        if entry.get("closest_to_consensus"):
            out.append(f"Closest to the other engines: **{entry['closest_to_consensus']}**.")
        if entry["pairwise"]:
            out += ["", "Pairwise disagreement (word edit distance / mean length):", ""]
            out += [f"- {k.replace('|', ' vs ')}: {pct(v)}" for k, v in sorted(entry["pairwise"].items(), key=lambda kv: kv[1])]
        out.append("")
    out += ["---",
            "Text is lower-cased and stripped of punctuation before scoring, so punctuation and "
            "capitalisation differences are ignored. Numbers 0-99 are spelled out, so \"20\" "
            "and \"twenty\" agree; larger numbers are not normalised. *Disagreement* measures how much an engine differs from the others, "
            "not whether it is right. RTF = processing time / audio time (blank for whisper.cpp, "
            "which does not record it)."]
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="recording(s) and/or folder(s) of them")
    ap.add_argument("--engines", default=",".join(DEFAULT_ENGINES),
                    help=f"comma-separated engine folders to compare (built in: {', '.join(ENGINES)})")
    ap.add_argument("--ref-mic", type=Path, default=None, help="ground-truth text for the mic track")
    ap.add_argument("--ref-nvda", type=Path, default=None, help="ground-truth text for the screen reader track")
    ap.add_argument("--mic-label", default="MRH")
    ap.add_argument("--nvda-label", default="NVDA")
    return ap


def main() -> None:
    args = build_parser().parse_args()

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    unknown = [e for e in engines if e not in ENGINES]
    if unknown:  # custom engine folders are fine; just say so
        print(f"note: not built-in engines (looking for their folders anyway): {', '.join(unknown)}",
              file=sys.stderr)

    files = layout.expand_inputs(args.inputs)

    labels = {"mic": args.mic_label, "nvda": args.nvda_label}
    refs = {"mic": args.ref_mic, "nvda": args.ref_nvda}
    wrote = 0
    for src in files:
        res = compare_recording(src, engines, refs if len(files) == 1 else {})
        if not res:
            print(f"{src.name}: fewer than two engines have output next to it - nothing to compare", file=sys.stderr)
            continue
        layout.rec_dir(src).mkdir(parents=True, exist_ok=True)
        (layout.rec_dir(src) / "compare.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        md = render_md(res, labels)
        (layout.rec_dir(src) / "compare.md").write_text(md, encoding="utf-8")
        print(md)
        wrote += 1
    if not wrote:
        print("nothing to compare yet (an engine needs output for at least two engines)", file=sys.stderr)


if __name__ == "__main__":
    main()
