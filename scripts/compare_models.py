#!/usr/bin/env python3
"""Compare the transcripts different engines made of the same OBS recording.

Reads the files already sitting next to each recording:

    <name>.mic.json / .nvda.json              whisper.cpp   (whisperCPPPipeline.sh --split-speakers)
    <name>.whisper.mic.json  / .nvda.json     whisper_pipeline.py   (PyTorch Whisper)
    <name>.qwen.mic.json     / .nvda.json     qwen_pipeline.py
    <name>.granite.mic.json  / .nvda.json     granite_pipeline.py
    <name>.parakeet.mic.json / .nvda.json     parakeet_pipeline.py

and writes <name>.compare.md and <name>.compare.json beside the recording.

Two kinds of score, per source (mic / nvda):

  * Against a reference (ground truth), if you give one: WER and CER, with the
    substitution / deletion / insertion split. Put the correct text in
    <name>.ref.mic.txt and <name>.ref.nvda.txt (auto-detected) or pass --ref-mic/--ref-nvda.
  * Without a reference: pairwise disagreement between the engines and each engine's
    mean disagreement with all the others. The lowest is the "consensus" engine.
    This is a proxy, not accuracy: if every engine makes the same mistake it is invisible.

    uv run scripts/compare_models.py "2026-10-24 12-25-06.mkv"
    uv run scripts/compare_models.py ~/Videos/recordings --engines qwen,granite,parakeet
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from itertools import combinations
from pathlib import Path

from rapidfuzz.distance import Levenshtein

ENGINES = ["whispercpp", "whisper", "qwen", "granite", "parakeet"]
KINDS = ("mic", "nvda")
ANNOTATION = re.compile(r"^\s*[\[\(].*[\]\)]\s*$")


# ----------------------------------------------------------------------------- #
# Loading
# ----------------------------------------------------------------------------- #
def run_path(src: Path, engine: str, kind: str) -> Path:
    stem = src.stem if engine == "whispercpp" else f"{src.stem}.{engine}"
    return src.parent / f"{stem}.{kind}.json"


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
    t = unicodedata.normalize("NFKC", text).lower()
    t = re.sub(r"<[^>]+>", " ", t)
    t = t.replace("-", " ").replace("\u2019", "'")
    t = re.sub(r"[^\w\s']", " ", t)
    t = re.sub(r"(?<!\w)'|'(?!\w)", " ", t)
    return re.sub(r"\s+", " ", t).strip()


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
            p = run_path(src, eng, kind)
            if p.is_file():
                texts[kind][eng], meta[kind][eng] = load_json(p)

    result: dict = {"recording": src.name, "sources": {}}
    for kind in KINDS:
        have = texts[kind]
        if len(have) < 2 and not ref_paths.get(kind):
            continue
        entry: dict = {"engines": sorted(have), "scores": {}, "pairwise": {}}

        ref_file = ref_paths.get(kind) or Path(f"{src.with_suffix('')}.ref.{kind}.txt")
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
            "capitalisation differences are ignored. Numbers are not normalised: \"20\" vs \"twenty\" "
            "counts as an error. *Disagreement* measures how much an engine differs from the others, "
            "not whether it is right. RTF = processing time / audio time (blank for whisper.cpp, "
            "which does not record it)."]
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help=".mkv file(s) and/or folder(s) of them")
    ap.add_argument("--engines", default=",".join(ENGINES),
                    help=f"comma-separated subset of: {', '.join(ENGINES)}")
    ap.add_argument("--ref-mic", type=Path, default=None, help="ground-truth text for the mic track")
    ap.add_argument("--ref-nvda", type=Path, default=None, help="ground-truth text for the screen reader track")
    ap.add_argument("--mic-label", default="MRH")
    ap.add_argument("--nvda-label", default="NVDA")
    args = ap.parse_args()

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    bad = [e for e in engines if e not in ENGINES]
    if bad:
        sys.exit(f"unknown engine(s): {', '.join(bad)}")

    files: list[Path] = []
    for p in args.inputs:
        files += sorted(q for q in p.iterdir() if q.suffix.lower() == ".mkv") if p.is_dir() else [p]

    labels = {"mic": args.mic_label, "nvda": args.nvda_label}
    refs = {"mic": args.ref_mic, "nvda": args.ref_nvda}
    wrote = 0
    for src in files:
        res = compare_recording(src, engines, refs if len(files) == 1 else {})
        if not res:
            print(f"{src.name}: fewer than two engines have output next to it - nothing to compare", file=sys.stderr)
            continue
        base = src.with_suffix("")
        Path(f"{base}.compare.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        md = render_md(res, labels)
        Path(f"{base}.compare.md").write_text(md, encoding="utf-8")
        print(md)
        wrote += 1
    if not wrote:
        sys.exit(1)


if __name__ == "__main__":
    main()
