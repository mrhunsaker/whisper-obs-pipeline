#!/usr/bin/env python3
"""Fuse the transcripts of all engines into one final transcript per recording.

    uv run scripts/fuse_transcripts.py ~/Videos/recordings
    uv run scripts/fuse_transcripts.py talk.mkv --judge qwen

Reads every engine sub folder of a recording (<name>/<engine>/<name>.mic.json, .nvda.json) and
writes, beside the recording:

    <name>.final.txt     [MRH] / [NVDA] lines, ordered by time
    <name>.final.srt
and, inside <name>/final/, the per-track JSON plus decisions.json (every disagreement, the
votes, who decided, and with what confidence).

HOW THE TRUTH IS DECIDED (agreement first, LLM only to break real ties)

  1. Each track (mic, nvda) is fused separately: the engines' timelines cannot be lined up as
     interleaved transcripts, but each track on its own can be aligned word by word.
  2. Text is normalised (case, punctuation, hyphens ignored; "1" == "one") and every engine is
     aligned to a pivot: the engine that agrees most with all the others (the medoid).
  3. Wherever any engine differs from the pivot, the differing stretch becomes a *region*. Outside
     regions all engines agree, so that text is accepted as is.
  4. Inside a region, every engine casts one vote for the reading it produced.
       - a reading with a strict majority (> half of the engines) wins, no LLM involved;
       - otherwise the region is contested and a small LLM (Granite by default, or Qwen3) is shown the
         surrounding agreed text and the competing readings with their vote counts. It cannot
         write anything new: it can only pick one of the readings, scored from its next-token
         probabilities over the option letters, averaged over two option orders to cancel
         position bias. If it is not confident (< --min-conf) the plurality reading wins, ties
         broken by an accuracy prior (granite41 > granite > ... > whisper.cpp).
  5. Punctuation and capitalisation come from the engine that formats best; segment timing comes
     from the engine with the finest segments.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from rapidfuzz.distance import Levenshtein

import common
import engines
import layout
import hallucination_filter
from textnorm import Unit, units_from_segments

JUDGES = {
    "qwen": "Qwen/Qwen3-1.7B",
    "qwen-4b": "Qwen/Qwen3-4B",
    "granite": "ibm-granite/granite-4.0-micro",
}
HINTS = {
    "mic": "a person speaking naturally while working at a computer",
    "nvda": "a screen reader (synthetic computer voice) reading out interface text such as "
            "headings, links, buttons, form fields and menu items",
}
LETTERS = "ABCDEFGH"


def log(*a) -> None:
    print("[fuse]", *a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# Candidates
# --------------------------------------------------------------------------- #
@dataclass
class Cand:
    tag: str
    units: list[Unit]
    segs: list[tuple[int, int, str]]     # (start_ms, end_ms, text); Unit.seg indexes into this
    fmt: float                            # how much punctuation / capitalisation the text has

    @property
    def norm(self) -> list[str]:
        return [u.norm for u in self.units]


def load_candidate(src: Path, tag: str, kind: str, exclusions: list[dict]) -> Optional[Cand]:
    path = layout.find_engine_json(src, tag, kind)
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    raw_segs = []
    for s in data.get("transcription", []):
        text = " ".join(s.get("text", "").split())
        if text and not common.ANNOTATION.match(text):
            off = s["offsets"]
            raw_segs.append((int(off["from"]), int(off["to"]), text))
    flagged = hallucination_filter.inspect_segments(raw_segs, common.DEFAULT_DICTIONARY)
    segs = []
    for i, item in enumerate(raw_segs):
        if i in flagged:
            exclusions.append({"stage": "pre_fusion", "track": kind, "engine": tag, **flagged[i]})
        else:
            segs.append(item)
    units = units_from_segments([t for _, _, t in segs])
    if not units:
        return None
    fmt = sum(1 for u in units if re.search(r"[.,!?;:]", u.surface) or u.surface[:1].isupper()) / len(units)
    return Cand(tag, units, segs, fmt)


# --------------------------------------------------------------------------- #
# Alignment
# --------------------------------------------------------------------------- #
def align(a: list[str], b: list[str]) -> list[tuple[str, int, int, int, int]]:
    return [(o.tag, o.src_start, o.src_end, o.dest_start, o.dest_end) for o in Levenshtein.opcodes(a, b)]


def boundary_maps(n: int, ops) -> tuple[list, list]:
    """For every pivot boundary position p (0..n): lo[p] / hi[p] = the candidate index just before /
    after any words the candidate inserted at p. Positions strictly inside a differing block are
    left None (regions never start or end there)."""
    lo: list = [None] * (n + 1)
    hi: list = [None] * (n + 1)
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            for k in range(i2 - i1 + 1):
                if lo[i1 + k] is None:
                    lo[i1 + k] = j1 + k
                hi[i1 + k] = j1 + k
        elif tag == "insert":
            if lo[i1] is None:
                lo[i1] = j1
            hi[i1] = j2
        else:  # replace / delete
            if lo[i1] is None:
                lo[i1] = j1
            hi[i1] = j1
            if lo[i2] is None:
                lo[i2] = j2
            hi[i2] = j2
    return lo, hi


def find_regions(all_ops) -> list[tuple[int, int]]:
    iv = sorted((i1, i2) for ops in all_ops for tag, i1, i2, _, _ in ops if tag != "equal")
    regions: list[list[int]] = []
    for a, b in iv:
        if regions and a <= regions[-1][1]:
            regions[-1][1] = max(regions[-1][1], b)
        else:
            regions.append([a, b])
    return [(a, b) for a, b in regions]


def _mapped_surface(pivot: Cand, donor: Cand, lo: list, i: int) -> str:
    """Use donor formatting when its mapped word index exists; otherwise use the pivot."""
    j = lo[i] if i < len(lo) else None
    if j is not None and 0 <= j < len(donor.units):
        return donor.units[j].surface
    return pivot.units[i].surface


def choose_pivot(cands: list[Cand], rank: dict[str, int]) -> int:
    if len(cands) == 1:
        return 0
    norms = [c.norm for c in cands]
    totals = []
    for i in range(len(cands)):
        totals.append(sum(Levenshtein.distance(norms[i], norms[j]) for j in range(len(cands)) if j != i))
    return min(range(len(cands)), key=lambda i: (totals[i], rank.get(cands[i].tag, 99)))


# --------------------------------------------------------------------------- #
# The LLM judge
# --------------------------------------------------------------------------- #
def build_messages(hint: str, left: str, right: str, options: list[tuple[str, int]], n_total: int) -> list[dict]:
    lines = []
    for letter, (text, votes) in zip(LETTERS, options):
        shown = f'"{text}"' if text else "(nothing - these words are absent)"
        lines.append(f"{letter}) {shown}   [{votes} of {n_total} transcripts]")
    user = (
        f"Several speech-recognition systems transcribed the same English audio ({hint}). "
        f"They disagree about one passage.\n\n"
        f'Text before the passage: "...{left}"\n'
        f'Text after the passage: "{right}..."\n\n'
        "Candidate readings of the passage:\n" + "\n".join(lines) + "\n\n"
        "Which reading is what the speaker most likely said? Use the surrounding text for grammar "
        "and meaning. Agreement between transcripts is evidence, but a reading that most systems "
        "produced can still be wrong if it makes no sense here. "
        "Answer with the single letter of the best reading and nothing else.")
    return [{"role": "system", "content": "You are a careful proofreader of speech-recognition output."},
            {"role": "user", "content": user}]


class Judge:
    """Small instruct LLM used as a constrained decision maker: it never generates text, it only
    scores the option letters. ROCm GPU first, CPU fallback."""

    def __init__(self, model_id: str, device_pref: str = "auto", cpu_fallback: bool = True,
                 threads: Optional[int] = None):
        self.model_id, self.device_pref, self.cpu_fallback = model_id, device_pref, cpu_fallback
        self.threads = threads
        self.model = self.tok = None
        self.device = None
        self.fell_back = False

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.threads:
            torch.set_num_threads(self.threads)
        if self.device is None:
            self.device = common.resolve_device(self.device_pref)
        while True:
            try:
                t0 = time.time()
                self.tok = AutoTokenizer.from_pretrained(self.model_id)
                dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
                self.model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype)
                self.model.to(self.device).eval()
                log(f"judge {self.model_id} loaded on {self.device} in {time.time() - t0:.1f}s")
                return
            except Exception as e:  # noqa: BLE001
                if self.device == "cpu" or not self.cpu_fallback:
                    raise
                self._to_cpu(f"load failed: {type(e).__name__}: {e}")

    def _to_cpu(self, why: str) -> None:
        log(f"GPU problem ({why}) -> judge falls back to CPU")
        self.model = None
        common._free_gpu()
        self.device, self.fell_back = "cpu", True

    def _letter_probs(self, messages: list[dict], k: int) -> list[float]:
        import torch

        try:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)  # Qwen3: no <think> phase
        except TypeError:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(text, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self.model(**ids).logits[0, -1]
        letter_ids = [self.tok.encode(L, add_special_tokens=False)[0] for L in LETTERS[:k]]
        return torch.softmax(logits[letter_ids].float(), dim=-1).tolist()

    def score(self, hint: str, left: str, right: str, options: list[tuple[str, int]], n_total: int) -> list[float]:
        if self.model is None:
            self._load()
        k = len(options)
        orders = [list(range(k)), list(range(k))[::-1]]  # two orders cancel position bias
        probs = [0.0] * k
        for order in orders:
            shown = [options[i] for i in order]
            msgs = build_messages(hint, left, right, shown, n_total)
            try:
                p = self._letter_probs(msgs, k)
            except Exception as e:  # noqa: BLE001
                if self.device == "cpu" or not self.cpu_fallback:
                    raise
                self._to_cpu(f"inference failed: {type(e).__name__}: {e}")
                self._load()
                p = self._letter_probs(msgs, k)
            for pos, i in enumerate(order):
                probs[i] += p[pos] / len(orders)
        return probs


# --------------------------------------------------------------------------- #
# Fusion of one track
# --------------------------------------------------------------------------- #
def span_text(units: list[Unit]) -> str:
    return " ".join(u.surface for u in units)


def fuse_track(cands: list[Cand], judge, hint: str, rank: dict[str, int], min_conf: float = 0.5,
               judge_all: bool = False, ctx_words: int = 14, max_options: int = 5):
    """Returns (segments[(start_ms, end_ms, text)], report dict)."""
    n_total = len(cands)
    report: dict = {"engines": [c.tag for c in cands], "regions": [], "counts": defaultdict(int)}

    if n_total == 1:
        report["note"] = "only one engine had output for this track: copied unchanged"
        report["counts"] = dict(report["counts"])
        return list(cands[0].segs), report

    pi = choose_pivot(cands, rank)
    pivot = cands[pi]
    pn = pivot.norm
    n = len(pn)
    report["pivot"] = pivot.tag

    maps: dict[int, tuple[list, list]] = {}
    all_ops = []
    for ci, c in enumerate(cands):
        if ci == pi:
            continue
        ops = align(pn, c.norm)
        all_ops.append(ops)
        maps[ci] = boundary_maps(n, ops)
    regions = find_regions(all_ops)

    surface_order = sorted(range(n_total), key=lambda i: (-cands[i].fmt, rank.get(cands[i].tag, 99)))
    donor = surface_order[0]
    report["surface_from"] = cands[donor].tag

    def cand_span(ci: int, a: int, b: int) -> Optional[list[Unit]]:
        if ci == pi:
            return pivot.units[a:b]
        lo, hi = maps[ci]
        if lo[a] is None or hi[b] is None or lo[a] > hi[b]:
            return None
        return cands[ci].units[lo[a]:hi[b]]

    def pivot_surface(i: int) -> str:
        if donor == pi:
            return pivot.units[i].surface
        return _mapped_surface(pivot, cands[donor], maps[donor][0], i)

    out: list[tuple[str, str]] = []  # (norm, surface)
    idx = 0
    for a, b in regions:
        for i in range(idx, a):
            out.append((pn[i], pivot_surface(i)))
        idx = b

        votes: dict[tuple, list[int]] = defaultdict(list)
        spans: dict[int, list[Unit]] = {}
        for ci in range(n_total):
            sp = cand_span(ci, a, b)
            if sp is None:
                continue
            spans[ci] = sp
            votes[tuple(u.norm for u in sp)].append(ci)

        ranked = sorted(votes.items(), key=lambda kv: (-len(kv[1]), min(rank.get(cands[c].tag, 99) for c in kv[1])))
        top_key, top_voters = ranked[0]
        left = " ".join(s for _, s in out[-ctx_words:])
        right = " ".join(pivot_surface(i) for i in range(b, min(n, b + ctx_words)))
        method, probs, chosen_key = "majority", None, top_key

        voters_total = sum(len(v) for v in votes.values())
        majority = len(top_voters) > voters_total / 2
        if len(ranked) > 1 and (judge_all or not majority) and judge is not None:
            options = ranked[:max_options]
            texts = []
            for key, voters in options:
                best = min(voters, key=lambda c: surface_order.index(c))
                texts.append((span_text(spans[best]), len(voters)))
            probs = judge.score(hint, left, right, texts, voters_total)
            k = max(range(len(options)), key=lambda i: probs[i])
            if probs[k] >= min_conf:
                chosen_key, method = options[k][0], "llm"
            else:
                method = "fallback-plurality"
        elif len(ranked) > 1 and not majority:
            method = "plurality" if len(top_voters) > len(ranked[1][1]) else "priority"
        elif len(ranked) == 1:
            method = "unanimous"

        winners = votes[chosen_key]
        rep = min(winners, key=lambda c: surface_order.index(c))
        for u in spans[rep]:
            out.append((u.norm, u.surface))
        report["counts"][method] += 1
        pivot_t = pivot.segs[pivot.units[min(a, n - 1)].seg][0] if n else 0
        report["regions"].append({
            "t_ms": pivot_t, "left": left, "right": right, "method": method,
            "chosen": " ".join(chosen_key),
            "variants": [{"text": " ".join(k), "votes": len(v), "engines": [cands[c].tag for c in v]}
                         for k, v in ranked],
            **({"llm_probs": [round(p, 3) for p in probs]} if probs else {}),
        })
    for i in range(idx, n):
        out.append((pn[i], pivot_surface(i)))

    report["counts"] = dict(report["counts"])
    report["units"] = len(out)
    return assign_times(out, cands), report


def assign_times(out: list[tuple[str, str]], cands: list[Cand]) -> list[tuple[int, int, str]]:
    """Give the fused words the segment timing of the engine with the finest segments."""
    ref = max(cands, key=lambda c: len(c.segs))
    if not out:
        return []
    fused_norm = [w for w, _ in out]
    seg_of: list = [None] * len(out)
    for tag, i1, i2, j1, j2 in align(fused_norm, ref.norm):
        if tag in ("equal", "replace"):
            for k in range(i1, i2):
                seg_of[k] = ref.units[min(j1 + (k - i1), j2 - 1)].seg
    last = None
    for k in range(len(out)):
        if seg_of[k] is None:
            seg_of[k] = last
        else:
            last = seg_of[k]
    first = next((s for s in seg_of if s is not None), 0)
    m = 0
    for k in range(len(out)):
        seg_of[k] = max(first if seg_of[k] is None else seg_of[k], m)
        m = seg_of[k]

    segs: list[tuple[int, int, str]] = []
    k = 0
    while k < len(out):
        s = seg_of[k]
        words = []
        while k < len(out) and seg_of[k] == s:
            words.append(out[k][1])
            k += 1
        start, end, _ = ref.segs[s]
        segs.append((start, end, " ".join(words)))
    return segs


# --------------------------------------------------------------------------- #
# Per recording
# --------------------------------------------------------------------------- #
def inputs_newest(src: Path, tags: list[str]) -> float:
    m = src.stat().st_mtime
    for t in tags:
        for kind in layout.KINDS:
            p = layout.find_engine_json(src, t, kind)
            if p:
                m = max(m, p.stat().st_mtime)
    if common.DEFAULT_DICTIONARY.is_file():
        m = max(m, common.DEFAULT_DICTIONARY.stat().st_mtime)
    return m


def fuse_recording(src: Path, args, get_judge) -> Optional[dict]:
    tags = args.engines
    rank = {t: i for i, t in enumerate(args.priority)}
    labels = {"mic": args.mic_label, "nvda": args.nvda_label}
    hints = {"mic": args.hint_mic, "nvda": args.hint_nvda}
    final_dir = layout.rec_dir(src) / "final"

    exclusions_path = layout.rec_dir(src) / "excluded_lines.json"
    if (not args.force and exclusions_path.is_file() and layout.final_txt(src).is_file()
            and layout.final_txt(src).stat().st_mtime >= inputs_newest(src, tags)
            and exclusions_path.stat().st_mtime >= inputs_newest(src, tags)):
        log(f"skipping (final is up to date): {src.name}")
        return None

    labelled, decisions, track_errors = [], {}, {}
    exclusions: list[dict] = []
    post_findings: list[dict] = []
    final_dir.mkdir(parents=True, exist_ok=True)
    for kind in layout.KINDS:
        try:
            cands = [c for c in (load_candidate(src, t, kind, exclusions) for t in tags) if c is not None]
            if not cands:
                log(f"{src.name} [{labels[kind]}]: no engine output found, skipping this track")
                continue
            log(f"{src.name} [{labels[kind]}]: fusing {len(cands)} engine(s): {', '.join(c.tag for c in cands)}")
            segs, rep = fuse_track(cands, get_judge() if not args.no_llm else None, hints[kind], rank,
                                   args.min_conf, args.judge_all, args.context_words, args.max_options)
            # A second deterministic pass checks the fused output independently of the judge.
            flagged = hallucination_filter.inspect_segments(segs, common.DEFAULT_DICTIONARY)
            if flagged:
                keep = []
                for i, item in enumerate(segs):
                    if i in flagged:
                        post_findings.append({"stage": "post_fusion", "track": kind, **flagged[i]})
                        exclusions.append({"stage": "post_fusion", "track": kind, **flagged[i]})
                    else:
                        keep.append(item)
                segs = keep
            rep["post_validation_removed"] = len(flagged)
            log(f"{src.name} [{labels[kind]}]: {len(rep.get('regions', []))} disagreement region(s) "
                f"{dict(rep['counts'])}; post-validation removed {len(flagged)} suspicious segment(s)")
            meta = {"label": labels[kind], "fused_from": rep["engines"],
                    "judge": None if args.no_llm else args.judge_id, "counts": rep["counts"]}
            common._write_atomic(layout.engine_json(src, "final", kind),
                                 json.dumps(common.whispercpp_json("final", args.judge_id, segs, "en", meta),
                                            ensure_ascii=False, indent=2))
            labelled.append((labels[kind], segs))
            decisions[kind] = rep
        except Exception as e:  # noqa: BLE001
            track_errors[kind] = f"{type(e).__name__}: {e}"
            log(f"FAILED: {src.name} [{labels[kind]}]: {track_errors[kind]}")
            log("Traceback follows:")
            import traceback
            log(traceback.format_exc().rstrip())
            log(f"{src.name} [{labels[kind]}]: continuing with remaining tracks")

    if not labelled:
        common._write_atomic(exclusions_path, json.dumps(
            {"recording": src.name, "detector": "deterministic-v1", "excluded_lines": exclusions},
            ensure_ascii=False, indent=2))
        if track_errors:
            common._write_atomic(final_dir / "decisions.json", json.dumps(
                {"recording": src.name, "judge": None if args.no_llm else args.judge_id,
                 "min_conf": args.min_conf, "tracks": decisions, "track_errors": track_errors},
                ensure_ascii=False, indent=2))
            log(f"{src.name}: no track fused successfully; continuing with remaining recordings")
            return {"_errors": track_errors}
        return None

    # Preserve any successful track even when its companion track failed. The merged output is
    # explicitly marked partial in decisions.json, and the non-zero status still reaches run_all.
    common.write_merged(final_dir, src.stem, labelled)
    for ext, dst in (("txt", layout.final_txt(src)), ("srt", layout.final_srt(src))):
        common._write_atomic(dst, layout.engine_merged(src, "final", ext).read_text(encoding="utf-8"))
    if post_findings:
        warning = ("[HALLUCINATION FILTER WARNING: post-fusion validation found suspicious "
                   "transcript line(s). Review excluded_lines.json before relying on this transcript.]\\n\\n")
        current = layout.final_txt(src).read_text(encoding="utf-8")
        common._write_atomic(layout.final_txt(src), warning + current)
    common._write_atomic(exclusions_path, json.dumps(
        {"recording": src.name, "detector": "deterministic-v1", "excluded_lines": exclusions},
        ensure_ascii=False, indent=2))
    decision_data = {"recording": src.name, "judge": None if args.no_llm else args.judge_id,
                     "min_conf": args.min_conf, "tracks": decisions}
    if track_errors:
        decision_data["track_errors"] = track_errors
    common._write_atomic(final_dir / "decisions.json", json.dumps(
        decision_data, ensure_ascii=False, indent=2))
    if track_errors:
        log(f"{src.name}: wrote PARTIAL final from {', '.join(label for label, _ in labelled)}; "
            f"failed tracks: {', '.join(labels[k] for k in track_errors)}; continuing with remaining recordings")
        return {"_errors": track_errors}
    log(f"wrote {layout.final_txt(src)}")
    return decisions


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", type=Path, help="recording(s) and/or folder(s) of them")
    p.add_argument("--engines", default=",".join(engines.ALL_TAGS),
                   help="comma-separated engine folders to use (those with no output are ignored)")
    p.add_argument("--priority", default=",".join(engines.PRIORITY),
                   help="accuracy prior for ties/fallbacks, best first")
    p.add_argument("--judge", default="granite",
                   help=f"LLM decision maker: {', '.join(JUDGES)} or any Hugging Face causal-LM id")
    p.add_argument("--no-llm", action="store_true", help="majority/priority only, never load an LLM")
    p.add_argument("--judge-all", action="store_true",
                   help="also send regions that have a majority to the LLM (it may then overrule it)")
    p.add_argument("--min-conf", type=float, default=0.5,
                   help="minimum LLM probability to accept its pick; otherwise plurality/priority decides")
    p.add_argument("--context-words", type=int, default=14)
    p.add_argument("--max-options", type=int, default=5)
    p.add_argument("--mic-label", default="MRH")
    p.add_argument("--nvda-label", default="NVDA")
    p.add_argument("--hint-mic", default=HINTS["mic"], help="what the mic track contains (shown to the LLM)")
    p.add_argument("--hint-nvda", default=HINTS["nvda"], help="what the nvda track contains (shown to the LLM)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--offline", action="store_true",
                   help="disable Hugging Face network access; the selected judge must already be cached")
    p.add_argument("--model-cache", type=Path, default=None,
                   help="Hugging Face cache root (sets HF_HOME before loading the judge)")
    g = p.add_argument_group("device (for the LLM)")
    g.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    g.add_argument("--no-cpu-fallback", action="store_true")
    g.add_argument("--gpu-index", type=int, default=None)
    g.add_argument("--hsa-override", default=None, metavar="X.Y.Z")
    g.add_argument("--threads", type=int, default=None, help="CPU threads for the decision-making model")
    return p


def run(argv: Optional[list[str]] = None, judge_factory=None) -> int:
    args = build_parser().parse_args(argv)
    common.configure_env(args)
    args.engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    args.priority = [e.strip() for e in args.priority.split(",") if e.strip()]
    args.judge_id = JUDGES.get(args.judge, args.judge)

    holder: dict = {}

    def get_judge():
        if "j" not in holder:
            holder["j"] = (judge_factory(args) if judge_factory
                           else Judge(args.judge_id, args.device, not args.no_cpu_fallback, args.threads))
        return holder["j"]

    done = failures = 0
    for src in layout.expand_inputs(args.inputs):
        if src.suffix.lower() == ".mp4" and src.with_suffix(".mkv").exists():
            continue
        try:
            result = fuse_recording(src, args, get_judge)
            if result is not None and result.get("_errors"):
                failures += 1
            elif result is not None:
                done += 1
        except Exception as e:  # noqa: BLE001
            failures += 1
            log(f"FAILED: {src.name}: {type(e).__name__}: {e}")
            log("Traceback follows:")
            import traceback
            log(traceback.format_exc().rstrip())
            continue
    log(f"done: {done} recording(s) fused; {failures} recording(s) with errors")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run())
