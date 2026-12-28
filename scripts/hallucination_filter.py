"""Deterministic transcript-artifact filtering; deliberately independent of the LLM judge."""
from __future__ import annotations

import re
from pathlib import Path

_TOKEN = re.compile(r"[\\w']+", re.UNICODE)
_CHAR_RUN = re.compile(r"(.)\\1{11,}", re.UNICODE)
_WORD_RUN = re.compile(r"\\b([\\w']+)(?:[\\s,;:.-]+\\1){3,}\\b", re.IGNORECASE)
_PHRASE_RUN = re.compile(
    r"\\b((?:[\\w']+[\\s,;:.-]+){1,5}[\\w']+)(?:[\\s,;:.-]+\\1){2,}\\b",
    re.IGNORECASE,
)


def _dictionary_terms(path: Path | None) -> set[str]:
    if not path or not path.is_file():
        return set()
    terms = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.split("#", 1)[0].strip().casefold()
        if line:
            terms.update(t.casefold() for t in _TOKEN.findall(line))
    return terms


def detect_segment(text: str, dictionary_terms: set[str] | None = None) -> list[str]:
    """Return deterministic reasons for high-confidence transcript artifacts.

    The dictionary test requires a dense list-like dump of many distinct vocabulary terms;
    ordinary use of a single dictionary word is never enough to trigger it.
    """
    reasons = []
    if _CHAR_RUN.search(text):
        reasons.append("long_repeated_character_run")
    if _WORD_RUN.search(text):
        reasons.append("repeated_word")
    if _PHRASE_RUN.search(text):
        reasons.append("repeated_phrase")
    terms = dictionary_terms or set()
    tokens = [t.casefold() for t in _TOKEN.findall(text)]
    if terms and len(tokens) >= 8:
        hits = sum(t in terms for t in tokens)
        unique_hits = len({t for t in tokens if t in terms})
        # A dense, list-like dump of dictionary vocabulary is unlike normal speech.
        list_like = text.count(",") + text.count(";") >= 3 or len(tokens) >= 18
        if list_like and unique_hits >= 8 and hits / max(1, len(tokens)) >= 0.65:
            reasons.append("dictionary_echo")
    return reasons


def inspect_segments(segs: list[tuple[int, int, str]], dictionary_path: Path | None = None):
    terms = _dictionary_terms(dictionary_path)
    findings = {}
    for i, (start, end, text) in enumerate(segs):
        reasons = detect_segment(text, terms)
        if reasons:
            findings[i] = {"start_ms": start, "end_ms": end, "text": text, "reasons": reasons}
    return findings
