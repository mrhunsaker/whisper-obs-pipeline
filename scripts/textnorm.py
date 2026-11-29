"""Word normalisation shared by compare_models.py and fuse_transcripts.py.

One unit = one whitespace token. Two transcripts agree on a unit when their normalised
forms are equal: case, punctuation and hyphens are ignored, small numbers are spelled out
("1" == "one"), and a few spelling variants are folded together.
"""
from __future__ import annotations

import re
import unicodedata

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy",
         8: "eighty", 9: "ninety"}
_VARIANTS = {"ok": "okay", "alright": "allright", "ive": "i've"}


def _small_number(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (_ONES[ones] if ones else "")  # 21 -> "twentyone": still ONE unit


def norm_token(tok: str) -> str:
    t = unicodedata.normalize("NFKC", tok).lower().replace("\u2019", "'")
    t = re.sub(r"<[^>]+>", "", t)
    t = t.replace("-", "")                 # "well-known" == "wellknown" (a single unit)
    t = re.sub(r"[^\w']", "", t).strip("'")
    if t.isdigit() and len(t) <= 2:
        t = _small_number(int(t))
    return _VARIANTS.get(t, t)


def norm_text(text: str) -> str:
    return " ".join(w for w in (norm_token(t) for t in text.split()) if w)


class Unit:
    __slots__ = ("norm", "surface", "seg")

    def __init__(self, norm: str, surface: str, seg: int):
        self.norm, self.surface, self.seg = norm, surface, seg


def units_from_segments(texts: list[str]) -> list[Unit]:
    """Tokens of every segment as Units. Tokens that normalise to nothing (a lone dash,
    quotes) are glued onto the neighbouring word's surface text instead of being compared."""
    units: list[Unit] = []
    pending = ""
    for si, text in enumerate(texts):
        for tok in text.split():
            n = norm_token(tok)
            if not n:
                if units:
                    units[-1].surface += " " + tok
                else:
                    pending += tok + " "
                continue
            units.append(Unit(n, pending + tok, si))
            pending = ""
    return units
