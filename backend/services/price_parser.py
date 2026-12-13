"""
services/price_parser.py
-------------------------
Pull an AED price limit out of a query, in English or Arabic ("under AED 200", "أقل من ٢٠٠ درهم").

Why: the Phase 1 deliverable is "show me all summer dresses under AED 200", but the limit was only honoured when a
caller sent the `max_price_aed` field; the words in the query were just embedded, so a 350 AED dress could be returned.
Rule-based on purpose (principle 6): a price limit is structured, so it goes to a metadata filter, not to the embedding.

A number counts as a price only when a comparator word comes with it (under, above, between, أقل من, فوق ...). A bare
number is not a price ("عطر 200 مل", "65W charger"), and a number followed by a unit is never a price.
Returns (min_price, max_price); either may be None.
"""

from __future__ import annotations

import re

_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ARABIC_MARKS = re.compile(r"[ً-ْـ]")

_NUM = r"(\d[\d,]*(?:\.\d+)?)"
_CUR = r"(?:aed|dhs?|dirhams?|درهم|دراهم|د\.ا)?"
# A number followed by a unit is a size, power or capacity, not a price.
_NOT_UNIT = r"(?!\s*(?:ml|مل|gb|tb|w\b|kg|g\b|cm|mm|mah|inch|in\b|وات|كغ|جم|سم|لتر|l\b|%))"
_N = rf"{_CUR}\s*{_NUM}(?!\d){_NOT_UNIT}"

_RANGE = re.compile(rf"(?:between|from|من|بين)\s*{_N}\s*(?:to|and|-|–|الي|و)\s*{_N}")
_MAX = re.compile(
    r"(?:under|below|less than|up to|upto|at most|max(?:imum)?|within|cheaper than|not more than|no more than|"
    r"تحت|اقل من|بااقل من|باقل من|ما (?:يزيد|تزيد|يتعدي|تتعدي) عن|لا (?:يزيد|تزيد) عن|بحد اقصي|حد اقصي)\s*" + _N)
_MIN = re.compile(
    r"(?:over|above|more than|at least|starting (?:at|from)|min(?:imum)?|"
    r"فوق|اكثر من|باكثر من|علي الاقل|ابتداء من)\s*" + _N)


def _normalise(text: str) -> str:
    t = _ARABIC_MARKS.sub("", (text or "").lower().translate(_DIGITS))
    t = re.sub("[أإآ]", "ا", t)
    return t.replace("ى", "ي").replace("ة", "ه")


def _value(raw: str) -> float | None:
    try:
        return float(raw.replace(",", ""))
    except ValueError:
        return None


def extract_price_range(query: str) -> tuple[float | None, float | None]:
    """(min_price, max_price) in AED found in the query; (None, None) when it states no price limit."""
    q = _normalise(query)
    m = _RANGE.search(q)
    if m:
        lo, hi = _value(m.group(1)), _value(m.group(2))
        if lo is not None and hi is not None:
            return (min(lo, hi), max(lo, hi))
    hi = lo = None
    m = _MAX.search(q)
    if m:
        hi = _value(m.group(1))
    m = _MIN.search(q)
    if m:
        lo = _value(m.group(1))
    return (lo, hi)
