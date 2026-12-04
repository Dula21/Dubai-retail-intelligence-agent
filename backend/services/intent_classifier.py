"""
services/intent_classifier.py
------------------------------
Lightweight rule-based intent classifier and language detector.

Engineering decision: rule-based over LLM-based routing.
Using an LLM as the primary router introduces two problems at free-tier scale:
  1. Latency: adds a full Groq round-trip before the actual work starts
  2. Inconsistency: LLM classifiers can drift on edge cases without versioning

Rule-based is deterministic, instant, and testable. At SME scale (hundreds of
SKUs, dozens of daily queries) a keyword matcher is entirely sufficient.

Next architectural step at scale: replace with a fine-tuned small classifier
(DistilBERT or similar) when query volume justifies the training cost and when
Gulf Arabic dialect intent patterns need proper handling.

Field-type fallback split (per architecture principles):
  - "reorder" and "analysis" intents → factual field path → hard fallback
  - "search" and "trend" intents → narrative field path → partial synthesis allowed
"""

from __future__ import annotations
from .event_aliases import is_event_planning_query

import re
import structlog

logger = structlog.get_logger(__name__)

# ── Intent keyword sets ────────────────────────────────────────────────────────

REORDER_KEYWORDS_EN = {
    "reorder", "stock", "inventory", "replenish", "run out", "runout",
    "low stock", "out of stock", "order more", "restock", "units left",
    "how many left", "running low", "need more", "shortage",
}

# Arabic matching (Phase 4). The old rule was a substring test on raw text, which (1) missed Gulf wording and
# (2) treated the bare word "طلب" as "reorder", so "أبغى أطلب عباية" (a shopping request) went down the reorder path.
# Now: text is normalised (diacritics, alef/ya/ta-marbuta/hamza forms), words are matched whole with an optional
# one-letter prefix and "ال", and a reorder needs a STOCK-STATE word, not just the verb "to order".
# Stems below are written in normalised form. Modern Standard + Gulf vocabulary; not reviewed by a native Gulf speaker.
_AR_MARKS = re.compile(r"[ً-ْـ]")
_AR_CLITIC = re.compile(r"^(?:[وفبلك]?(?:ال)?|لل)")


def normalize_arabic(text: str) -> str:
    t = _AR_MARKS.sub("", (text or "").lower())
    t = re.sub("[أإآ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه")
    return t.replace("ئ", "ي").replace("ؤ", "و").replace("ء", "ي")


def _ar_words(text: str) -> list[str]:
    """Normalised Arabic words, each with its attached prefix (و ف ب ل ك, ال) removed."""
    out = []
    for w in re.findall(r"[\u0600-\u06FF]+", normalize_arabic(text)):
        out.append(w)                       # as written: "بغيت" and "ودي" start with a letter that is also a prefix
        bare = _AR_CLITIC.sub("", w)
        if bare and bare != w:
            out.append(bare)
    return out


def _ar_stem_hit(words: list[str], stems: tuple[str, ...]) -> bool:
    """A word starts with a stem, or with a one-letter verb prefix (ي ت ن ا) plus the stem (يخلص, تخلص)."""
    stems = tuple(normalize_arabic(s) for s in stems)      # stems get the same normalisation as the text (اداء -> اداي)
    return any(w.startswith(s) or (len(w) > len(s) and w[0] in "يتنا" and w[1:].startswith(s))
               for w in words for s in stems)


def _ar_phrase_hit(text: str, patterns: tuple[str, ...]) -> bool:
    n = normalize_arabic(text)
    return any(re.search(p, n) for p in patterns)


# Stock-state words: stock, running out, remaining, shortage.
REORDER_STEMS_AR = ("مخزون", "مخزن", "نفاد", "نفد", "نفذ", "خلص", "نقص", "ناقص", "باقي", "تبقي", "متبقي", "احتياطي",
                    "منخفض", "وحدات")
REORDER_PATTERNS_AR = (
    r"اعاد[هة]? (?:طلب|تخزين)", r"اعيد (?:طلب|تخزين)", r"(?:ازيد|نزيد|زيد) (?:المخزون|مخزون)", r"(?<!\w)(?:كم|جم|شحال|ايش|وش)\s+(?:وحده|قطعه|قطع|حبه|حبات|عندي|باقي|تبقي)",
    r"(?:قارب|قرب)\w*\s+(?:يخلص|تخلص|خلص|ينفد|تنفد)", r"كميه",
)
ANALYSIS_STEMS_AR = ("تحليل", "حلل", "ليش", "ليه", "لماذا", "اداء", "مقارنه", "قارن", "سبب", "تفسير", "بطيء", "بطي",
                     "ضعيف", "نازل", "متراجع", "تراجع")
ANALYSIS_PATTERNS_AR = (r"ما (?:تتباع|تنباع|تتباع|يتباع|ينباع)", r"مو\s+(?:مباع|يتباع)")
TREND_STEMS_AR = ("رايج", "شعبي", "توقع", "موسم", "رمضان", "اليوم الوطني", "عيد", "ارتفاع", "اتجاه", "ترند", "رواج")
TREND_PATTERNS_AR = (r"(?:اكثر|اعلي|افضل)\s+(?:مبيعا|طلب|الطلب|مبيع)", r"دي اس اف", r"اليوم الوطني", r"(?<!\w)طلب\b")

# "I want / do you have / show me": a shopping request. It is a product search unless a stock-state, analysis or
# planning signal says otherwise. ("أبغى أطلب عباية": the verb "order" here means "buy".)
SHOPPING_STEMS_AR = ("ابي", "ابغي", "ابغ", "بغيت", "ودي", "وريني", "ورني", "عندكم", "عندك", "ابا", "بغي", "ابحث", "اشتري")

ANALYSIS_KEYWORDS_EN = {
    "underperform", "why", "analysis", "analyse", "analyze", "compare",
    "performance", "reason", "insight", "explain", "versus", "vs",
    "benchmark", "poor", "slow", "not selling", "weak",
}


TREND_KEYWORDS_EN = {
    "trending", "popular", "demand", "forecast", "predict", "upcoming",
    "season", "ramadan", "dsf", "national day", "eid", "surge", "spike",
    "what's hot", "best sellers",
}



def classify_intent(query: str) -> str:
    """
    Classify query intent using keyword matching.

    Returns one of: "reorder" | "analysis" | "trend" | "search"

    Priority order: reorder > analysis > trend > search (default).
    Reorder is highest priority because it triggers the most expensive
    node path (sales + inventory + seasonality) and we want to avoid
    running that path unnecessarily.

    Args:
        query: Raw user query string (Arabic, English, or mixed)

    Returns:
        Intent label string
    """
    q_lower = query.lower().strip()
    if is_event_planning_query(query):
        return "event_planning"

    # Check reorder signals
    ar_words = _ar_words(query)
    if any(k in q_lower for k in REORDER_KEYWORDS_EN) or \
       _ar_stem_hit(ar_words, REORDER_STEMS_AR) or _ar_phrase_hit(query, REORDER_PATTERNS_AR):
        logger.debug("intent_classified", intent="reorder", query=q_lower[:50])
        return "reorder"

    # Check analysis signals
    if any(k in q_lower for k in ANALYSIS_KEYWORDS_EN) or \
       _ar_stem_hit(ar_words, ANALYSIS_STEMS_AR) or _ar_phrase_hit(query, ANALYSIS_PATTERNS_AR):
        logger.debug("intent_classified", intent="analysis", query=q_lower[:50])
        return "analysis"

    # Check trend signals
    if _ar_stem_hit(ar_words, SHOPPING_STEMS_AR) and not _ar_phrase_hit(query, TREND_PATTERNS_AR[:1]):
        logger.debug("intent_classified", intent="search", query=q_lower[:50])
        return "search"

    if any(k in q_lower for k in TREND_KEYWORDS_EN) or \
       _ar_stem_hit(ar_words, TREND_STEMS_AR) or _ar_phrase_hit(query, TREND_PATTERNS_AR):
        logger.debug("intent_classified", intent="trend", query=q_lower[:50])
        return "trend"

    # Default: treat as product search
    logger.debug("intent_classified", intent="search", query=q_lower[:50])
    return "search"


def is_factual_intent(intent: str) -> bool:
    """
    Returns True for intents that require hard fallback (no partial answers).

    Factual intents: reorder, analysis
    Narrative intents: search, trend

    Engineering decision (field-type fallback split):
    A wrong reorder quantity is unrecoverable — a retailer acts on it
    immediately. A partial trend summary can be reviewed and is still useful.
    """
    return intent in ("reorder", "analysis")


def detect_language(query: str) -> str:
    """
    Detect query language by Arabic Unicode block character ratio.

    Arabic Unicode block: U+0600–U+06FF covers Modern Standard Arabic
    and Gulf Arabic dialects. Persian/Urdu share this block but are
    uncommon in UAE retail contexts — acceptable approximation at this scale.

    Returns: "ar" | "en" | "mixed"
    """
    if not query:
        return "en"

    arabic_chars = sum(1 for c in query if "\u0600" <= c <= "\u06ff")
    total_alpha = sum(1 for c in query if c.isalpha())

    if total_alpha == 0:
        return "en"

    ratio = arabic_chars / total_alpha

    if ratio > 0.6:
        return "ar"
    if ratio > 0.1:
        return "mixed"
    return "en"


def extract_sku_references(query: str) -> list[str]:
    """
    Extract explicit SKU references from a query.

    Pattern: SKU- or sku- followed by alphanumeric characters.
    Used by the RAG node to check whether a queried entity is present
    in retrieved chunks (margin-based routing entity check).

    Example: "why is SKU-4421 underperforming" → ["SKU-4421"]
    """
    pattern = re.compile(r"\bsku[-_]?(\w+)\b", re.IGNORECASE)
    matches = pattern.findall(query)
    return [f"SKU-{m.upper()}" for m in matches]
