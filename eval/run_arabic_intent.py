"""Score intent routing and price parsing on eval/arabic_heldout.json (and the dev probe).

Run from the repo root:   python -m eval.run_arabic_intent
Needs only the rule-based classifier: no model, no Groq, no database.
Do NOT tune rules against the held-out file: tune on eval/arabic_dev.json, score the held-out set once per release.
"""
import hashlib
import json
import logging
import sys
from pathlib import Path

import structlog

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.ERROR))
from services.intent_classifier import classify_intent  # noqa: E402

try:
    from services.price_parser import extract_price_range  # noqa: E402
except ImportError:  # baseline: the parser does not exist yet
    extract_price_range = lambda q: (None, None)  # noqa: E731


def score(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    intent_miss = [(w, g, q) for w, q in data["intent"] if (g := classify_intent(q)) != w]
    price = data.get("price", [])
    price_miss = [(lo, hi, extract_price_range(q), q) for q, lo, hi in price if extract_price_range(q) != (lo, hi)]
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:12],
            "intent": f"{len(data['intent']) - len(intent_miss)}/{len(data['intent'])}",
            "price": f"{len(price) - len(price_miss)}/{len(price)}" if price else "n/a",
            "intent_miss": intent_miss, "price_miss": price_miss}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for name in ("arabic_dev.json", "arabic_heldout.json", "arabic_heldout_b.json"):
        p = Path(__file__).parent / name
        if p.exists():
            r = score(p)
            print(f"{r['file']} (sha256 {r['sha256']}): intent {r['intent']}, price {r['price']}")
            for m in r["intent_miss"]:
                print("  intent MISS want=%s got=%s  %s" % m)
            for m in r["price_miss"]:
                print("  price  MISS want=%s,%s got=%s  %s" % m)
