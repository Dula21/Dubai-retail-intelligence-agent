"""Fresh-set check of the head-noun gate (patch 09) on the REAL catalogue.

The query set below was written AFTER the gate was designed, from products not used in the dev or held-out sets,
and is scored once. The author (the AI assistant) had already seen the earlier failures ("gold necklace",
"laptop Dell"), so absent-product queries are NOT blind to the idea: read the absent result as "does the gate do
what it was built to do", not as an independent accuracy claim. Written by the AI, not by a Gulf speaker.

Two sets, selected by the first argument (default B):
  A  the set of patch 09. Scored AS-RUN before the "for/with" fix (2/28 false rejects, 13/18 absent flagged).
     Re-running it now is POST-HOC: the fix was made after reading these results, so it proves nothing new.
  B  written before the fix was ever run on it ("for/with" phrasing, Arabic "للرجال" phrasing, qualifier-only
     absent products). This is the one to report. Score it once.

Run inside the API container (rebuild the image first: the gate lives in backend/agents/nodes/rag_node.py):
    docker compose cp eval/run_headnoun_check.py api:/app/eval/run_headnoun_check.py
    docker compose exec -e GULF_PERSIST_DIR=/tmp/chroma_gulf api python -m eval.run_headnoun_check B
Prints to the terminal only. Do not tune _NOISE / _stem / the head rule on this output.
"""
import os
import sys

MARGIN_THRESHOLD = 0.015

# (query, [accepted base products])
PRESENT_A = [
    ("linen shirt for men", ["Linen Shirt"]), ("قميص كتان", ["Linen Shirt"]),
    ("formal blazer", ["Formal Blazer"]), ("بليزر رسمي", ["Formal Blazer"]),
    ("beach kaftan", ["Beach Kaftan"]), ("palazzo pants", ["Palazzo Pants"]),
    ("printed t-shirt", ["Printed T-Shirt"]), ("ليغنز رياضي", ["Sports Leggings"]),
    ("usb-c hub", ["USB-C Hub"]), ("ring light for tiktok", ["Ring Light"]),
    ("شاشة محمولة", ["Portable Monitor"]), ("smart plug", ["Smart Plug"]),
    ("action camera", ["Action Camera"]), ("حامل تابلت", ["Tablet Stand"]),
    ("islamic wall art", ["Wall Art Islamic"]), ("storage baskets", ["Storage Baskets"]),
    ("throw blanket", ["Throw Blanket"]), ("إضاءة خيالية", ["Fairy Lights"]),
    ("rose water", ["Rose Water 500ml"]), ("مكسرات مشكلة", ["Mixed Nuts 500g"]),
    ("halawa pistachio", ["Halawa Pistachio"]), ("sumac", ["Sumac Spice 150g"]),
    ("micellar water", ["Micellar Water"]), ("حناء", ["Henna Powder"]),
    ("lip gloss", ["Lip Gloss Set"]), ("قلم حواجب", ["Brow Pencil"]),
    ("natural soap", ["Natural Soap Set"]), ("كريم تفتيح", ["Whitening Cream"]),
]
# Set A absent. Products the catalogue should not have. "ساعة رولكس" and "سجادة يوغا" share their FIRST word with a real product
# (ساعة ذكية, سجادة صلاة): the head-noun gate is expected to MISS those two. They are here on purpose.
ABSENT_A = ["diamond ring", "iphone", "office chair", "yoga mat", "sunglasses", "wedding dress", "refrigerator",
          "gaming console", "vacuum cleaner", "leather wallet", "خاتم الماس", "ايفون", "كرسي مكتب", "ثلاجة",
          "نظارة شمسية", "حذاء رياضي", "ساعة رولكس", "سجادة يوغا"]


# ── Set B: written before the phrase fix was run on it ─────────────────────────
PRESENT_B = [
    ("perfume gift set for her", ["Perfume Gift Set"]), ("oud perfume for men", ["Oud Perfume 50ml"]),
    ("medjool dates for iftar", ["Medjool Dates 1kg"]), ("kandura for eid", ["Kandura White"]),
    ("abaya with embroidery", ["Embroidered Abaya"]), ("coffee set for guests", ["Arabic Coffee Set", "Arabic Coffee Blend"]),
    ("wireless charger for iphone", ["Wireless Charger"]), ("gaming headset with mic", ["Gaming Headset"]),
    ("dress for summer", ["Summer Dress"]), ("scented candles for home", ["Scented Candles Set"]),
    ("hair mask for dry hair", ["Hair Mask Argan"]), ("throw blanket for winter", ["Throw Blanket"]),
    ("طقم قهوة للضيوف", ["Arabic Coffee Set"]), ("عطر للرجال", ["Oud Perfume 50ml", "Perfume Gift Set"]),
    ("ساعة ذكية مع مراقبة النوم", ["Smart Watch"]), ("شاحن لاسلكي للجوال", ["Wireless Charger"]),
    ("فانوس للديكور", ["Ramadan Lantern"]), ("كريم للوجه", ["Rose Face Cream", "Whitening Cream"]),
    ("سماعات للألعاب", ["Gaming Headset"]), ("saffron", ["Saffron Premium 5g"]),
    ("karak tea", ["Karak Tea Blend"]), ("tablet stand", ["Tablet Stand"]),
]
# Absent. Three share a noun with a real product ("black leather jacket", "tv stand", "ساعة ذهبية"): the gate is
# expected to MISS them, they are here to keep the limit visible.
ABSENT_B = ["running shoes for men", "handbag for women", "microwave oven", "football", "winter gloves",
            "bed sheet set", "black leather jacket", "tv stand", "حقيبة يد للنساء", "حذاء للرجال", "فرن ميكروويف",
            "كرة قدم", "طابعة", "ميزان مطبخ", "ساعة ذهبية"]
SETS = {"A": (PRESENT_A, ABSENT_A, "POST-HOC (gate changed after reading these results)"),
        "B": (PRESENT_B, ABSENT_B, "FRESH (written before the phrase fix was run on it)")}


def _quiet() -> None:
    """The retrieval stack logs every query to stdout, which buried the result last time."""
    import logging
    import structlog
    logging.disable(logging.CRITICAL)
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.CRITICAL))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    which = (sys.argv[1] if len(sys.argv) > 1 else "B").upper()
    if which not in SETS:
        raise SystemExit("usage: python -m eval.run_headnoun_check [A|B]")
    PRESENT, ABSENT, label = SETS[which]
    _quiet()
    from backend.agents.nodes.rag_node import head_noun_match, _head_nouns
    from backend.rag.retriever import RetailRetriever
    from eval.run_baseline_v2 import CATALOGUE_CSV, PERSIST_DIR, build_groups
    from eval.run_gulf_heldout import QUERIES as H
    from eval.run_gulf_test import QUERIES as DEV
    _quiet()   # importing the app may re-configure logging

    rt = RetailRetriever(CATALOGUE_CSV, None, os.environ.get("GULF_PERSIST_DIR", PERSIST_DIR))
    rt.initialize()
    bases, groups = build_groups(rt.loader.load_catalogue())
    info = {b[0]: {"name_en": b[0], "name_ar": b[1], "category": b[2]} for b in bases}
    unknown = [t for _, ts in PRESENT for t in ts if t not in info]
    if unknown:
        raise SystemExit(f"Unknown base products: {unknown}")
    seen_before = {q for _, q, _ in DEV} | {q for _, q, _ in H}
    sku2base = {sku: key[1] for key, skus in groups.items() for sku in skus}

    def ranked(text):
        seen = {}
        for r in rt.vector_store.query(text, n_results=20, min_confidence=-1.0):
            b = sku2base.get(r["sku_id"])
            if b and b not in seen:
                seen[b] = r["similarity_score"]
        return list(seen.items())

    def judge(q):
        rk = ranked(q)
        m = rk[0][1] - rk[1][1] if len(rk) > 1 else 0.0
        return rk[0][0], m, head_noun_match(q, info[rk[0][0]]), _head_nouns(q)

    print(f"\n##### HEAD-NOUN CHECK, SET {which}: {label}")
    print(f"present={len(PRESENT)} absent={len(ABSENT)} | queries already in older sets: "
          f"{[q for q, _ in PRESENT if q in seen_before] + [q for q in ABSENT if q in seen_before] or 'none'}")
    ok = [(q, ts) + judge(q) for q, ts in PRESENT]
    correct = [r for r in ok if r[2] in r[1]]
    rej = [r for r in correct if r[4] is False]
    wrong = [r for r in ok if r[2] not in r[1]]
    print(f"\nPRESENT: top-1 correct {len(correct)}/{len(ok)}")
    print(f"  false rejects (correct answer the gate blocks): {len(rej)}/{len(correct)}")
    for q, ts, top, m, g, h in rej:
        print(f"    {q!r} heads={h} top1={top}")
    print(f"  wrong top-1: {len(wrong)}; gate flags {sum(r[4] is False for r in wrong)} of them")
    for q, ts, top, m, g, h in wrong:
        print(f"    {q!r} want {ts} got {top} margin={m:.3f} gate={g}")
    ab = [(q,) + judge(q) for q in ABSENT]
    slip = [r for r in ab if r[2] >= MARGIN_THRESHOLD]
    print(f"\nABSENT n={len(ab)}")
    print(f"  confident wrong product under the margin rule alone (margin>={MARGIN_THRESHOLD}): {len(slip)}/{len(ab)}")
    print(f"    of those, flagged by the head-noun gate: {sum(r[3] is False for r in slip)}/{len(slip)}")
    print(f"  all absent flagged by the gate (includes ones the margin+entity rule already caught): "
          f"{sum(r[3] is False for r in ab)}/{len(ab)}")
    for q, top, m, g, h in ab:
        print(f"    {q:<26} top1={top:<22} margin={m:.3f} heads={h} gate={g}")
    print("\nReport these counts as printed. Do not edit the gate and re-run to improve them.")


if __name__ == "__main__":
    main()
