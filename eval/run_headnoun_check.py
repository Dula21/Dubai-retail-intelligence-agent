"""Fresh-set check of the head-noun gate (patch 09) on the REAL catalogue.

The query set below was written AFTER the gate was designed, from products not used in the dev or held-out sets,
and is scored once. The author (the AI assistant) had already seen the earlier failures ("gold necklace",
"laptop Dell"), so absent-product queries are NOT blind to the idea: read the absent result as "does the gate do
what it was built to do", not as an independent accuracy claim. Written by the AI, not by a Gulf speaker.

Run inside the API container:
    docker compose cp eval/run_headnoun_check.py api:/app/eval/run_headnoun_check.py
    docker compose exec -e GULF_PERSIST_DIR=/tmp/chroma_gulf api python -m eval.run_headnoun_check
Prints to the terminal only. Do not tune _NOISE / _stem / the head rule on this output.
"""
import os
import sys

MARGIN_THRESHOLD = 0.015

# (query, [accepted base products])
PRESENT = [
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
# Products the catalogue should not have. "ساعة رولكس" and "سجادة يوغا" share their FIRST word with a real product
# (ساعة ذكية, سجادة صلاة): the head-noun gate is expected to MISS those two. They are here on purpose.
ABSENT = ["diamond ring", "iphone", "office chair", "yoga mat", "sunglasses", "wedding dress", "refrigerator",
          "gaming console", "vacuum cleaner", "leather wallet", "خاتم الماس", "ايفون", "كرسي مكتب", "ثلاجة",
          "نظارة شمسية", "حذاء رياضي", "ساعة رولكس", "سجادة يوغا"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.agents.nodes.rag_node import head_noun_match, _head_nouns
    from backend.rag.retriever import RetailRetriever
    from eval.run_baseline_v2 import CATALOGUE_CSV, PERSIST_DIR, build_groups
    from eval.run_gulf_heldout import QUERIES as H
    from eval.run_gulf_test import QUERIES as DEV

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

    print(f"FRESH SET present={len(PRESENT)} absent={len(ABSENT)} | already used in earlier sets: "
          f"{[q for q, _ in PRESENT if q in seen_before] or 'none'}")
    ok = [(q, ts) + judge(q) for q, ts in PRESENT]
    correct = [r for r in ok if r[2] in r[1]]
    print(f"\n=== PRESENT: top-1 correct {len(correct)}/{len(ok)} ===")
    rej = [r for r in correct if r[4] is False]
    print(f"correct answers the gate would REJECT (false rejects): {len(rej)}/{len(correct)}")
    for q, ts, top, m, g, h in rej:
        print(f"  {q!r} heads={h} top1={top}")
    wrong = [r for r in ok if r[2] not in r[1]]
    print(f"wrong top-1 among present queries: {len(wrong)}; gate catches {sum(r[4] is False for r in wrong)}")
    for q, ts, top, m, g, h in wrong:
        print(f"  {q!r} want {ts} got {top} margin={m:.3f} gate={g}")
    print(f"\n=== ABSENT (n={len(ABSENT)}): old rule = margin>={MARGIN_THRESHOLD} lets it through; new = head-noun gate ===")
    ab = [(q,) + judge(q) for q in ABSENT]
    slip_old = [r for r in ab if r[2] >= MARGIN_THRESHOLD]
    caught_new = [r for r in ab if r[3] is False]
    print(f"confident wrong product under the old margin rule: {len(slip_old)}/{len(ab)}")
    print(f"caught by head-noun gate: {len(caught_new)}/{len(ab)}")
    for q, top, m, g, h in ab:
        print(f"  {q:<18} top1={top:<24} margin={m:.3f} heads={h} gate={g}")
    print("\nReport counts with the numbers as printed. Do not edit the gate and re-run to improve them.")


if __name__ == "__main__":
    main()
