"""Held-out check of the retrieval margin threshold (0.015) on the REAL catalogue.

The 0.015 was read off the 59 queries in eval/run_gulf_test.py, so re-running that script only reproduces the same
numbers. This file has NEW queries, written before any score was seen and never used to pick a threshold.
Written by the AI assistant, not by a Gulf speaker: still optimistic, still not "full dialect support".

Run inside the API container (it needs the embedding model and data/synthetic/product_catalogue.csv):
    docker compose cp eval/run_gulf_heldout.py api:/app/eval/run_gulf_heldout.py
    docker compose exec -e GULF_PERSIST_DIR=/tmp/chroma_gulf api python -m eval.run_gulf_heldout
GULF_PERSIST_DIR keeps this run on its own throw-away index, so the live .chroma_db is not touched.
Everything is printed to the terminal; nothing is written to disk.
"""
import os
import sys

THRESHOLDS = (0.005, 0.01, 0.015, 0.02, 0.03)

# Dev reference, computed from the tracked eval/gulf_results.json (59 queries + 16 absent): the numbers 0.015 was chosen on.
DEV_REF = {"n": 59, "hit@1": 0.932, "wrong_or_absent": 20,
           "margin": {0.01: (0.782, 0.9), 0.015: (0.673, 0.9), 0.02: (0.618, 0.95)}}   # threshold: (correct kept, wrong caught)

# (kind, query, [accepted base products]). Base-product names are the ones eval/run_gulf_test.py already uses.
QUERIES = [
    ("gulf", "عطر عود", ["Oud Perfume 50ml"]),
    ("gulf", "بخور عود", ["Oud Incense Set"]),
    ("gulf", "دلة قهوة نحاس", ["Copper Dallah"]),
    ("gulf", "قهوة عربية بالهيل", ["Arabic Coffee Blend", "Arabic Coffee Set"]),
    ("gulf", "تمر مجدول", ["Medjool Dates 1kg"]),
    ("gulf", "زعفران", ["Saffron Premium 5g"]),
    ("gulf", "هيل", ["Cardamom Pods 100g"]),
    ("gulf", "شاي كرك", ["Karak Tea Blend"]),
    ("gulf", "سمن بلدي", ["Ghee Premium 500g"]),
    ("gulf", "حليب ناقة مجفف", ["Camel Milk Powder"]),
    ("gulf", "دبس رمان", ["Pomegranate Molasses"]),
    ("gulf", "زيت حبة البركة", ["Blackseed Oil"]),
    ("gulf", "فانوس رمضان", ["Ramadan Lantern"]),
    ("gulf", "سجادة صلاة", ["Prayer Mat Premium"]),
    ("gulf", "شموع معطرة", ["Scented Candles Set"]),
    ("gulf", "مخدات ديكور", ["Decorative Cushions"]),
    ("gulf", "معطر جو عود", ["Air Freshener Oud"]),
    ("gulf", "كحل عيون", ["Kohl Eyeliner"]),
    ("gulf", "كريم وجه بالورد", ["Rose Face Cream"]),
    ("gulf", "سيروم فيتامين سي", ["Vitamin C Serum"]),
    ("gulf", "ماسك شعر", ["Hair Mask Argan"]),
    ("gulf", "طقم هدية عطور", ["Perfume Gift Set"]),
    ("gulf", "شاحن لاسلكي", ["Wireless Charger"]),
    ("gulf", "كاميرا ويب", ["Webcam HD"]),
    ("gulf", "ستاند لابتوب", ["Laptop Stand"]),
    ("gulf", "سماعة ألعاب", ["Gaming Headset"]),
    ("gulf", "ساعة ذكية", ["Smart Watch"]),
    ("gulf", "مكبر صوت بلوتوث", ["Bluetooth Speaker"]),
    ("gulf", "عباية سوداء", ["Abaya Classic", "Embroidered Abaya"]),
    ("gulf", "ثوب أبيض", ["Kandura White"]),
    ("gulf", "معطف شتوي", ["Winter Coat"]),
    ("gulf", "تنورة ماكسي", ["Maxi Skirt"]),
    ("gulf", "جينز", ["Casual Jeans"]),
    ("gulf", "جاكيت جينز", ["Denim Jacket"]),
    ("gulf", "مايوه محتشم", ["Modest Swimwear"]),
    ("cs", "Oud perfume ريحة قوية", ["Oud Perfume 50ml"]),
    ("cs", "wireless earbuds رخيصة", ["Wireless Earbuds"]),
    ("cs", "power bank صغير", ["Power Bank 20000mAh"]),
    ("cs", "phone case شفاف", ["Phone Case Premium"]),
    ("cs", "summer dress طويل", ["Summer Dress"]),
    ("cs", "قهوة arabic", ["Arabic Coffee Blend", "Arabic Coffee Set"]),
    ("cs", "Ramadan فانوس", ["Ramadan Lantern"]),
    ("cs", "saffron أصلي", ["Saffron Premium 5g"]),
    ("spell", "كندوره بيضا", ["Kandura White"]),
    ("spell", "دبس الرمان", ["Pomegranate Molasses"]),
    ("spell", "طحينة", ["Tahini Paste"]),
    ("spell", "سماعه بلوتوث", ["Wireless Earbuds", "Gaming Headset"]),
]
# Products the catalogue should NOT have. If one turns out to exist, the top-3 printed below will show it: ignore that pair.
ABSENT = [("gold necklace", "عقد ذهب"), ("laptop Dell", "لابتوب ديل"), ("washing machine", "غسالة"),
          ("baby stroller", "عربة اطفال"), ("tennis racket", "مضرب تنس"), ("air conditioner", "مكيف هواء"),
          ("protein powder", "بروتين رياضي"), ("sofa", "كنبة"), ("drone", "طائرة درون"), ("bicycle", "دراجة هوائية")]


def mean(xs):
    return round(sum(xs) / len(xs), 3) if xs else None


def margin(rk):
    return round(rk[0][1] - rk[1][1], 4) if len(rk) >= 2 else 0.0


def evaluate(ranked, queries=QUERIES, absent=ABSENT):
    """ranked(text) -> [(base_product, score), ...] best first. Returns the numbers the report prints."""
    results = []
    for kind, text, targets in queries:
        rk = ranked(text)
        results.append({"kind": kind, "query": text, "targets": targets, "ranked": rk[:3], "ok1": rk[0][0] in targets,
                        "ok3": any(b in targets for b, _ in rk[:3]), "score": rk[0][1], "margin": margin(rk)})
    ab = []
    for pair in absent:
        for text in pair:
            rk = ranked(text)
            ab.append({"query": text, "ranked": rk[:3], "score": rk[0][1], "margin": margin(rk)})
    good = [r for r in results if r["ok1"]]
    bad = [r for r in results if not r["ok1"]] + ab
    table = {t: (mean([float(r["margin"] >= t) for r in good]), mean([float(r["margin"] < t) for r in bad])) for t in THRESHOLDS}
    return {"results": results, "absent": ab, "good": good, "bad": bad, "table": table}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from backend.rag.retriever import RetailRetriever
    from eval.run_baseline_v2 import CATALOGUE_CSV, PERSIST_DIR, build_groups
    from eval.run_gulf_test import QUERIES as DEV

    persist = os.environ.get("GULF_PERSIST_DIR", PERSIST_DIR)
    rt = RetailRetriever(CATALOGUE_CSV, None, persist)
    rt.initialize()
    catalogue = rt.loader.load_catalogue()
    bases, groups = build_groups(catalogue)
    names = {b[0] for b in bases}
    unknown = [(t, q) for _, q, ts in QUERIES for t in ts if t not in names]
    if unknown:
        raise SystemExit(f"Unknown base product names (not in this catalogue): {unknown}")
    dev_texts = {q for _, q, _ in DEV}
    overlap = [q for _, q, _ in QUERIES if q in dev_texts]
    sku2base = {sku: key[1] for key, skus in groups.items() for sku in skus}

    def ranked(text):
        res = rt.vector_store.query(text, n_results=20, min_confidence=-1.0)     # gate OFF, variants collapsed
        seen = {}
        for r in res:
            b = sku2base.get(r["sku_id"])
            if b and b not in seen:
                seen[b] = r["similarity_score"]
        return list(seen.items())

    out = evaluate(ranked, [q for q in QUERIES if q[1] not in dev_texts])
    res, good, bad = out["results"], out["good"], out["bad"]
    print(f"HELD-OUT queries={len(res)} absent={len(out['absent'])} | model={rt.embedding_mgr.config.model_name} "
          f"| queries also in the dev set (skipped): {overlap or 'none'}")
    print("\n=== ACCURACY (top-1 product / any of top-3) ===")
    for kind in ("gulf", "cs", "spell", None):
        rs = [r for r in res if kind is None or r["kind"] == kind]
        print(f"{(kind or 'ALL'):<6} n={len(rs):<3} hit@1={mean([float(r['ok1']) for r in rs])}  hit@3={mean([float(r['ok3']) for r in rs])}")
    print(f"dev reference: n={DEV_REF['n']} hit@1={DEV_REF['hit@1']}")
    print("\n=== MISSES (top-1 not accepted) ===")
    for r in res:
        if not r["ok1"]:
            print(f"  [{r['kind']}] {r['query']}  want {r['targets']}  got: " + " | ".join(f"{b} {s}" for b, s in r["ranked"]))
    print("\n=== ABSENT QUERIES: top-1 (check none is a real catalogue item) ===")
    for r in out["absent"]:
        print(f"  {r['query']:<22} top1={r['ranked'][0][0]} score={r['score']} margin={r['margin']}")
    print(f"\n=== MARGIN THRESHOLD (held-out: correct n={len(good)}, wrong+absent n={len(bad)}) ===")
    print("margin >=   correct kept   wrong/absent caught    (dev set, same threshold)")
    for t, (kept, caught) in out["table"].items():
        d = DEV_REF["margin"].get(t)
        print(f"{t:<10}  {kept:<13}  {caught:<20}  {('kept %s caught %s' % d) if d else ''}")
    print("\nIn production a fallback also needs the queried entity to be missing from the top-3, so wrongly "
          "flagged correct answers are fewer than 1 - 'correct kept'.")


if __name__ == "__main__":
    main()
