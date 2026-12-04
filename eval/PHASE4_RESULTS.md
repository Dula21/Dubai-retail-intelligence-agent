# Phase 4 results: Arabic and Gulf routing, price limits

Reproduce: `python -m eval.run_arabic_intent` (rule-based only: no model, no Groq, no database).
**All sets were written by the AI assistant, not by a native Gulf speaker, and by the same assistant that wrote the rules.** Scores are
optimistic. They show the routing rules work on these phrasings, not that "full Gulf dialect support" is met.

## Intent routing (rule-based classifier)

| Set | Status | Before Phase 4 rules | After |
|---|---|---|---|
| Dev (25 queries, `arabic_dev.json`) | rules were tuned on it | 13 / 25 | 25 / 25 (not evidence of generalisation) |
| Held-out A (38, `arabic_heldout.json`) | frozen before the change, then its misses were read | 19 / 38 | 37 / 38 (contaminated: fixes were made after seeing it) |
| Held-out B (38, `arabic_heldout_b.json`) | written after the rules were final, scored once | n/a | **33 / 38 = 86.8%** as-run |

Set B as-run, before two general bugs found in its misses were fixed (stems not normalised like the text, so `أداء` never matched; no Arabic
"بين" in the price range): intent 33/38, price 11/12. After those two fixes the same file reads 34/38 and 12/12; that is a post-hoc number
and should not be quoted as the held-out score.

Remaining misses on B (known gaps, not fixed): `هل نحتاج نعيد طلب الفوانيس` (the "we reorder" form), `شو أكثر منتج يشترونه الناس`,
`ما هي أعلى المنتجات طلباً`, `قبل دبي للتسوق شو أطلب` ("دبي للتسوق" without "مهرجان" is not an alias). Held-out A: `وش اللي يطلب عليه الناس هالأيام`.

## Price limits in the query text

Before: not parsed; only the `max_price_aed` request field filtered. Now: `services/price_parser.py` turns "under AED 200", "أقل من ٢٠٠ درهم",
"between 50 and 100", "من 150 الى 400", "فوق 500", "ما تزيد عن 250" into a metadata filter applied before vector search (agent route and `/api/v1/search`;
an explicit request field wins). A number with no comparator word, or followed by a unit ("عطر 200 مل", "65W", "128GB"), is not a price.
Parsing: 13/13 on held-out A (written before the parser, then scored after it: contaminated), 11/12 on B as-run. 28 parse cases in total (3 dev, 13 A, 12 B).
Not measured: end-to-end retrieval quality with the filter (the embedding model was not run in the sandbox).

## Not done / limits
- No native-speaker review of any set or of any Arabic string in the answers.
- Retrieval margin threshold (0.015) not re-measured on a held-out set: needs the embedding model.
- Language detection still counts Arabic letters only; Persian/Urdu would read as Arabic.
- Rule-based routing keeps missing phrasings nobody wrote down. Next architectural step at scale: a small trained classifier on logged real queries.
