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

## Retrieval margin threshold on held-out queries (run 2026-12-06, multilingual-e5-small, real catalogue)

`eval/run_gulf_heldout.py`: 47 new queries written before any score was seen; 7 turned out to repeat dev queries and were skipped, so 40 were
scored, plus 20 absent-product queries (10 products, English and Arabic). Written by the AI assistant, not a Gulf speaker.

| | dev (59 + 16 absent; threshold read off it) | held-out (40 + 20 absent) |
|---|---|---|
| top-1 correct | 93.2% (55/59) | 92.5% (37/40), 95% interval 80-97% |
| top-3 contains the answer | n/a | 97.5% |
| margin >= 0.015: correct answers kept | 67.3% (33/49) | 81.1% (30/37) |
| margin >= 0.015: wrong or absent queries caught | 90.0% (18/20) | 73.9% (17/23), interval about 54-87% |

The dev "caught" rate was optimistic because the threshold was chosen on it. The threshold was **not** changed after this run.
Other thresholds on held-out (kept / caught): 0.01 = 86.5% / 65.2%; 0.02 = 75.7% / 78.3%; 0.03 = 56.8% / 95.7%. No setting keeps most
correct answers and catches most wrong ones.

Findings:
- 5 of the 20 absent queries had a margin of 0.015 or more and would NOT trigger the fallback, so they return a confident wrong product
  ("gold necklace" returns "Serving Tray Gold", margin 0.024; "laptop Dell" returns "Laptop Stand"). The fallback needs both a small margin and a missing
  entity, so a large margin on a wrong product slips through.
- The 0.72 absolute floor does nothing for these queries: the 20 absent top-1 scores are 0.784 to 0.834.
- Misses: "تمر مجدول" (top-3 had no date product), "عباية سوداء" (Kandura White ranked first, both abayas in the top 3), "سماعه بلوتوث" (returned
  Bluetooth Speaker, which the label did not accept; in Gulf usage the word can mean a speaker, so the label may be too narrow).
- This finding led to the head-noun gate below (built after reading these results, so the numbers below are the first honest test of it).

## Head-noun gate (added after the held-out threshold result; runs 2026-12-06 and 2026-12-07)

What it is: `head_noun_match` in `backend/agents/nodes/rag_node.py`. The query's product noun (English: last content word before any
"for/with/in" phrase; Arabic: first content word before any "مع/في/للـ" phrase) must appear, lightly stemmed, in the top-1 product's name or
category. If not, the retrieval falls back, whatever the margin. It does not change the 0.015 margin rule or the 0.72 floor.
Reason: the old entity check accepted ANY query word anywhere in the top-3 text, so the modifier "gold" matched "Serving Tray Gold".

`eval/run_headnoun_check.py`. Same caveats as everywhere: the AI assistant wrote the queries, not a Gulf speaker, and it had already seen
the earlier failures, so the absent queries are not blind to the idea. The synthetic catalogue has 79 base products.

**Set A (as-run, before the phrase fix; 28 present, 18 absent):**
- Top-1 correct 28/28. The gate would have rejected 2 correct answers ("linen shirt for men" -> head "men", "ring light for tiktok" -> head "tiktok").
- Confident wrong product under the margin rule alone: 4/18. The gate flagged 2 of those 4 ("gaming console", "حذاء رياضي") and missed "yoga mat" and "سجادة يوغا".
- Flagged 13/18 absent in total, but that count includes queries the margin-and-entity rule already caught, so it overstates the gain.

The phrase fix (cut at "for/with/in") was made after reading these results. Re-running set A is therefore post-hoc and is not reported.

**Set B (fresh, scored once, after the phrase fix; 22 present, 15 absent):**
| | result |
|---|---|
| top-1 correct | 22/22 |
| correct answers the gate rejects (false rejects) | 1/22 = 4.5% (95% interval about 1-22%): "عطر للرجال" returned Perfume Gift Set (Arabic name "طقم عطور هدية"); "عطر" is not "عطور", a broken plural the light stemmer cannot map |
| confident wrong product under the margin rule alone (margin >= 0.015) | 4/15 |
| of those, flagged by the gate | 3/4 ("football", "winter gloves", "كرة قدم"); missed "black leather jacket" |
| all absent flagged by the gate | 11/15 (includes ones the margin-and-entity rule might already have caught: not separated) |
| absent the gate misses | "bed sheet set", "black leather jacket", "tv stand", "ساعة ذهبية" |

I expected 3 misses ("jacket", "stand", "ساعة"); the fourth ("bed sheet set": generic noun "set" matches any "... Set" product) was not predicted.

Combined (sets A as-run and B, which are different versions of the rule): of 8 confident-wrong products that got past the margin, the gate flagged 5.
That is too few to put a rate on.

Trade-off, plainly: the gate converts some confident wrong products into "insufficient data" at the cost of occasionally blocking a correct answer
(1 in 22 on set B). Per the router, a factual query gets "insufficient data"; a narrative query gets the partial answer with its provenance label.
A wrong confident product on a stock or price question is the unrecoverable error in this project (field-type fallback split), so a rare
false reject is the cheaper mistake. The gate was not tuned further after set B.

## Not done / limits
- No native-speaker review of any set or of any Arabic string in the answers.
- The head-noun gate cannot see a qualifier: "black leather jacket" -> Denim Jacket, "tv stand" -> Laptop Stand, "bed sheet set" -> Scented Candles Set,
  "ساعة ذهبية" -> Smart Watch all pass because the noun matches. It also misses Arabic broken plurals ("عطر" vs "عطور").
  Next architectural step, not built: a reranker or a cross-encoder over the top-3, or catalogue-derived synonyms.
- Language detection still counts Arabic letters only; Persian/Urdu would read as Arabic.
- Rule-based routing keeps missing phrasings nobody wrote down. Next architectural step at scale: a small trained classifier on logged real queries.
