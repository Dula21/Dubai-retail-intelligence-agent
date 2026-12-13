"""Phase 4: Arabic / Gulf intent routing and price parsing, scored on the eval sets.

The dev set is the file the rules were tuned on, so it must stay perfect. Held-out A was seen after its baseline run
(contaminated); held-out B was scored once, as-run, and its score is the honest number. Floors below are regression
guards, not accuracy claims. None of the sets was written by a native Gulf speaker.
"""
import asyncio
import json
from pathlib import Path

import pytest

from agents.nodes import rag_node
from services.intent_classifier import classify_intent
from services.price_parser import extract_price_range

EVAL = Path(__file__).resolve().parent.parent / "eval"


def _load(name):
    return json.loads((EVAL / name).read_text(encoding="utf-8"))


def _intent_hits(name):
    return sum(classify_intent(q) == want for want, q in _load(name)["intent"])


def test_dev_set_intent_is_perfect():
    data = _load("arabic_dev.json")
    assert [(q, classify_intent(q)) for w, q in data["intent"] if classify_intent(q) != w] == []


@pytest.mark.parametrize("name,floor", [("arabic_heldout.json", 37), ("arabic_heldout_b.json", 33)])
def test_held_out_intent_does_not_regress(name, floor):
    assert _intent_hits(name) >= floor


@pytest.mark.parametrize("name", ["arabic_dev.json", "arabic_heldout.json", "arabic_heldout_b.json"])
def test_price_parsing_on_eval_sets(name):
    bad = [(q, extract_price_range(q), (lo, hi)) for q, lo, hi in _load(name)["price"] if extract_price_range(q) != (lo, hi)]
    assert bad == []


def test_shopping_request_is_not_a_reorder():
    assert classify_intent("أبغى أطلب عباية سوداء") == "search"
    assert classify_intent("كم باقي من FSH-0014") == "reorder"


def test_a_number_without_a_price_word_is_not_a_price():
    assert extract_price_range("عطر 200 مل") == (None, None)
    assert extract_price_range("USB-C 65W charger") == (None, None)
    assert extract_price_range("under 200ml") == (None, None)


def test_arabic_indic_digits_and_thousands_separator():
    assert extract_price_range("أقل من ١٬٥٠٠".replace("٬", ",")) == (None, 1500.0)
    assert extract_price_range("under AED 1,500") == (None, 1500.0)


def test_planning_contraction_for_the_prefix_lam():
    assert classify_intent("أبي أستعد للجمعة البيضاء") == "event_planning"


def test_agent_passes_the_price_limit_to_the_retriever():
    seen = {}

    class Fake:
        def search(self, query, n_results=5, **kw):
            seen.update(kw)
            return {"results": []}

    rag_node.set_retriever(Fake())
    state = {"query": "فستان أقل من 200 درهم", "intent": "search", "reasoning_trace": []}
    asyncio.run(rag_node.rag_retrieval_node(state))
    assert seen == {"max_price_aed": 200.0}
    seen.clear()
    asyncio.run(rag_node.rag_retrieval_node({**state, "query": "فستان صيفي"}))
    assert seen == {}


def test_arabic_reorder_before_an_event_is_planning_not_a_product_lookup():
    """The UI's own Arabic example went down the retrieval route and got 3 arbitrary SKUs instead of the event's lifted SKUs."""
    assert classify_intent("ما هي المنتجات التي يجب أن أعيد طلبها قبل رمضان؟") == "event_planning"
    assert classify_intent("what should I reorder before DSF") == "event_planning"
    assert classify_intent("أعيد طلب العباية؟") == "reorder"          # no event named: still a stock question
