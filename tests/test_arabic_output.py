"""Phase 4: everything code writes in an Arabic answer is Arabic (SKU codes, dates and numbers stay as they are)."""
import re

import pytest

from agents.nodes import recommendation_node as rn
from services.event_aliases import EVENT_ALIASES

# Latin text that is allowed in an Arabic answer: SKU codes, the action code, one API field name.
_ALLOWED = re.compile(r"\b[A-Z]{2,4}-\d+\b|\((?:%s)\)|order_recommendations" % "|".join(rn.ACTION_LABELS))


def _result(sku="FSH-0014", qty=120, **kw):
    return {"sku_id": sku, "order_qty": qty, "indicative_only": False, "order_by_date": "2027-01-10",
            "window_start": "2027-02-08", "window_end": "2027-03-09", "coverage_estimate": 0.94, "flags": [],
            "coverage_basis": "held-out", "forecast_units": 100, "safety_multiplier": 1.2, "target_units": 120,
            "on_hand_snapshot": 5, "snapshot_date": "2026-11-01", "projected_on_hand": 0, "open_orders": 0, **kw}


def _state(level):
    return {"seasonality_signal": {"upcoming_event": "Ramadan", "alert_level": level, "days_until_event": 73,
                                   "order_by_date": "2027-01-10", "days_to_order_by": 44},
            "inventory_signals": [{"sku_id": "FSH-0014", "current_stock": 5, "is_critical": level == "none"}]}


def _latin_left(text):
    return re.findall(r"[A-Za-z]{2,}", _ALLOWED.sub("", text))


@pytest.mark.parametrize("language", ["ar", "mixed"])
@pytest.mark.parametrize("level", ["watch", "act", "critical", "none"])
def test_code_written_arabic_answer_has_no_english(language, level):
    flags = list(rn._FLAG_SENTENCES) + ["events_without_history:Ramadan"]
    results = [_result(), _result("FSH-0015", indicative_only=True, coverage_estimate=None),
               _result("FSH-0016", order_by_date=None), _result("FSH-0017", None, flags=flags,
                                                                  snapshot_age_days=45, horizon_days=73)]
    results += [_result(f"FSH-{i:04d}") for i in range(100, 100 + rn.MAX_QUANTITY_LINES)]
    state = _state(level)
    out = rn._finalize_text("", results, language, label=rn.action_label(state), state=state)
    assert _latin_left(out) == []


def test_every_calendar_event_and_caveat_has_arabic():
    assert set(EVENT_ALIASES) <= set(rn.EVENT_NAMES_AR)
    assert set(rn._FLAG_SENTENCES) == set(rn._FLAG_SENTENCES_AR)
    assert set(rn.ACTION_LABELS) == set(rn.ACTION_LABELS_AR)


def test_prompt_data_stays_english():
    text = rn._format_quantities([_result(flags=["open_orders_unknown"])])
    assert "open purchase orders are unknown" in text


# ── Patch 02: the Arabic explanation is written by code ───────────────────────────────────────────────────────────
import asyncio


def _full_state(language="ar", age=52, until=71, left=34):
    flags = ["stock_snapshot_stale"] if age else []
    return {"query": "q", "query_language": language, "reasoning_trace": ["t"], "error": None,
            "retrieved_chunks": [{"sku_id": f"HOM-{i}", "event_name": "Ramadan", "event_lift": 3.5} for i in range(8)],
            "sales_signals": [{"sku_id": "HOM-0", "observed_event_lift": 1.26}, {"sku_id": "HOM-1", "observed_event_lift": 3.38}],
            "inventory_signals": [{"sku_id": f"HOM-{i}", "current_stock": 0, "is_critical": True} for i in range(8)],
            "seasonality_signal": {"upcoming_event": "Ramadan", "alert_level": "watch", "days_until_event": until,
                                   "order_by_date": "2027-01-02", "days_to_order_by": left, "expected_demand_multiplier": 3.5},
            "quantity_results": [_result("HOM-0", 980, indicative_only=True, coverage_estimate=None, flags=flags,
                                         snapshot_age_days=age)]}


def _run_node(state):
    def boom():
        raise AssertionError("the language model must not be called on this route")
    rn.get_groq_client = boom
    return asyncio.run(rn.recommendation_node(state))["recommendation"]


def test_arabic_stock_route_never_calls_the_model_and_has_no_english():
    for lang in ("ar", "mixed"):
        out = _run_node(_full_state(lang))
        assert _latin_left(out) == []


def test_stale_stock_is_never_called_current():
    out = _run_node(_full_state())
    assert "حاليًا" not in out and "الآن" not in out.split("التوصية")[0]
    assert "عمره 52 يومًا" in out


def test_day_counts_come_from_the_signals():
    out = _run_node(_full_state(until=71, left=34))
    assert "بعد 71 يومًا" in out and "بعد 34 يومًا" in out
    assert "بعد 5 أيام" in _run_node(_full_state(until=5, left=5))
    assert "منذ يوم واحد" in _run_node(_full_state(until=40, left=-1))


@pytest.mark.parametrize("n,expected", [(1, "منتج واحد"), (2, "منتجان"), (3, "3 منتجات"), (8, "8 منتجات"),
                                        (11, "11 منتجًا"), (99, "99 منتجًا")])
def test_arabic_noun_agreement(n, expected):
    assert rn._ar_products(n) == expected


def test_eight_of_eight_uses_the_plural_form():
    out = _run_node(_full_state())
    assert "8 من 8 منتجات" in out and "منتجًا" not in out


def test_search_and_trend_answers_still_use_the_model():
    assert not rn.uses_code_explanation({"query_language": "ar", "inventory_signals": [], "seasonality_signal": {}})
    assert rn.uses_code_explanation(_full_state("en"))          # English stock/event answers are code-written too


# ── English: same route, same guarantees ───────────────────────────────────────────────────────────────────────────
def test_english_stock_route_never_calls_the_model_and_does_not_call_old_stock_current():
    out = _run_node(_full_state("en"))
    first = out.split("**Recommendation**")[0]
    assert "currently" not in first.lower() and "now" not in first.lower().split()
    assert "the figure is 52 days old" in first and "8 of 8 products" in first
    for label in ("Inventory Status", "UAE SEASONALITY", "TIMING", "ORDER QUANTITIES", "INDICATIVE ONLY", "Sales Signals"):
        assert label not in out


def test_english_explanation_states_only_numbers_from_the_signals():
    out = rn.explanation(_full_state("en", age=40))
    assert "40 days old" in out and "3.5x" in out and "1.26x to 3.38x" in out
    assert "runway" not in out                                  # the model once invented "zero to four days of runway"
    assert "not critical" in rn.explanation({**_full_state("en", age=0), "inventory_signals":
                                             [{"sku_id": "A-1", "current_stock": 90, "is_critical": False}]})
    assert "1 day old" in rn.explanation(_full_state("en", age=1))
