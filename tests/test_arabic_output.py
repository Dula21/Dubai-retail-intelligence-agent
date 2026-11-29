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
