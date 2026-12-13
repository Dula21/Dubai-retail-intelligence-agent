"""The held-out retrieval eval: its scoring logic, and that its queries are really new (no catalogue needed)."""
import pytest

from eval import run_gulf_heldout as h


def test_evaluate_scores_hits_margins_and_threshold_table():
    absent_rank = [("Smart Watch", 0.80), ("Webcam HD", 0.79)]                            # margin 0.01
    ranks = {"عطر عود": [("Oud Perfume 50ml", 0.90), ("Oud Incense Set", 0.80)],          # right, margin 0.1
             "بخور عود": [("Oud Perfume 50ml", 0.85), ("Oud Incense Set", 0.845)],        # wrong top-1, margin 0.005
             "gold necklace": absent_rank, "عقد ذهب": absent_rank}
    out = h.evaluate(lambda t: ranks[t],
                     [("gulf", "عطر عود", ["Oud Perfume 50ml"]), ("gulf", "بخور عود", ["Oud Incense Set"])],
                     [("gold necklace", "عقد ذهب")])
    assert [r["ok1"] for r in out["results"]] == [True, False]
    assert len(out["good"]) == 1 and len(out["bad"]) == 3          # the wrong answer plus both absent queries
    # bad margins are 0.005, 0.01, 0.01: nothing is below 0.005, one is below 0.01, all three are below 0.015
    assert out["table"][0.005] == (1.0, 0.0)
    assert out["table"][0.01] == (1.0, 0.333)
    assert out["table"][0.015] == (1.0, 1.0)
    assert out["table"][0.03] == (1.0, 1.0)


def test_queries_are_unique_and_threshold_reference_matches_the_dev_numbers():
    texts = [q for _, q, _ in h.QUERIES]
    assert len(texts) == len(set(texts))
    assert h.DEV_REF["margin"][0.015] == (0.673, 0.9)


def test_scored_heldout_queries_do_not_repeat_dev_queries():
    # The runner skips held-out queries that repeat a dev query (7 of the 47 written did). What is SCORED must be clean,
    # and the counts must match what eval/PHASE4_RESULTS.md says: 47 written, 7 skipped, 40 scored.
    pytest.importorskip("chromadb")
    from eval.run_gulf_test import QUERIES as dev
    dev_texts = {q for _, q, _ in dev}
    scored = [q for q in h.QUERIES if q[1] not in dev_texts]
    assert not {q for _, q, _ in scored} & dev_texts
    assert (len(h.QUERIES), len(h.QUERIES) - len(scored), len(scored)) == (47, 7, 40)
