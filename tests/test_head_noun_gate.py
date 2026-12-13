"""Head-noun gate: the product noun of the query must appear in the top-1 product's name or category."""
import pytest

from agents.nodes.rag_node import _head_nouns, head_noun_match


def P(en, ar="", cat=""):
    return {"name_en": en, "name_ar": ar, "category": cat}


@pytest.mark.parametrize("query,top,expected", [
    ("gold necklace", P("Serving Tray Gold", "صينية تقديم ذهبية", "home_decor"), False),   # modifier match only
    ("laptop Dell", P("Laptop Stand", "حامل لابتوب", "electronics"), False),               # brand is the head
    ("baby stroller", P("Baby Bottle Set"), False),
    ("show me all summer dresses under AED 200", P("Summer Dress", "فستان صيفي", "fashion"), True),
    ("كندوره بيضا", P("Kandura White", "كندورة بيضاء", "fashion"), True),
    ("عباية سوداء", P("Abaya Classic", "عباءة كلاسيكية", "fashion"), True),
    ("summer dress طويل", P("Summer Dress", "فستان صيفي", "fashion"), True),
    ("wireless earbuds رخيصة", P("Wireless Earbuds", "سماعات لاسلكية", "electronics"), True),
    ("سماعه بلوتوث", P("Wireless Earbuds", "سماعات لاسلكية", "electronics"), True),
])
def test_head_noun_cases(query, top, expected):
    assert head_noun_match(query, top) is expected


def test_no_content_word_is_silent():
    assert head_noun_match("200", P("Summer Dress")) is None
    assert head_noun_match("under AED 200", P("Summer Dress")) is None


def test_substring_is_not_a_match():
    assert head_noun_match("ring", P("Serving Tray")) is False


def test_heads_one_per_script():
    assert _head_nouns("summer dress طويل") == ["طويل", "dres"]
    assert _head_nouns("عقد ذهب") == ["عقد"]
    assert _head_nouns("gold necklace") == ["necklace"]


def test_known_limit_shared_first_word_passes():
    # Documented limit: an absent product sharing its first Arabic word with a real one is NOT caught.
    assert head_noun_match("ساعة رولكس", P("Smart Watch", "ساعة ذكية", "electronics")) is True
