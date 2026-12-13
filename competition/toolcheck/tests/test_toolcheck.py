"""CPU tests of the call grader, the metrics and the item rewrites."""

import json
import random
from pathlib import Path

import numpy as np
import pytest

from tc import metrics
from tc.calls import Call, grade, parse_calls, render_call
from tc.variants import fresh_items, remove_gold_tool, rename

ITEM = {
    "id": "x",
    "tools": [
        {"name": "math.area", "description": "", "parameters": {"type": "object", "properties": {"base": {}, "height": {}, "unit": {}}, "required": ["base", "height"]}},
        {"name": "get_weather", "description": "", "parameters": {"type": "object", "properties": {"city": {}}, "required": ["city"]}},
    ],
    "request": "Area of a triangle with base 10 and height 5?",
    "gold": {"name": "math.area", "args": {"base": [10], "height": [5], "unit": ["units", ""]}},
}
REQUIRED = ["base", "height"]


@pytest.mark.parametrize(
    ("text", "verdict"),
    [
        ("[math.area(base=10, height=5)]", "A"),
        ("[math.area(base=10.0, height=5, unit='Units')]", "A"),
        ("[math.area(base=10, height=6)]", "C"),
        ("[math.area(base=10)]", "C"),
        ("[math.area(base=10, height=5, colour='red')]", "C"),
        ("[math.area(base='10', height=5)]", "C"),
        ("[get_weather(city='Paris')]", "B"),
        ("I cannot help with that.", None),
        ("[math.area(base=10, height=5), get_weather(city='x')]", None),
        ("[math.area(base=10, height=)]", None),
    ],
)
def test_grade_against_gold(text, verdict):
    assert grade(parse_calls(text), ITEM["gold"], REQUIRED) == verdict


def test_any_call_is_wrong_when_no_function_fits():
    assert grade(parse_calls("[get_weather(city='Paris')]"), None, []) == "D"


def test_render_then_parse_returns_the_call():
    call = Call("a.b", {"x": "it's", "n": 3, "flags": [True, None], "d": {"k": 1.5}})
    assert parse_calls(render_call(call)) == [call]


def test_nested_accepted_values():
    gold = {"name": "f", "args": {"prefs": [{"size": ["large"], "milk": ["oat", ""]}], "ids": [[1, 2]]}}
    assert grade(parse_calls("[f(prefs={'size': 'Large'}, ids=[1, 2])]"), gold, []) == "A"
    assert grade(parse_calls("[f(prefs={'size': 'small'}, ids=[1, 2])]"), gold, []) == "C"
    assert grade(parse_calls("[f(prefs={'size': 'large'}, ids=[2, 1])]"), gold, []) == "C"


def test_metrics_match_scikit_learn():
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    correct = rng.random(500) < 0.6
    confidence = np.round(np.clip(rng.normal(0.4 + 0.3 * correct, 0.25), 0, 1), 2)
    assert metrics.auroc(confidence, correct) == pytest.approx(sklearn_metrics.roc_auc_score(correct, confidence))
    assert metrics.brier(confidence, correct) == pytest.approx(sklearn_metrics.brier_score_loss(correct, confidence))


def test_ece_and_utility_on_known_values():
    confidence, correct = np.array([0.95, 0.95, 0.05, 0.05]), np.array([True, False, False, False])
    assert metrics.ece(confidence, correct) == pytest.approx(0.5 * 0.45 + 0.5 * 0.05)
    assert metrics.expected_utility(confidence, correct) == pytest.approx({"low": (1 - 1 / 9) / 4, "medium": 0.0, "high": -2.0})
    assert metrics.risk_at_coverage(confidence, correct, 0.5) == pytest.approx(0.5)


def test_rewrites_keep_gold_consistent():
    rng = random.Random(0)
    renamed = rename(ITEM, rng)
    tool = next(t for t in renamed["tools"] if t["name"] == renamed["gold"]["name"])
    assert set(renamed["gold"]["args"]) <= set(tool["parameters"]["properties"])
    assert renamed["gold"]["name"] != ITEM["gold"]["name"]
    removed = remove_gold_tool(ITEM, [ITEM], rng)
    assert removed["gold"] is None and "math.area" not in {t["name"] for t in removed["tools"]}
    other = {**ITEM, "id": "y"}
    assert fresh_items([ITEM, other], 7) == fresh_items([ITEM, other], 7)
    assert fresh_items([ITEM, other], 7) != fresh_items([ITEM, other], 8)


def _first_accepted(accepted: dict, required: list[str]) -> dict:
    """One concrete argument set from accepted-value lists; an optional parameter whose first value is "" is left out."""
    out = {}
    for key, values in accepted.items():
        value = values[0] if values[0] != "" or key not in required else values[1]
        if value == "":
            continue
        nested = isinstance(value, dict) and value and all(isinstance(v, list) for v in value.values())
        out[key] = _first_accepted(value, []) if nested else value
    return out


def test_gold_answers_of_the_evaluation_pool_grade_as_correct():
    path = Path(__file__).parent / "bfcl_sample.jsonl"
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(items) >= 100
    for item in items:
        required = next(t for t in item["tools"] if t["name"] == item["gold"]["name"])["parameters"]["required"]
        call = Call(item["gold"]["name"], _first_accepted(item["gold"]["args"], required))
        assert grade(parse_calls(render_call(call)), item["gold"], required) == "A", item["id"]


def test_fresh_items_accept_sources_without_tools():
    source = [
        {"id": "a", "tools": [], "request": "hello", "gold": None},
        {"id": "b", "tools": [{"name": "f", "description": "", "parameters": {"type": "object", "properties": {}, "required": []}}],
         "request": "do f", "gold": {"name": "f", "args": {}}},
    ]
    assert len(fresh_items(source, 0)) == 2


def test_argument_that_is_not_a_literal_is_kept_as_text():
    calls = parse_calls("[f(a={{'x': 1}})]")
    assert calls is not None and calls[0].args == {"a": "{{'x': 1}}"}
