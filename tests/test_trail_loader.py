"""Loader tests on a tiny HAND-BUILT trace that mimics TRAIL's observed structure (not real data)."""
import json

from faultline.loaders.trail import canonical_category, fix_trailing_commas, load_split, loads_tolerant


def _trace():
    child = {"span_id": "b", "span_name": "LiteLLMModel.__call__", "child_spans": [],
             "span_attributes": {"input.value": "x", "output.value": "Final answer: 42 is the result, ]"}}
    root = {"span_id": "a", "span_name": "main", "span_attributes": {}, "child_spans": [child]}
    return json.dumps({"trace_id": "t1", "spans": [root]})


def _labels(loc="b"):
    return ('{"trace_id": "t1", "errors": [{"category": "Language-Only", "location": "%s", '
            '"evidence": "e", "description": "d", "impact": "LOW"},]}') % loc  # note trailing comma


def test_category_variants_merge():
    assert canonical_category("Language-Only") == canonical_category("Language-only") == "Language-only"
    assert canonical_category("Instruction non complience") == "Instruction Non-compliance"
    assert canonical_category("Task Orchestration Errors") == "Task Orchestration"
    assert canonical_category("Context Handling Failure") == "Context Handling Failures"


def test_trailing_comma_repair_keeps_string_contents():
    v, fixed = loads_tolerant('{"a": ["x, ]", 1,], "b": {"c": 2,},}')
    assert fixed and v == {"a": ["x, ]", 1], "b": {"c": 2}}
    assert fix_trailing_commas('{"k": "a,}"}') == '{"k": "a,}"}'


def test_error_is_located_in_nested_span_and_label_not_in_text():
    fails, info = load_split([{"trace": _trace(), "labels": _labels()}])
    assert info == {"skipped": 0, "repaired": 1}
    f = fails[0]
    assert f.label == "Language-only" and f.tool == "LiteLLMModel.__call__"
    assert "final answer" in f.text and "language" not in f.text and "<n>" in f.text


def test_unknown_location_is_skipped_not_guessed():
    fails, info = load_split([{"trace": _trace(), "labels": _labels(loc="zzz")}])
    assert fails == [] and info["skipped"] == 1
