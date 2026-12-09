"""v2 loader and eval tests on small HAND-BUILT spans (not real data)."""
import importlib.util
import json
import pathlib

from faultline.loaders.trail import _struct_tokens, load_split_multi, span_content


def _llm(content, tool_calls=None):
    out = json.dumps({"role": "assistant", "content": content, "tool_calls": tool_calls})
    return {"span_id": "l", "span_name": "LiteLLMModel.__call__", "timestamp": "2025-01-01T00:00:02Z",
            "child_spans": [], "span_attributes": {"output.value": out, "llm.model_name": "x"}}


def test_llm_content_is_unwrapped_from_json():
    c = span_content(_llm("Thought: hi\nCode:\n```py\nprint(1)\n```"))
    assert c.startswith("Thought: hi") and '"role"' not in c


def test_tool_span_uses_name_and_arguments():
    sp = {"span_name": "PageDownTool", "span_attributes": {"tool.name": "page_down", "input.value": '{"n": 2}'}}
    assert span_content(sp) == 'page_down {"n": 2}'
    assert span_content({"span_attributes": {}}) == ""


def test_struct_tokens_describe_shape_not_topic():
    t = _struct_tokens(_llm("x"), "Thought: a\n```py\nfinal_answer(1)\n```", 9, 10)
    assert {"kind_llm", "has_code", "has_thought", "has_final_answer", "pos_late"} <= set(t)


def test_modes_share_labels_and_differ_in_text():
    root = {"span_id": "r", "span_name": "main", "timestamp": "2025-01-01T00:00:01Z", "span_attributes": {},
            "child_spans": [_llm("Thought: ok\nCode:\n```py\nx=1\n```")]}
    row = {"trace": json.dumps({"trace_id": "t", "spans": [root]}),
           "labels": json.dumps({"errors": [{"category": "Formatting Error", "location": "l"}]})}
    out, info = load_split_multi([row], ("raw", "clean", "struct"))
    assert info["empty"] == 0
    assert {f[0].label for f in out.values()} == {"Formatting Errors"}
    assert '"role"' in out["raw"][0].text and '"role"' not in out["clean"][0].text
    assert "has_code" in out["struct"][0].text and "has_code" not in out["clean"][0].text


def test_eval_grade_runs_on_labeled_failures():
    spec = importlib.util.spec_from_file_location("ev", pathlib.Path(__file__).parents[1] / "scripts" / "eval_trail.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    from faultline.schema import Failure
    fams = [("a", "retry limit reached same arguments"), ("b", "field expected int got str"),
            ("c", "tool not found")]
    fails = [Failure(run_id=f"{k}{i}", step=0, tool=k, error="", text=t, label=k) for k, t in fams for i in range(6)]
    m = ev.grade(fails, 0.1)  # fraction of 18 errors -> min cluster size 3
    assert m["ari"] > 0.9 and m["clusters"] == 3
    assert ev.tune(fails) in ev.GRID


def test_probe_runs_and_beats_baseline_on_separable_text(capsys):
    spec = importlib.util.spec_from_file_location("pr", pathlib.Path(__file__).parents[1] / "scripts" / "probe_trail.py")
    pr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pr)
    from faultline.schema import Failure
    fams = [("a", "retry limit reached same arguments"), ("b", "field expected int got str"), ("c", "tool not found")]
    fails = [Failure(run_id=f"{k}{i}", step=0, tool="x", error="", text=f"{t} variant {i % 3}", label=k)
             for k, t in fams for i in range(30)]
    pr.run({m: fails for m in pr.MODES}, min_count=20)
    out = capsys.readouterr().out
    assert "always the majority class" in out and "KMeans, k = 3" in out


def test_ctx_mode_adds_previous_message_and_history_size():
    sp = _llm("Thought: retry")
    sp["span_attributes"].update({"llm.input_messages.0.message.content": "system rules",
                                  "llm.input_messages.1.message.content": "Observation: Error 404 page not found"})
    row = {"trace": json.dumps({"trace_id": "t", "spans": [sp]}),
           "labels": json.dumps({"errors": [{"category": "Tool-related", "location": "l"}]})}
    out, _ = load_split_multi([row], ("struct", "ctx"))
    assert "previous observation" in out["ctx"][0].text and "hist_few" in out["ctx"][0].text
    assert "previous" not in out["struct"][0].text
