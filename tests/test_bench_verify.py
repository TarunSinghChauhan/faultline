import json

from faultline.bench import run_bench
from faultline.cluster import cluster
from faultline.faultbench import CAUSES, generate, write_jsonl
from faultline.loader import count_runs, load_failures
from faultline.verify import verify


def test_generator_is_reproducible_and_labeled(tmp_path):
    a, b = generate(5, seed=3), generate(5, seed=3)
    assert a == b and len(a) == 5 * len(CAUSES) + 60
    p = tmp_path / "t.jsonl"
    write_jsonl(a, p)
    fs = load_failures(p)
    assert len(fs) == 5 * len(CAUSES) and {f.label for f in fs} == set(CAUSES)
    total, failed = count_runs(p)
    assert (total, failed) == (len(a), len(fs))


def test_cluster_text_never_contains_the_label_id(tmp_path):
    p = tmp_path / "t.jsonl"
    write_jsonl(generate(5, seed=1), p)
    for f in load_failures(p):
        if "_" in f.label:
            assert f.label not in f.text  # e.g. "schema_mismatch" never appears in the clustering text


def test_agglo_beats_random_on_known_causes():
    res = run_bench(per_cause=30, seed=5)
    r = res["rows"]
    assert r["faultline"]["ari"] > 0.2
    assert r["faultline"]["ari"] > r["random (same sizes)"]["ari"] + 0.15
    assert r["faultline"]["ari"] > r["group by tool name"]["ari"]


def test_verify_reports_closed_same_and_new(tmp_path):
    def runs(msgs):
        return [{"run_id": f"{i}", "passed": False, "steps": [{"tool": "t", "error": m}]} for i, m in enumerate(msgs)]
    a = ["429 Too Many Requests: retry after %ds" % n for n in range(1, 7)]
    b = ["JSONDecodeError: Expecting delimiter: line %d column 4" % n for n in range(1, 7)]
    before, after = tmp_path / "b.jsonl", tmp_path / "a.jsonl"
    before.write_text("\n".join(json.dumps(r) for r in runs(a + b)))
    new_msg = ["ToolNotFoundError: no tool named 'zzz'"] * 2
    after.write_text("\n".join(json.dumps(r) for r in runs(b + new_msg)))
    fb, fa = load_failures(before), load_failures(after)
    cl, _ = cluster(fb, "tfidf", 3, "agglo", 0.5)
    res = verify(fb, fa, cl)
    status = {r["name"]: r["status"] for r in res["rows"]}
    assert len(cl) == 2 and sorted(status.values()) == ["closed", "same or worse"]
    assert res["new"] == 2