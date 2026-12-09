"""Smoke tests on SYNTHETIC traces. Real benchmark numbers come from public datasets, not these."""
import json

from faultline.cluster import cluster
from faultline.loader import load_failures

FAMILIES = [
    ("create_ticket", "field priority expected int got str"),
    ("search_docs", "retry limit reached with identical arguments"),
    ("fetch_invoice", "tool fetch_invoice not found"),
]


def _write(tmp_path):
    lines = []
    for fam, (tool, err) in enumerate(FAMILIES):
        for k in range(6):
            lines.append(json.dumps({"run_id": f"{fam}-{k}", "input": f"task {k}", "passed": False,
                                     "steps": [{"tool": tool, "args": {}, "error": f"{err} (attempt {k})"}]}))
    lines.append(json.dumps({"run_id": "ok", "passed": True, "steps": []}))
    p = tmp_path / "traces.jsonl"
    p.write_text("\n".join(lines))
    return p


def test_passed_runs_are_ignored(tmp_path):
    assert len(load_failures(_write(tmp_path))) == 18


def test_three_families_become_three_clusters(tmp_path):
    fs = load_failures(_write(tmp_path))
    clusters, _ = cluster(fs, min_cluster_size=3)
    assert len(clusters) == 3
    for c in clusters:
        assert len({fs[i].tool for i in c["members"]}) == 1  # no mixing across families

def test_single_failure_family_is_one_cluster(tmp_path):
    p = tmp_path / "one.jsonl"
    p.write_text("\n".join(json.dumps({"run_id": str(k), "passed": False,
        "steps": [{"tool": "create_ticket", "args": {}, "error": "field priority expected int got str"}]})
        for k in range(3)))
    clusters, noise = cluster(load_failures(p), min_cluster_size=3)
    assert len(clusters) == 1 and clusters[0]["size"] == 3 and noise == []