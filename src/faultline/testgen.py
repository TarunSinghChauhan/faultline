"""Turn a cluster into a pytest regression test with pinned failing inputs."""
import json
import re
from dataclasses import asdict
from pathlib import Path

TEMPLATE = '''import json
import pathlib

CASES = json.loads((pathlib.Path(__file__).parent / "fixtures" / "{cid}.json").read_text())


def test_{slug}(agent):
    """Cluster {cid}: {name}. `agent` is your fixture exposing replay(input) -> run."""
    for case in CASES:
        run = agent.replay(case["input"])
        assert not run.has_error(case["signature"]), case["signature"]
'''


def write_tests(cluster: dict, failures, out_dir="tests/regressions", max_cases=5):
    out = Path(out_dir)
    (out / "fixtures").mkdir(parents=True, exist_ok=True)
    cid = cluster["id"].lower()
    slug = re.sub(r"\W+", "_", f"{cid}_{cluster['name']}").strip("_")[:50]
    cases = [{"input": failures[i].input, "signature": failures[i].text, "tool": failures[i].tool}
             for i in cluster["members"][:max_cases]]
    (out / "fixtures" / f"{cid}.json").write_text(json.dumps(cases, indent=2))
    path = out / f"test_{slug}.py"
    path.write_text(TEMPLATE.format(cid=cid, slug=slug, name=cluster["name"]))
    return path
