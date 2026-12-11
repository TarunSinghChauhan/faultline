"""Read agent traces (JSONL) and extract one Failure per failed run.

Expected line format (one run per line):
  {"run_id": "r1", "input": "...", "passed": false,
   "steps": [{"tool": "search", "args": {...}, "error": null}, ...]}
"""
import json
import re
from pathlib import Path

from .schema import Failure

_NUM = re.compile(r"0x[0-9a-f]+|\d+")
_QUOTED = re.compile(r"(['\"]).*?\1")


def normalize(msg: str) -> str:
    msg = _QUOTED.sub("<str>", str(msg))
    msg = _NUM.sub("<n>", msg)
    return " ".join(msg.split()).lower()


def load_failures(path, with_tool: bool = False) -> list[Failure]:
    p = Path(path)
    files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
    out: list[Failure] = []
    for f in files:
        for n, line in enumerate(f.read_text().splitlines()):
            if not line.strip():
                continue
            run = json.loads(line)
            if run.get("passed", True):
                continue
            steps = run.get("steps", [])
            idx = next((i for i, s in enumerate(steps) if s.get("error")), None)
            if idx is None:
                tool, args = "", {}
                error = run.get("error", "unknown failure")
                idx = max(len(steps) - 1, 0)
            else:
                tool, args = steps[idx].get("tool", ""), steps[idx].get("args", {})
                error = steps[idx]["error"]
            out.append(Failure(
                run_id=str(run.get("run_id", f"{f.name}:{n}")),
                step=idx, tool=tool, error=str(error),
                input=run.get("input"), args=args,
                text=(f"{tool} " if with_tool else "") + normalize(error),
                label=run.get("label"),
            ))
    return out


def count_runs(path):
    """(total runs, failed runs) in a JSONL file or folder, for pass-rate reporting."""
    p = Path(path)
    files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
    total = failed = 0
    for f in files:
        for line in f.read_text().splitlines():
            if line.strip():
                total += 1
                failed += not json.loads(line).get("passed", True)
    return total, failed