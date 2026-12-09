import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .cluster import cluster
from .loader import load_failures
from .schema import Failure
from .testgen import write_tests

STATE = Path(".faultline")


def _save(name, obj):
    STATE.mkdir(exist_ok=True)
    (STATE / name).write_text(json.dumps(obj, indent=2, default=str))


def _load(name):
    p = STATE / name
    if not p.exists():
        raise SystemExit(f"{p} not found. Run the previous step first.")
    return json.loads(p.read_text())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="faultline", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest", help="read JSONL traces and extract failures")
    a.add_argument("path")
    c = sub.add_parser("cluster", help="group failures by root cause")
    c.add_argument("--embedder", choices=["tfidf", "st"], default="tfidf")
    c.add_argument("--min-size", type=int, default=3)
    t = sub.add_parser("tests", help="generate regression tests")
    t.add_argument("--cluster", help="cluster id like C2 (default: all)")
    t.add_argument("--out", default="tests/regressions")
    args = ap.parse_args(argv)

    if args.cmd == "ingest":
        fs = load_failures(args.path)
        _save("failures.json", [asdict(f) for f in fs])
        print(f"{len(fs)} failed runs ingested")
    elif args.cmd == "cluster":
        fs = [Failure(**d) for d in _load("failures.json")]
        cl, noise = cluster(fs, args.embedder, args.min_size)
        _save("clusters.json", cl)
        for x in cl:
            print(f"{x['id']:<4}{x['size']:>4} runs  {x['name']}")
        print(f"unclustered: {len(noise)}")
    elif args.cmd == "tests":
        fs = [Failure(**d) for d in _load("failures.json")]
        for x in _load("clusters.json"):
            if args.cluster in (None, x["id"]):
                print("wrote", write_tests(x, fs, args.out))


if __name__ == "__main__":
    main()
