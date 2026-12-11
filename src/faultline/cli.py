import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .bench import print_bench, run_bench
from .cluster import cluster
from .loader import count_runs, load_failures
from .schema import Failure
from .testgen import write_tests
from .verify import verify

STATE = Path(".faultline")


def _save(name, obj):
    STATE.mkdir(exist_ok=True)
    (STATE / name).write_text(json.dumps(obj, indent=2, default=str))


def _load(name):
    p = STATE / name
    if not p.exists():
        raise SystemExit(f"{p} not found. Run the previous step first.")
    return json.loads(p.read_text())


def _cluster_args(p):
    p.add_argument("--method", choices=["agglo", "hdbscan"], default="agglo",
                   help="agglo merges similar wordings into one cluster (default)")
    p.add_argument("--threshold", type=float, default=0.5, help="agglo: smaller = stricter merging")
    p.add_argument("--min-size", type=int, default=3, help="smallest cluster to report")
    p.add_argument("--embedder", choices=["tfidf", "st"], default="tfidf")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="faultline", description="Group agent failures by root cause.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest", help="read JSONL traces and extract failures")
    a.add_argument("path")
    a.add_argument("--with-tool", action="store_true", help="include the tool name in the failure signature")
    c = sub.add_parser("cluster", help="group failures by root cause")
    _cluster_args(c)
    t = sub.add_parser("tests", help="generate regression tests")
    t.add_argument("--cluster", help="cluster id like C2 (default: all)")
    t.add_argument("--out", default="tests/regressions")
    v = sub.add_parser("verify", help="compare failures before and after a fix")
    v.add_argument("--before", required=True)
    v.add_argument("--after", required=True)
    v.add_argument("--sim", type=float, default=0.5, help="min similarity to count a failure as an old cluster")
    _cluster_args(v)
    b = sub.add_parser("bench", help="cluster synthetic traces with known causes and grade the result")
    b.add_argument("--per-cause", type=int, default=40)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--write", help="also save the synthetic traces to this JSONL file")
    _cluster_args(b)
    args = ap.parse_args(argv)

    if args.cmd == "ingest":
        fs = load_failures(args.path, args.with_tool)
        _save("failures.json", [asdict(f) for f in fs])
        print(f"{len(fs)} failed runs ingested")
    elif args.cmd == "cluster":
        fs = [Failure(**d) for d in _load("failures.json")]
        cl, noise = cluster(fs, args.embedder, args.min_size, args.method, args.threshold)
        _save("clusters.json", cl)
        for x in cl:
            print(f"{x['id']:<4}{x['size']:>4} runs  {x['name']}")
        print(f"unclustered: {len(noise)}")
    elif args.cmd == "tests":
        fs = [Failure(**d) for d in _load("failures.json")]
        for x in _load("clusters.json"):
            if args.cluster in (None, x["id"]):
                print("wrote", write_tests(x, fs, args.out))
    elif args.cmd == "verify":
        before, after = load_failures(args.before), load_failures(args.after)
        cl, _ = cluster(before, args.embedder, args.min_size, args.method, args.threshold)
        res = verify(before, after, cl, args.embedder, args.sim)
        for r in res["rows"]:
            print(f"{r['id']:<4}{r['before']:>4} -> {r['after']:<4}{r['status']:<14}{r['name']}")
        print(f"new failures matching no earlier cluster: {res['new']}")
        for label, path in (("before", args.before), ("after", args.after)):
            total, failed = count_runs(path)
            if total:
                print(f"{label}: {total - failed}/{total} runs passed ({(total - failed) / total:.0%})")
    elif args.cmd == "bench":
        print_bench(run_bench(args.per_cause, args.seed, args.method, args.threshold, args.min_size,
                              args.embedder, args.write))


if __name__ == "__main__":
    main()