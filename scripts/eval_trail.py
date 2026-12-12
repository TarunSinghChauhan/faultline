"""Grade Faultline's clusters against TRAIL's human error categories.

Protocol: pick the min-cluster-size FRACTION on GAIA, then report on SWE-bench, which was NOT used for tuning.
Usage: python scripts/eval_trail.py [--min-count 20] [--embedder tfidf|st]
"""
import argparse
import random
from collections import Counter

from sklearn.metrics import (adjusted_rand_score, homogeneity_completeness_v_measure,
                             normalized_mutual_info_score)

from faultline.cluster import cluster

GRID = (0.01, 0.02, 0.04, 0.08)  # hdbscan: min cluster size as a fraction of the errors in the split
GRID_AGGLO = (0.3, 0.4, 0.5, 0.6, 0.7)  # agglo: merge threshold (cosine distance)
METHOD = "hdbscan"
MODES = ("raw", "clean", "struct", "ctx")


def to_labels(n, clusters):
    lab = [-(i + 1) for i in range(n)]  # unclustered = its own singleton (harsh but honest)
    for k, c in enumerate(clusters):
        for i in c["members"]:
            lab[i] = k
    return lab


def metrics(gold, pred, n_clusters, covered):
    h, c, _ = homogeneity_completeness_v_measure(gold, pred)
    return {"ari": adjusted_rand_score(gold, pred), "nmi": normalized_mutual_info_score(gold, pred),
            "homog": h, "compl": c, "clusters": n_clusters, "covered": covered, "pred": pred}


def grade(fails, frac, embedder="tfidf"):
    gold = [f.label for f in fails]
    if METHOD == "agglo":  # `frac` is the merge threshold; smallest reported cluster = 2% of the errors
        clusters, noise = cluster(fails, embedder, max(3, round(0.02 * len(fails))), "agglo", frac)
    else:
        clusters, noise = cluster(fails, embedder, max(3, round(frac * len(fails))))
    return metrics(gold, to_labels(len(fails), clusters), len(clusters), 1 - len(noise) / len(fails))


def tune(fails, embedder="tfidf"):
    return max(GRID_AGGLO if METHOD == "agglo" else GRID, key=lambda m: grade(fails, m, embedder)["ari"])


def baseline(fails, key):
    ids = {}
    lab = [ids.setdefault(key(f), len(ids)) for f in fails]
    return metrics([f.label for f in fails], lab, len(ids), 1.0)


def row(name, m, extra=""):
    print(f"{name:<24}{extra:>9}{m['ari']:>8.3f}{m['nmi']:>8.3f}{m['homog']:>8.3f}{m['compl']:>8.3f}"
          f"{m['clusters']:>10}{m['covered']:>9.0%}")


def main():
    from datasets import load_dataset
    from faultline.loaders.trail import load_split_multi
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--embedder", choices=["tfidf", "st"], default="tfidf")
    ap.add_argument("--method", choices=["hdbscan", "agglo"], default="hdbscan")
    a = ap.parse_args()
    global METHOD
    METHOD = a.method

    ds = load_dataset("PatronusAI/TRAIL")
    per = {}  # per[mode][split] = failures
    for split in ds:
        out, info = load_split_multi(ds[split], MODES)
        n = len(out["raw"])
        print(f"{split}: {n} labeled errors, {info['skipped']} skipped, {info['repaired']} JSON rows repaired, "
              f"{info['empty']} ({info['empty'] / max(n, 1):.0%}) with no span text at all")
        for m in MODES:
            per.setdefault(m, {})[split] = out[m]

    counts = Counter(f.label for fs in per["raw"].values() for f in fs)
    keep = {c for c, k in counts.items() if k >= a.min_count}
    print(f"\nKeeping {len(keep)} categories with >= {a.min_count} errors; dropping the rest.")
    for m in MODES:
        for s in per[m]:
            per[m][s] = [f for f in per[m][s] if f.label in keep]
    print("errors per split:", {s: len(f) for s, f in per["raw"].items()})

    print(f"\n{'SWE-bench (held out)':<24}{'setting':>9}{'ARI':>8}{'NMI':>8}{'homog':>8}{'compl':>8}"
          f"{'clusters':>10}{'covered':>9}")
    tuned = {}
    last = None
    for m in MODES:
        ms = tune(per[m]["gaia"], a.embedder)
        tuned[m] = grade(per[m]["gaia"], ms, a.embedder)
        last = grade(per[m]["swe_bench"], ms, a.embedder)
        row(f"faultline [{m}]", last, f"{ms:.1f}" if METHOD == "agglo" else f"{ms:.0%}")
    sw = per["raw"]["swe_bench"]
    row("by span name", baseline(sw, lambda f: f.tool))
    row("by exact text", baseline(sw, lambda f: f.text))
    rnd = last["pred"][:]
    random.Random(0).shuffle(rnd)
    row("random (same sizes)", metrics([f.label for f in sw], rnd, last["clusters"], last["covered"]))

    print(f"\n{'GAIA (used for tuning)':<24}{'setting':>9}{'ARI':>8}{'NMI':>8}{'homog':>8}{'compl':>8}"
          f"{'clusters':>10}{'covered':>9}")
    for m in MODES:
        row(f"faultline [{m}]", tuned[m])
    print("\nARI near 0 = no better than chance. Unclustered errors count as singletons.")
    print("Only the SWE-bench block is a fair result; GAIA numbers are optimistic because the fraction was tuned on them.")


if __name__ == "__main__":
    main()
