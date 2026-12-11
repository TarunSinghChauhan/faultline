"""`faultline bench`: cluster synthetic traces whose root causes are known, and grade the result."""
import os
import random
import tempfile

from sklearn.metrics import (adjusted_rand_score, homogeneity_completeness_v_measure,
                             normalized_mutual_info_score)

from .cluster import cluster
from .faultbench import generate, write_jsonl
from .loader import load_failures


def _labels(n, clusters):
    lab = [-(i + 1) for i in range(n)]  # unclustered = its own singleton
    for k, c in enumerate(clusters):
        for i in c["members"]:
            lab[i] = k
    return lab


def _scores(gold, pred, n_clusters, covered):
    h, c, _ = homogeneity_completeness_v_measure(gold, pred)
    return {"ari": adjusted_rand_score(gold, pred), "nmi": normalized_mutual_info_score(gold, pred),
            "homog": h, "compl": c, "clusters": n_clusters, "covered": covered}


def _group(fails, key):
    ids = {}
    return [ids.setdefault(key(f), len(ids)) for f in fails], len(ids)


def run_bench(per_cause=40, seed=0, method="agglo", threshold=0.5, min_size=3, embedder="tfidf", write=None):
    runs = generate(per_cause, seed)
    path = write or os.path.join(tempfile.mkdtemp(), "faultbench.jsonl")
    write_jsonl(runs, path)
    fails = load_failures(path)
    gold = [f.label for f in fails]
    clusters, noise = cluster(fails, embedder, min_size, method, threshold)
    pred = _labels(len(fails), clusters)
    cov = 1 - len(noise) / len(fails)
    rows = {"faultline": _scores(gold, pred, len(clusters), cov)}
    lab, k = _group(fails, lambda f: f.tool)
    rows["group by tool name"] = _scores(gold, lab, k, 1.0)
    lab, k = _group(fails, lambda f: f.text)
    rows["group by exact message"] = _scores(gold, lab, k, 1.0)
    rnd = pred[:]
    random.Random(0).shuffle(rnd)
    rows["random (same sizes)"] = _scores(gold, rnd, len(clusters), cov)
    return {"rows": rows, "n": len(fails), "causes": len(set(gold)), "path": path}


def print_bench(res):
    print(f"{res['n']} failures from {res['causes']} known root causes (synthetic)\n")
    print(f"{'method':<26}{'ARI':>7}{'NMI':>7}{'homog':>7}{'compl':>7}{'clusters':>10}{'covered':>9}")
    for name, m in res["rows"].items():
        print(f"{name:<26}{m['ari']:>7.3f}{m['nmi']:>7.3f}{m['homog']:>7.3f}{m['compl']:>7.3f}"
              f"{m['clusters']:>10}{m['covered']:>9.0%}")
    print("\nSynthetic: the messages are written by us, so this checks the pipeline, not real-world accuracy.")