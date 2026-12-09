import argparse
from collections import Counter

from faultline.cluster import cluster


def describe(fails, clusters, top=3):
    for k, c in enumerate(clusters):
        m = [fails[i] for i in c["members"]]
        cats = Counter(f.label for f in m).most_common(top)
        spans = Counter(f.tool for f in m).most_common(top)
        traces = Counter(f.run_id for f in m)
        share = traces.most_common(1)[0][1] / len(m)
        print(f"\ncluster {k}: {len(m)} errors from {len(traces)} traces "
              f"(biggest single trace = {share:.0%} of the cluster)")
        print("  categories:", ", ".join(f"{a} {b}" for a, b in cats))
        print("  span names:", ", ".join(f"{a} {b}" for a, b in spans))
        print("  top words :", c["name"])


def main():
    from datasets import load_dataset
    from faultline.loaders.trail import load_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-size", type=int, default=25)
    ap.add_argument("--min-count", type=int, default=20)
    a = ap.parse_args()
    ds = load_dataset("PatronusAI/TRAIL")
    fails = []
    for split in ds:
        fails += load_split(ds[split])[0]
    counts = Counter(f.label for f in fails)
    fails = [f for f in fails if counts[f.label] >= a.min_count]
    clusters, noise = cluster(fails, "tfidf", a.min_size)
    print(f"{len(fails)} errors, {len(clusters)} clusters, {len(noise)} unclustered")
    describe(fails, clusters)


if __name__ == "__main__":
    main()
