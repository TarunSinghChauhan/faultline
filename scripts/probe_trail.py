"""Does a span's text carry any signal about the human error category?

(1) a classifier, cross-validated with whole traces held out, against trivial baselines
(2) KMeans with k = number of categories (no density cut-off, so only the text matters)

Usage: python scripts/probe_trail.py [--min-count 20]
"""
import argparse
from collections import Counter

from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, adjusted_rand_score, f1_score, normalized_mutual_info_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize

MODES = ("raw", "clean", "struct", "ctx")


def probe(texts, y, groups, clf):
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"), clf)
    pred = cross_val_predict(pipe, texts, y, groups=groups, cv=GroupKFold(n_splits=5))
    return accuracy_score(y, pred), f1_score(y, pred, average="macro")


def kmeans_scores(texts, y, k):
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b").fit_transform(texts)
    Z = normalize(TruncatedSVD(min(100, X.shape[1] - 1, X.shape[0] - 1), random_state=0).fit_transform(X))
    lab = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
    return adjusted_rand_score(y, lab), normalized_mutual_info_score(y, lab)


def run(by_mode, min_count=20):
    raw = by_mode["raw"]
    counts = Counter(f.label for f in raw)
    keep = {c for c, n in counts.items() if n >= min_count}
    idx = [i for i, f in enumerate(raw) if f.label in keep]
    y = [raw[i].label for i in idx]
    groups = [raw[i].run_id for i in idx]
    k = len(keep)
    maj = max(Counter(y).values()) / len(y)
    print(f"{len(y)} errors, {k} categories, {len(set(groups))} traces. Majority class = {maj:.1%} of errors.\n")
    print(f"{'classifier (traces held out)':<32}{'accuracy':>10}{'macro-F1':>10}")
    top = Counter(y).most_common(1)[0][0]
    a, f = accuracy_score(y, [top] * len(y)), f1_score(y, [top] * len(y), average="macro")
    print(f"{'always the majority class':<32}{a:>10.3f}{f:>10.3f}")
    a, f = probe([raw[i].tool for i in idx], y, groups, LogisticRegression(max_iter=1000, class_weight="balanced"))
    print(f"{'span name only':<32}{a:>10.3f}{f:>10.3f}")
    for m in MODES:
        a, f = probe([by_mode[m][i].text for i in idx], y, groups,
                     LogisticRegression(max_iter=1000, class_weight="balanced"))
        print(f"{'text [' + m + ']':<32}{a:>10.3f}{f:>10.3f}")
    print(f"\n{'KMeans, k = ' + str(k):<32}{'ARI':>10}{'NMI':>10}")
    for m in MODES:
        ari, nmi = kmeans_scores([by_mode[m][i].text for i in idx], y, k)
        print(f"{'text [' + m + ']':<32}{ari:>10.3f}{nmi:>10.3f}")
    print("\nAccuracy/F1 near the baselines = the span text says little about the category.")


def main():
    from datasets import load_dataset
    from faultline.loaders.trail import load_split_multi
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-count", type=int, default=20)
    a = ap.parse_args()
    ds = load_dataset("PatronusAI/TRAIL")
    by_mode = {m: [] for m in MODES}
    for split in ds:
        out, _ = load_split_multi(ds[split], MODES)
        for m in MODES:
            by_mode[m] += out[m]
    run(by_mode, a.min_count)


if __name__ == "__main__":
    main()
