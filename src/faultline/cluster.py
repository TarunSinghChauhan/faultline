"""Group failures by root cause. Default embedder is local TF-IDF (no downloads, no keys)."""
from collections import Counter, defaultdict

from sklearn.cluster import AgglomerativeClustering, HDBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as l2

from .schema import Failure

_STOP = {"the", "a", "an", "of", "to", "in", "is", "and", "for", "on", "with", "n", "str"}


def _embed(texts, embedder):
    if embedder == "st":
        from sentence_transformers import SentenceTransformer  # pip install faultline-agents[st]
        return SentenceTransformer("all-MiniLM-L6-v2").encode(texts, normalize_embeddings=True)
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
    k = min(20, X.shape[1] - 1, X.shape[0] - 1)
    if k >= 2:
        return l2(TruncatedSVD(k, random_state=0).fit_transform(X))
    return X.toarray()


def _name(members: list[Failure]) -> str:
    """Name a cluster by its most common message, so the name is something you actually saw."""
    top = Counter(m.text for m in members).most_common(1)[0][0]
    return top if len(top) <= 70 else top[:67] + "..."


def cluster(failures: list[Failure], embedder="tfidf", min_cluster_size=3, method="hdbscan", threshold=0.7):
    """Return (clusters, noise_indices). clusters: list of dicts sorted by size.

    method="agglo": merge similar signatures (average-linkage, cosine distance below `threshold`), so one root
            cause that is worded several ways ends up in ONE cluster. Groups smaller than
            `min_cluster_size` failures are reported as unclustered.
    method="hdbscan" (default):
    Step 1: failures with the same normalized signature form a cluster directly
            (HDBSCAN cannot form a cluster out of identical points).
    Step 2: the remaining failures are grouped by embedding similarity with HDBSCAN.
    """
    by_sig = defaultdict(list)
    for i, f in enumerate(failures):
        by_sig[f.text].append(i)
    if method == "agglo":
        return _agglo(failures, by_sig, embedder, min_cluster_size, threshold)
    groups = [ix for ix in by_sig.values() if len(ix) >= min_cluster_size]
    rest = [i for ix in by_sig.values() if len(ix) < min_cluster_size for i in ix]
    noise = []
    if len(rest) >= min_cluster_size:
        Z = _embed([failures[i].text for i in rest], embedder)
        labels = HDBSCAN(min_cluster_size=min_cluster_size, copy=True).fit_predict(Z)
        found = defaultdict(list)
        for i, lab in zip(rest, labels):
            (noise if lab == -1 else found[int(lab)]).append(i)
        groups += list(found.values())
    else:
        noise = rest
    groups.sort(key=len, reverse=True)
    clusters = [{"id": f"C{n}", "size": len(ix), "name": _name([failures[i] for i in ix]), "members": ix}
                for n, ix in enumerate(groups, 1)]
    return clusters, sorted(noise)


def _agglo(failures, by_sig, embedder, min_cluster_size, threshold):
    sigs = list(by_sig)
    if len(sigs) < 2:
        labels = [0] * len(sigs)
    else:
        Z = _embed(sigs, embedder)
        labels = AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                         metric="cosine", linkage="average").fit_predict(Z)
    merged = defaultdict(list)
    for sig, lab in zip(sigs, labels):
        merged[int(lab)] += by_sig[sig]
    groups = [ix for ix in merged.values() if len(ix) >= min_cluster_size]
    noise = [i for ix in merged.values() if len(ix) < min_cluster_size for i in ix]
    groups.sort(key=len, reverse=True)
    clusters = [{"id": f"C{n}", "size": len(ix), "name": _name([failures[i] for i in ix]), "members": ix}
                for n, ix in enumerate(groups, 1)]
    return clusters, sorted(noise)