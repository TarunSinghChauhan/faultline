"""Group failures by root cause. Default embedder is local TF-IDF (no downloads, no keys)."""
from collections import Counter, defaultdict

from sklearn.cluster import HDBSCAN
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
    words = Counter(w for m in members for w in set(m.text.replace("<", " ").replace(">", " ").split())
                    if w not in _STOP and len(w) > 2)
    return " ".join(w for w, _ in words.most_common(4))


def cluster(failures: list[Failure], embedder="tfidf", min_cluster_size=3):
    """Return (clusters, noise_indices). clusters: list of dicts sorted by size.

    Step 1: failures with the same normalized signature form a cluster directly
            (HDBSCAN cannot form a cluster out of identical points).
    Step 2: the remaining failures are grouped by embedding similarity with HDBSCAN.
    """
    by_sig = defaultdict(list)
    for i, f in enumerate(failures):
        by_sig[f.text].append(i)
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