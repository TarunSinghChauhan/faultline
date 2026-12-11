"""`faultline verify`: after a fix, which failure clusters closed, shrank, stayed, or are new?"""
import numpy as np

from .cluster import _embed


def verify(before, after, clusters, embedder="tfidf", sim=0.5):
    """Assign each failure in `after` to the nearest `before` cluster by cosine similarity.
    Returns {"rows": [...], "new": count of failures that match no earlier cluster}."""
    texts = [f.text for f in before] + [f.text for f in after]
    Z = np.asarray(_embed(texts, embedder))
    zb, za = Z[:len(before)], Z[len(before):]
    cents = []
    for c in clusters:
        v = zb[c["members"]].mean(axis=0)
        cents.append(v / (np.linalg.norm(v) or 1))
    counts = [0] * len(clusters)
    new = 0
    for v in za:
        if not cents:
            new += 1
            continue
        s = np.array(cents) @ (v / (np.linalg.norm(v) or 1))
        j = int(s.argmax())
        if s[j] >= sim:
            counts[j] += 1
        else:
            new += 1
    rows = []
    for c, a in zip(clusters, counts):
        status = "closed" if a == 0 else "smaller" if a < c["size"] else "same or worse"
        rows.append({"id": c["id"], "name": c["name"], "before": c["size"], "after": a, "status": status})
    return {"rows": rows, "new": new}