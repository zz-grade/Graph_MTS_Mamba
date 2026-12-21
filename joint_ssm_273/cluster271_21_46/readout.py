"""Two training proposals, one 46-only nearest-centroid rule at deployment."""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin
from sklearn.preprocessing import StandardScaler, normalize
from threadpoolctl import threadpool_limits


def _matrix(x, width=None):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite [sample, feature] matrix")
    if width is not None and x.shape[1] != width:
        raise ValueError(f"Expected {width} features per sequence")
    return x


def _lloyd(x, k, init, seed):
    if not isinstance(k, (int, np.integer)) or not 1 < k <= len(x):
        raise ValueError("Expected 1 < K <= number of training sequences")
    m = KMeans(
        n_clusters=k,
        init=init,
        random_state=seed,
        algorithm="lloyd",
        n_init=50 if isinstance(init, str) else 1,
        max_iter=300,
    ).fit(x)
    if np.unique(m.labels_).size != k or not np.isfinite(m.inertia_):
        raise ValueError("Empty training cluster or invalid objective")
    return m


def _start(x, labels, k):
    # Transfer only membership. A centroid from another space is never reused.
    return np.stack([x[labels == i].mean(axis=0) for i in range(k)])


@dataclass
class Centers:
    mean: np.ndarray
    scale: np.ndarray
    centers: np.ndarray

    def __post_init__(self):
        c = _matrix(self.centers)
        if self.mean.shape != (c.shape[1],) or self.scale.shape != self.mean.shape:
            raise ValueError("Scaler and centers differ in width")
        if not (
            np.isfinite(self.mean).all()
            and np.isfinite(self.scale).all()
            and (self.scale > 0).all()
            and len(c) > 1
        ):
            raise ValueError("Invalid scaler or centers")

    def predict(self, x):
        x = _matrix(x, self.mean.size)
        with threadpool_limits(limits=1):
            z = normalize((x - self.mean) / self.scale)
            return pairwise_distances_argmin(z, self.centers, metric="euclidean")

    def save(self, path):
        with open(path, "xb") as f:
            np.savez(f, mean=self.mean, scale=self.scale, centers=self.centers)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(f["mean"], f["scale"], f["centers"])


def fit_single(x, k, seed=2021):
    x = _matrix(x)
    with threadpool_limits(limits=1):
        scale = StandardScaler().fit(x)
        result = _lloyd(normalize(scale.transform(x)), k, "k-means++", seed)
        return Centers(scale.mean_, scale.scale_, result.cluster_centers_)


def fit_pair(train21, train46, *, ids21, ids46, k, seed=2021):
    """Return 46-only deployment parameters and TRAIN-only selection diagnostics.

    Inputs are unscaled sequence summaries of the same ordered fitting cases.
    ids21 and ids46 are case identities, never classes or predicted groups.
    """
    a, b = _matrix(train21), _matrix(train46)
    i, j = np.asarray(ids21), np.asarray(ids46)
    if (
        a.shape != b.shape
        or i.shape != (len(a),)
        or not np.array_equal(i, j)
        or np.unique(i).size != len(a)
    ):
        raise ValueError("Need aligned views with unique, identical ordered sample IDs")
    with threadpool_limits(limits=1):
        s21, s46 = StandardScaler().fit(a), StandardScaler().fit(b)
        x, y = normalize(s21.transform(a)), normalize(s46.transform(b))
        joined = np.concatenate((x, y), axis=1) / np.sqrt(2.0)
        proposals = {}
        scores = {}
        for key, view in (("21", x), ("46", y)):
            proposal = _lloyd(view, k, "k-means++", seed).labels_.copy()
            proposals[key] = proposal
            joint = _lloyd(joined, k, _start(joined, proposal, k), seed)
            scores[key] = float(joint.inertia_)
        choice = "21" if scores["21"] <= scores["46"] else "46"
        # Use the ORIGINAL proposal, not the Lloyd labels from the joined space.
        final = _lloyd(y, k, _start(y, proposals[choice], k), seed)
        return (
            Centers(s46.mean_, s46.scale_, final.cluster_centers_),
            {"start": choice, "train_inertia": scores, "final_inertia_46": float(final.inertia_)},
        )
