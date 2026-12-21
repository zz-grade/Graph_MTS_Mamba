"""Strict numeric inputs, the original fitting split, and a separate scoring path."""

import hashlib
import json
from pathlib import Path

import numpy as np
from preprocess import _rows

DESIGNS = json.loads(Path(__file__).with_name("design.json").read_text(encoding="utf-8"))


def source(root, dataset, split):
    return Path(root) / dataset / f"{dataset}_{split.upper()}.ts"


def values(root, dataset, split):
    spec = DESIGNS[dataset]
    x = np.array(
        [
            [[float(v) for v in ch.strip().split(",")] for ch in row]
            for row, _, _ in _rows(source(root, dataset, split))
        ],
        dtype="<f4",
    )
    x = np.ascontiguousarray(x.transpose(0, 2, 1))
    if (
        x.shape != (spec[split], spec["length"], spec["nvar"])
        or not np.isfinite(x).all()
        or hashlib.sha256(x.tobytes()).hexdigest() != spec[split + "_sha256"]
    ):
        raise ValueError(f"{dataset} {split} values or order differ from the fixed design")
    return x


def normalized(x, mean, std):
    return np.ascontiguousarray((x - np.asarray(mean)) / np.asarray(std), dtype=np.float32)


def fitting_data(root, dataset):
    x = values(root, dataset, "train")
    order = np.random.default_rng(2021).permutation(len(x))
    cut = round(0.2 * len(x))
    fit, val = np.sort(order[cut:]), np.sort(order[:cut])
    flat = x[fit].reshape(-1, x.shape[-1]).astype(np.float64)
    mean, std = flat.mean(0), flat.std(0)
    if not (std > 0).all():
        raise ValueError("Unexpected constant channel")
    z = normalized(x, mean, std)
    return z[fit], z[val], fit, mean, std


def metrics(y, pred):
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from sklearn.metrics.cluster import contingency_matrix

    counts = contingency_matrix(y, pred)
    match = linear_sum_assignment(-counts)
    return dict(
        ari=float(adjusted_rand_score(y, pred)),
        nmi=float(normalized_mutual_info_score(y, pred, average_method="arithmetic")),
        acc=float(counts[match].sum() / len(y)),
    )


def score(root, dataset, pred):
    # TEST labels are consumed only after predictions have been saved.
    spec = DESIGNS[dataset]
    if (
        pred.shape != (spec["test"],)
        or not np.issubdtype(pred.dtype, np.integer)
        or np.any((pred < 0) | (pred >= spec["public_k"]))
    ):
        raise ValueError("Unexpected assignment vector")
    values(root, dataset, "test")
    y = [label for _, label, _ in _rows(source(root, dataset, "test"))]
    return metrics(y, pred)
