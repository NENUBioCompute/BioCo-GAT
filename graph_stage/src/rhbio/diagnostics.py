from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, silhouette_score
from sklearn.model_selection import train_test_split

from .metrics import effective_rank
from .utils import write_json


def embedding_diagnostics(
    embeddings: np.ndarray,
    degrees: np.ndarray,
    relation_labels: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    rng = np.random.default_rng(int(cfg["seed"]) + 991)
    x = np.asarray(embeddings, dtype=np.float32)
    normalized = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    n_pairs = min(int(cfg["diagnostics"]["max_pair_samples"]), max(len(x) * 2, 1))
    left = rng.integers(0, len(x), size=n_pairs)
    right = rng.integers(0, len(x), size=n_pairs)
    different = left != right
    pairwise_cosine = np.sum(
        normalized[left[different]] * normalized[right[different]], axis=1
    )
    rank, rank_fraction = effective_rank(x)
    variance = x.var(axis=0)
    degree_r2 = _degree_regression_r2(
        x,
        np.log1p(np.asarray(degrees, dtype=np.float32)),
        min(int(cfg["diagnostics"]["degree_regression_sample"]), len(x)),
        rng,
    )
    silhouette_n = min(5000, len(x))
    silhouette_indices = rng.choice(len(x), size=silhouette_n, replace=False)
    try:
        relation_silhouette = float(
            silhouette_score(
                x[silhouette_indices],
                relation_labels[silhouette_indices],
                metric="cosine",
            )
        )
    except ValueError:
        relation_silhouette = float("nan")
    result = {
        "n_embeddings": int(x.shape[0]),
        "embedding_dim": int(x.shape[1]),
        "effective_rank": rank,
        "effective_rank_fraction": rank_fraction,
        "mean_pairwise_cosine": float(np.mean(pairwise_cosine)),
        "median_pairwise_cosine": float(np.median(pairwise_cosine)),
        "p95_pairwise_cosine": float(np.quantile(pairwise_cosine, 0.95)),
        "near_zero_variance_dimensions": int((variance < 1e-8).sum()),
        "degree_regression_r2": degree_r2,
        "relation_silhouette_cosine": relation_silhouette,
    }
    write_json(cfg["paths"]["diagnostics"], result)
    return result


def _degree_regression_r2(
    x: np.ndarray,
    y: np.ndarray,
    sample_size: int,
    rng: np.random.Generator,
) -> float:
    if len(x) < 10 or np.allclose(y, y[0]):
        return 0.0
    indices = rng.choice(len(x), size=sample_size, replace=False)
    train, test = train_test_split(indices, test_size=0.3, random_state=17)
    model = Ridge(alpha=10.0).fit(x[train], y[train])
    return float(r2_score(y[test], model.predict(x[test])))
