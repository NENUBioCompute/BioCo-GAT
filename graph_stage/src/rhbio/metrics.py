from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_link_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return {"roc_auc": float("nan"), "auprc": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
    }


def grouped_ranking_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    group_ids: np.ndarray,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    reciprocal_ranks: list[float] = []
    hits = {k: [] for k in ks}
    for group_id in np.unique(group_ids):
        mask = group_ids == group_id
        group_labels = labels[mask]
        group_scores = scores[mask]
        positives = np.flatnonzero(group_labels == 1)
        if len(positives) != 1:
            continue
        order = np.argsort(-group_scores, kind="stable")
        rank = int(np.flatnonzero(order == positives[0])[0]) + 1
        reciprocal_ranks.append(1.0 / rank)
        for k in ks:
            hits[k].append(float(rank <= k))
    result = {
        "mrr": float(np.mean(reciprocal_ranks)) if reciprocal_ranks else float("nan")
    }
    result.update(
        {
            f"hits_at_{k}": float(np.mean(values)) if values else float("nan")
            for k, values in hits.items()
        }
    )
    return result


def effective_rank(embeddings: np.ndarray) -> tuple[float, float]:
    x = np.asarray(embeddings, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(x, full_matrices=False, compute_uv=False)
    power = singular**2
    if power.sum() <= 0:
        return 0.0, 0.0
    probs = power / power.sum()
    entropy = -np.sum(probs * np.log(probs + 1e-12))
    rank = float(np.exp(entropy))
    return rank, rank / x.shape[1]
