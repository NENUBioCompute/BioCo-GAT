from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .utils import write_json


def validate_biological_pairs(
    embeddings: np.ndarray,
    bundle: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    pairs = bundle["biological_pairs"].cpu().numpy()
    if pairs.shape[1] == 0:
        result = {
            "available": False,
            "n_positive_pairs": 0,
            "reason": "No biological_pairs.tsv data",
        }
        write_json(cfg["paths"]["biology_validation"], result)
        return result
    rng = np.random.default_rng(int(cfg["seed"]) + 4409)
    normalized = embeddings / np.maximum(
        np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8
    )
    relation = bundle["hyperedges"]["relation"].astype(str).to_numpy()
    degree = np.asarray(bundle["hyperedge_message_degree"])
    positive_set = {(int(a), int(b)) for a, b in pairs.T} | {
        (int(b), int(a)) for a, b in pairs.T
    }
    scores: list[float] = []
    labels: list[int] = []
    for a, b in pairs.T:
        a, b = int(a), int(b)
        scores.append(float(normalized[a] @ normalized[b]))
        labels.append(1)
        candidates = np.flatnonzero(relation == relation[b])
        degree_distance = np.abs(np.log1p(degree[candidates]) - np.log1p(degree[b]))
        candidates = candidates[
            np.argsort(degree_distance, kind="stable")[: max(20, len(candidates) // 4)]
        ]
        for _ in range(int(cfg["biology"]["negative_ratio"])):
            negative = None
            for _attempt in range(100):
                candidate = int(rng.choice(candidates))
                if candidate != a and (a, candidate) not in positive_set:
                    negative = candidate
                    break
            if negative is None:
                raise RuntimeError(
                    f"Could not sample a biological negative for hyperedge {a}"
                )
            scores.append(float(normalized[a] @ normalized[negative]))
            labels.append(0)
    labels_array = np.asarray(labels)
    scores_array = np.asarray(scores)
    retrieval = _retrieval_recall(
        normalized, pairs, relation, cfg["biology"]["retrieval_k"]
    )
    result = {
        "available": True,
        "n_positive_pairs": int(pairs.shape[1]),
        "n_negative_pairs": int((labels_array == 0).sum()),
        "pair_roc_auc": float(roc_auc_score(labels_array, scores_array)),
        "pair_auprc": float(average_precision_score(labels_array, scores_array)),
        **retrieval,
    }
    write_json(cfg["paths"]["biology_validation"], result)
    return result


def _retrieval_recall(
    normalized: np.ndarray,
    pairs: np.ndarray,
    relations: np.ndarray,
    ks: list[int],
) -> dict[str, float]:
    outcomes = {int(k): [] for k in ks}
    for a, b in pairs.T:
        a, b = int(a), int(b)
        candidates = np.flatnonzero(relations == relations[b])
        candidates = candidates[candidates != a]
        similarities = normalized[candidates] @ normalized[a]
        order = candidates[np.argsort(-similarities, kind="stable")]
        for k in outcomes:
            outcomes[k].append(float(b in order[:k]))
    return {
        f"retrieval_recall_at_{k}": float(np.mean(values))
        for k, values in outcomes.items()
    }
