from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from .metrics import binary_link_metrics, grouped_ranking_metrics
from .trainer import load_trained_model, score_pair_set


def evaluate_structure(bundle: dict[str, Any], cfg: dict[str, Any]) -> pd.DataFrame:
    model, data, device, _ = load_trained_model(bundle, cfg)
    import torch

    with torch.no_grad():
        torch_embeddings = model(data.x_dict, data.edge_index_dict)
    rows: list[dict[str, Any]] = []
    gnn_scores: dict[str, np.ndarray] = {}
    for relation in bundle["relations"]:
        pair_set = bundle["pair_sets"][relation]["test"]
        gnn_scores[relation] = score_pair_set(
            model,
            torch_embeddings,
            relation,
            pair_set,
            device,
            int(cfg["training"].get("pair_chunk_size", 200000)),
        )
    rows.extend(_rows_for_method("gnn", bundle, gnn_scores))
    svd_cpg, svd_edge = fit_svd_embeddings(bundle, int(cfg["baselines"]["svd_dim"]))
    rows.extend(_rows_for_embeddings("svd", bundle, svd_cpg, svd_edge))
    cpg_degree = np.asarray(bundle["cpg_message_degree"], dtype=np.float64)
    edge_degree = np.asarray(bundle["hyperedge_message_degree"], dtype=np.float64)
    degree_scores = {
        relation: np.log1p(
            cpg_degree[bundle["pair_sets"][relation]["test"].edge_index[0]]
        )
        + np.log1p(edge_degree[bundle["pair_sets"][relation]["test"].edge_index[1]])
        for relation in bundle["relations"]
    }
    rows.extend(_rows_for_method("degree", bundle, degree_scores))
    output_dim = int(cfg["model"]["output_dim"])
    for seed in cfg["baselines"].get("random_seeds", []):
        rng = np.random.default_rng(int(seed))
        random_cpg = rng.normal(size=(len(bundle["cpg_ids"]), output_dim)).astype(
            np.float32
        )
        random_edge = rng.normal(
            size=(len(bundle["hyperedge_ids"]), output_dim)
        ).astype(np.float32)
        rows.extend(
            _rows_for_embeddings(f"random_{seed}", bundle, random_cpg, random_edge)
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(cfg["paths"]["structure_metrics"], index=False)
    return frame


def fit_svd_embeddings(
    bundle: dict[str, Any], dimension: int
) -> tuple[np.ndarray, np.ndarray]:
    n_cpg = len(bundle["cpg_ids"])
    n_edge = len(bundle["hyperedge_ids"])
    row_parts: list[np.ndarray] = []
    col_parts: list[np.ndarray] = []
    for relation in bundle["relations"]:
        edge_index = (
            bundle["data"][("cpg", relation, "hyperedge")].edge_index.cpu().numpy()
        )
        row_parts.append(edge_index[0])
        col_parts.append(edge_index[1])
    rows = np.concatenate(row_parts)
    cols = np.concatenate(col_parts)
    matrix = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n_cpg, n_edge)
    )
    rank = max(1, min(dimension, min(matrix.shape) - 1))
    svd = TruncatedSVD(n_components=rank, random_state=17)
    cpg = svd.fit_transform(matrix).astype(np.float32)
    edge = svd.components_.T.astype(np.float32)
    return cpg, edge


def _rows_for_embeddings(
    method: str,
    bundle: dict[str, Any],
    cpg_embeddings: np.ndarray,
    edge_embeddings: np.ndarray,
) -> list[dict[str, Any]]:
    scores = {}
    for relation in bundle["relations"]:
        pairs = bundle["pair_sets"][relation]["test"].edge_index
        scores[relation] = np.einsum(
            "ij,ij->i", cpg_embeddings[pairs[0]], edge_embeddings[pairs[1]]
        )
    return _rows_for_method(method, bundle, scores)


def _rows_for_method(
    method: str, bundle: dict[str, Any], scores: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    rows = []
    for relation in bundle["relations"]:
        pair_set = bundle["pair_sets"][relation]["test"]
        metrics = binary_link_metrics(pair_set.labels, scores[relation])
        metrics.update(
            grouped_ranking_metrics(
                pair_set.labels, scores[relation], pair_set.group_ids
            )
        )
        rows.append(
            {
                "method": method,
                "relation": relation,
                **metrics,
                "n_pairs": len(pair_set.labels),
            }
        )
    macro = {
        key: float(np.nanmean([row[key] for row in rows]))
        for key in ("roc_auc", "auprc", "mrr", "hits_at_1", "hits_at_5", "hits_at_10")
    }
    rows.append(
        {
            "method": method,
            "relation": "MACRO",
            **macro,
            "n_pairs": sum(row["n_pairs"] for row in rows),
        }
    )
    return rows
