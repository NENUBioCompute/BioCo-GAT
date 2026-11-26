from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import data_path, ensure_output_dirs
from .io import RawGraphData, load_raw_graph
from .split import PairSet, make_grouped_negatives, split_by_hyperedge
from .utils import write_json


def prepare_graph_bundle(cfg: dict[str, Any]) -> dict[str, Any]:
    import torch
    from torch_geometric.data import HeteroData

    ensure_output_dirs(cfg)
    relations = list(cfg["data"]["relations"])
    raw = load_raw_graph(
        data_path(cfg, "cpg_features"),
        data_path(cfg, "hyperedges"),
        data_path(cfg, "incidence"),
        relations,
        data_path(cfg, "hierarchy", optional=True),
        data_path(cfg, "biological_pairs", optional=True),
        bool(cfg["data"].get("require_all_relations", True)),
    )
    seed = int(cfg["seed"])
    cpg_lookup = {value: idx for idx, value in enumerate(raw.cpg_ids.astype(str))}
    edge_ids = raw.hyperedges["hyperedge_id"].astype(str).to_numpy()
    edge_lookup = {value: idx for idx, value in enumerate(edge_ids)}
    cpg_x, feature_mean, feature_std = _standardize(raw.cpg_features)
    ratio_keys = ("message", "train", "val", "test")
    ratios = {key: float(cfg["split"][f"{key}_ratio"]) for key in ratio_keys}
    relation_splits: dict[str, Any] = {}
    full_pairs: dict[str, np.ndarray] = {}
    for relation_index, relation in enumerate(relations):
        frame = raw.incidence.loc[raw.incidence["relation"] == relation]
        pairs = np.vstack(
            [
                frame["cpg_id"].map(cpg_lookup).to_numpy(np.int64),
                frame["hyperedge_id"].map(edge_lookup).to_numpy(np.int64),
            ]
        )
        rng = np.random.default_rng(seed + 1009 * (relation_index + 1))
        relation_splits[relation] = split_by_hyperedge(
            pairs,
            ratios,
            int(cfg["split"]["min_message_members"]),
            rng,
        )
        full_pairs[relation] = pairs
    message_degree = np.zeros(len(raw.cpg_ids), dtype=np.int64)
    for relation in relations:
        np.add.at(message_degree, relation_splits[relation].message[0], 1)
    pair_sets: dict[str, dict[str, PairSet]] = {}
    for relation_index, relation in enumerate(relations):
        pair_sets[relation] = {}
        used_negatives: set[tuple[int, int]] = set()
        for split_index, split_name in enumerate(("train", "val", "test")):
            positives = getattr(relation_splits[relation], split_name)
            rng = np.random.default_rng(
                seed + 100_003 * (relation_index + 1) + split_index
            )
            pair_sets[relation][split_name] = make_grouped_negatives(
                positives,
                full_pairs[relation],
                message_degree,
                int(cfg["split"]["negatives_per_positive"]),
                int(cfg["split"]["degree_bins"]),
                rng,
                used_negatives=used_negatives,
            )
    data = HeteroData()
    data["cpg"].x = torch.from_numpy(cpg_x)
    edge_features, edge_degree = _build_hyperedge_features(
        cpg_x, len(edge_ids), relations, raw.hyperedges, relation_splits
    )
    data["hyperedge"].x = torch.from_numpy(edge_features)
    for relation in relations:
        message = torch.from_numpy(relation_splits[relation].message).long()
        data[("cpg", relation, "hyperedge")].edge_index = message
        data[("hyperedge", f"rev_{relation}", "cpg")].edge_index = message.flip(0)
    hierarchy_pairs = _map_pairs(
        raw.hierarchy,
        edge_lookup,
        "child_hyperedge_id",
        "parent_hyperedge_id",
    )
    biological_pairs = _map_pairs(
        raw.biological_pairs,
        edge_lookup,
        "hyperedge_id_a",
        "hyperedge_id_b",
    )
    bundle = {
        "data": data,
        "relations": relations,
        "pair_sets": pair_sets,
        "cpg_ids": raw.cpg_ids.astype(str),
        "hyperedge_ids": edge_ids,
        "hyperedges": raw.hyperedges,
        "feature_names": raw.feature_names.astype(str),
        "feature_mean": feature_mean,
        "feature_std": feature_std,
        "cpg_message_degree": message_degree,
        "hyperedge_message_degree": edge_degree,
        "hierarchy_pairs": torch.from_numpy(hierarchy_pairs).long(),
        "biological_pairs": torch.from_numpy(biological_pairs).long(),
        "config_seed": seed,
    }
    graph_path = Path(cfg["paths"]["graph_bundle"])
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, graph_path)
    _write_mappings_and_summary(
        cfg, raw, edge_ids, message_degree, edge_degree, relation_splits, pair_sets
    )
    return bundle


def load_graph_bundle(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    import torch

    return torch.load(path, map_location=map_location, weights_only=False)


def _build_hyperedge_features(
    cpg_x: np.ndarray,
    n_edges: int,
    relations: list[str],
    hyperedges: pd.DataFrame,
    splits: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    relation_one_hot = np.zeros((n_edges, len(relations)), dtype=np.float32)
    relation_lookup = {relation: idx for idx, relation in enumerate(relations)}
    for edge_idx, relation in enumerate(hyperedges["relation"]):
        relation_one_hot[edge_idx, relation_lookup[relation]] = 1.0
    sums = np.zeros((n_edges, cpg_x.shape[1]), dtype=np.float32)
    degree = np.zeros(n_edges, dtype=np.int64)
    for relation in relations:
        pairs = splits[relation].message
        if pairs.shape[1] == 0:
            continue
        np.add.at(sums, pairs[1], cpg_x[pairs[0]])
        np.add.at(degree, pairs[1], 1)
    # NumPy promotes float32 / int64 to float64; keep PyTorch node features in
    # one dtype so the first linear layer works on both demo and real data.
    means = (sums / np.maximum(degree[:, None], 1)).astype(np.float32, copy=False)
    # Do not expose degree as an input feature: link prediction should not be
    # solved by a trivial hyperedge-size shortcut. Degree is retained only for
    # diagnostics and degree-matched negative sampling.
    return (
        np.concatenate([relation_one_hot, means], axis=1).astype(
            np.float32, copy=False
        ),
        degree,
    )


def _standardize(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = features.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = features.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-8] = 1.0
    return ((features - mean) / std).astype(np.float32), mean, std


def _map_pairs(
    frame: pd.DataFrame | None,
    lookup: dict[str, int],
    left: str,
    right: str,
) -> np.ndarray:
    if frame is None or frame.empty:
        return np.empty((2, 0), dtype=np.int64)
    return np.vstack(
        [
            frame[left].map(lookup).to_numpy(np.int64),
            frame[right].map(lookup).to_numpy(np.int64),
        ]
    )


def _write_mappings_and_summary(
    cfg: dict[str, Any],
    raw: RawGraphData,
    edge_ids: np.ndarray,
    cpg_degree: np.ndarray,
    edge_degree: np.ndarray,
    splits: dict[str, Any],
    pair_sets: dict[str, dict[str, PairSet]],
) -> None:
    artifact_dir = Path(cfg["paths"]["artifact_dir"])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"cpg_index": np.arange(len(raw.cpg_ids)), "cpg_id": raw.cpg_ids}
    ).to_csv(artifact_dir / "cpg_mapping.tsv", sep="\t", index=False)
    edge_mapping = _indexed_hyperedge_mapping(raw.hyperedges)
    edge_mapping["message_degree"] = edge_degree
    edge_mapping.to_csv(artifact_dir / "hyperedge_mapping.tsv", sep="\t", index=False)
    summary = {
        "n_cpg": len(raw.cpg_ids),
        "n_hyperedges": len(edge_ids),
        "n_cpg_features": raw.cpg_features.shape[1],
        "n_incidence": len(raw.incidence),
        "isolated_cpg_after_split": int((cpg_degree == 0).sum()),
        "isolated_hyperedges_after_split": int((edge_degree == 0).sum()),
        "relations": {},
    }
    for relation in cfg["data"]["relations"]:
        summary["relations"][relation] = {
            name: int(getattr(splits[relation], name).shape[1])
            for name in ("message", "train", "val", "test")
        }
        summary["relations"][relation]["train_labeled_pairs"] = int(
            len(pair_sets[relation]["train"].labels)
        )
    write_json(artifact_dir / "graph_summary.json", summary)


def _indexed_hyperedge_mapping(hyperedges: pd.DataFrame) -> pd.DataFrame:
    """Return a mapping with the v3 row index while preserving a v1 index safely."""
    mapping = hyperedges.copy()
    expected = np.arange(len(mapping), dtype=np.int64)
    if "hyperedge_index" in mapping.columns:
        existing = pd.to_numeric(
            mapping.pop("hyperedge_index"), errors="coerce"
        ).to_numpy()
        if np.array_equal(existing, expected):
            mapping.insert(0, "hyperedge_index", expected)
        else:
            # The encoder indexes rows in the converted table.  Retain a
            # non-matching upstream index as provenance without confusing it
            # with the active v3 row index.
            mapping.insert(0, "source_hyperedge_index", existing)
            mapping.insert(0, "hyperedge_index", expected)
    else:
        mapping.insert(0, "hyperedge_index", expected)
    return mapping
