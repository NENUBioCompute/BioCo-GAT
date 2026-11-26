from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


class DataContractError(ValueError):
    pass


@dataclass(frozen=True)
class RawGraphData:
    cpg_ids: np.ndarray
    cpg_features: np.ndarray
    feature_names: np.ndarray
    hyperedges: pd.DataFrame
    incidence: pd.DataFrame
    hierarchy: pd.DataFrame | None
    biological_pairs: pd.DataFrame | None


def load_raw_graph(
    cpg_feature_path: str | Path,
    hyperedge_path: str | Path,
    incidence_path: str | Path,
    relations: list[str],
    hierarchy_path: str | Path | None = None,
    biological_pairs_path: str | Path | None = None,
    require_all_relations: bool = True,
) -> RawGraphData:
    cpg_ids, features, feature_names = load_cpg_features(cpg_feature_path)
    hyperedges = pd.read_csv(hyperedge_path, sep="\t", dtype=str)
    incidence = pd.read_csv(incidence_path, sep="\t", dtype=str)
    _require_columns(hyperedges, {"hyperedge_id", "relation"}, "hyperedges.tsv")
    _require_columns(incidence, {"cpg_id", "hyperedge_id", "relation"}, "incidence.tsv")
    hierarchy = _read_optional_tsv(
        hierarchy_path, {"child_hyperedge_id", "parent_hyperedge_id"}, "hierarchy.tsv"
    )
    biological_pairs = _read_optional_tsv(
        biological_pairs_path,
        {"hyperedge_id_a", "hyperedge_id_b"},
        "biological_pairs.tsv",
    )
    validate_graph_tables(
        cpg_ids,
        features,
        hyperedges,
        incidence,
        relations,
        hierarchy,
        biological_pairs,
        require_all_relations,
    )
    return RawGraphData(
        cpg_ids=cpg_ids,
        cpg_features=features,
        feature_names=feature_names,
        hyperedges=hyperedges.reset_index(drop=True),
        incidence=incidence.reset_index(drop=True),
        hierarchy=hierarchy,
        biological_pairs=biological_pairs,
    )


def load_cpg_features(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        if "ids" not in payload or "features" not in payload:
            raise DataContractError(
                "cpg_features.npz must contain 'ids' and 'features'"
            )
        ids = payload["ids"].astype(str)
        features = np.asarray(payload["features"], dtype=np.float32)
        feature_names = (
            payload["feature_names"].astype(str)
            if "feature_names" in payload
            else np.asarray([f"feature_{i}" for i in range(features.shape[1])])
        )
    if features.ndim != 2 or ids.ndim != 1 or len(ids) != features.shape[0]:
        raise DataContractError("CpG ids/features shapes are inconsistent")
    if len(feature_names) != features.shape[1]:
        raise DataContractError("feature_names length does not match features")
    return ids, features, feature_names


def validate_graph_tables(
    cpg_ids: np.ndarray,
    features: np.ndarray,
    hyperedges: pd.DataFrame,
    incidence: pd.DataFrame,
    relations: list[str],
    hierarchy: pd.DataFrame | None,
    biological_pairs: pd.DataFrame | None,
    require_all_relations: bool,
) -> None:
    if len(set(cpg_ids.tolist())) != len(cpg_ids):
        raise DataContractError("CpG identifiers are not unique")
    if not np.isfinite(features).all():
        raise DataContractError("CpG features contain NaN or infinite values")
    if hyperedges["hyperedge_id"].duplicated().any():
        raise DataContractError("hyperedge_id must be unique in hyperedges.tsv")
    allowed = set(relations)
    observed = set(hyperedges["relation"])
    unknown = observed - allowed
    if unknown:
        raise DataContractError(f"Unknown hyperedge relations: {sorted(unknown)}")
    if require_all_relations and observed != allowed:
        raise DataContractError(
            f"Missing configured relations: {sorted(allowed - observed)}"
        )
    if incidence.duplicated(["cpg_id", "hyperedge_id", "relation"]).any():
        raise DataContractError("Duplicate incidence rows were found")
    unknown_cpg = set(incidence["cpg_id"]) - set(cpg_ids.tolist())
    if unknown_cpg:
        raise DataContractError(
            f"Incidence contains {len(unknown_cpg)} unknown CpG IDs"
        )
    edge_relation = hyperedges.set_index("hyperedge_id")["relation"].to_dict()
    unknown_edges = set(incidence["hyperedge_id"]) - set(edge_relation)
    if unknown_edges:
        raise DataContractError(
            f"Incidence contains {len(unknown_edges)} unknown hyperedges"
        )
    mismatched = incidence.apply(
        lambda row: edge_relation[row["hyperedge_id"]] != row["relation"], axis=1
    )
    if mismatched.any():
        raise DataContractError(
            f"{int(mismatched.sum())} incidence rows have relation mismatches"
        )
    known_edges = set(edge_relation)
    if hierarchy is not None:
        unknown = (
            set(hierarchy["child_hyperedge_id"]) | set(hierarchy["parent_hyperedge_id"])
        ) - known_edges
        if unknown:
            raise DataContractError(
                f"Hierarchy contains {len(unknown)} unknown hyperedges"
            )
    if biological_pairs is not None:
        unknown = (
            set(biological_pairs["hyperedge_id_a"])
            | set(biological_pairs["hyperedge_id_b"])
        ) - known_edges
        if unknown:
            raise DataContractError(
                f"Biological pairs contain {len(unknown)} unknown hyperedges"
            )


def load_patient_activity(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        required = {"sample_ids", "hyperedge_ids", "activities", "channel_names"}
        missing = required - set(payload.files)
        if missing:
            raise DataContractError(
                f"Patient activity NPZ is missing {sorted(missing)}"
            )
        result = {key: payload[key] for key in required}
        for key in ("raw_sample_ids", "cohort", "partition", "labels"):
            if key in payload.files:
                result[key] = payload[key]
    result["sample_ids"] = result["sample_ids"].astype(str)
    result["hyperedge_ids"] = result["hyperedge_ids"].astype(str)
    result["channel_names"] = result["channel_names"].astype(str)
    result["activities"] = np.asarray(result["activities"], dtype=np.float32)
    shape = result["activities"].shape
    if len(shape) != 3 or shape != (
        len(result["sample_ids"]),
        len(result["hyperedge_ids"]),
        len(result["channel_names"]),
    ):
        raise DataContractError(
            "Patient activity array shape is inconsistent with IDs/channels"
        )
    if not np.isfinite(result["activities"]).all():
        raise DataContractError("Patient activities contain NaN or infinite values")
    for key in ("raw_sample_ids", "cohort", "partition", "labels"):
        if key in result and len(result[key]) != len(result["sample_ids"]):
            raise DataContractError(
                f"Patient activity metadata '{key}' has the wrong length"
            )
    return result


def _read_optional_tsv(
    path: str | Path | None, columns: set[str], name: str
) -> pd.DataFrame | None:
    if path is None or not Path(path).exists():
        return None
    frame = pd.read_csv(path, sep="\t", dtype=str)
    _require_columns(frame, columns, name)
    return frame.reset_index(drop=True)


def _require_columns(frame: pd.DataFrame, columns: set[str], name: str) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise DataContractError(f"{name} is missing columns: {sorted(missing)}")
