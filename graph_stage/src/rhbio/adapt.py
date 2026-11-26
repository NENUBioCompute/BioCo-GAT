from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import data_path
from .io import load_raw_graph
from .utils import write_json


class RealDataAdapterError(RuntimeError):
    """Raised when an upstream PriorHG artifact is incomplete or incompatible."""


def prepare_real_data(cfg: dict[str, Any]) -> dict[str, Any]:
    """Convert PriorHG-AD v1 artifacts into the relational graph contract.

    The adapter deliberately builds CpG features from external-only columns.  In
    particular, every ``miami_*`` feature is excluded because the integrated
    global table can contain evidence from the target cohorts.
    """
    adapter = cfg.get("adapter", {})
    if not adapter.get("enabled", False):
        return {"enabled": False, "skipped": True}

    project_root = Path(cfg["_project_root"])
    source_hg = _resolve(project_root, adapter["source_hypergraph_dir"])
    kb_dir = _resolve(project_root, adapter["knowledgebase_dir"])
    output_dir = Path(cfg["data"]["root"])
    output_dir.mkdir(parents=True, exist_ok=True)

    source_manifest = _read_json(source_hg / "hypergraph_manifest.json")
    nodes = _read_tsv(source_hg / "cpg_node_index.tsv")
    hyperedges = _read_tsv(source_hg / "hyperedges.tsv")
    incidence = _read_tsv(source_hg / "incidence.tsv")
    _validate_source_graph(nodes, hyperedges, incidence, source_manifest)

    nodes = nodes.copy()
    nodes["node_index"] = pd.to_numeric(nodes["node_index"], errors="raise").astype(
        np.int64
    )
    nodes = nodes.sort_values("node_index", kind="stable").reset_index(drop=True)
    cpg_ids = nodes["cpg_id"].astype(str).str.lower().to_numpy()

    feature_table = _resolve(
        project_root,
        adapter.get(
            "prior_feature_table",
            str(Path(adapter["knowledgebase_dir"]) / "cpg_prior_features_global.tsv"),
        ),
    )
    feature_manifest = kb_dir / "prior_feature_columns.json"
    requested_features = _read_json(feature_manifest)
    if not isinstance(requested_features, list):
        raise RealDataAdapterError(f"Expected a JSON feature list: {feature_manifest}")
    excluded_prefixes = tuple(adapter.get("exclude_feature_prefixes", ["miami_"]))
    feature_names = [
        str(name)
        for name in requested_features
        if not str(name).startswith(excluded_prefixes)
    ]
    if bool(cfg["data"].get("strict_external_prior", True)):
        unsafe = [name for name in feature_names if name.startswith("miami_")]
        if unsafe:
            raise RealDataAdapterError(
                "strict_external_prior=true but target-cohort-derived MIAMI features remain: "
                + ", ".join(unsafe)
            )
    features, feature_qc = _load_aligned_features(feature_table, cpg_ids, feature_names)

    cpg_feature_path = data_path(cfg, "cpg_features")
    np.savez_compressed(
        cpg_feature_path,
        ids=cpg_ids.astype(str),
        features=features,
        feature_names=np.asarray(feature_names, dtype=str),
    )

    converted_hyperedges = hyperedges.rename(
        columns={"relation_type": "relation"}
    ).copy()
    converted_incidence = incidence.rename(
        columns={"relation_type": "relation", "membership_weight": "weight"}
    ).copy()
    converted_hyperedges.to_csv(data_path(cfg, "hyperedges"), sep="\t", index=False)
    converted_incidence.to_csv(data_path(cfg, "incidence"), sep="\t", index=False)

    hierarchy = _build_hierarchy(converted_hyperedges, kb_dir, source_manifest)
    hierarchy.to_csv(data_path(cfg, "hierarchy"), sep="\t", index=False)
    biological_pairs = _build_biological_pairs(converted_hyperedges)
    biological_pairs.to_csv(data_path(cfg, "biological_pairs"), sep="\t", index=False)

    # Reuse the production loader as the final contract check.  This catches
    # unknown IDs, relation mismatches, duplicate incidences and non-finite data.
    raw = load_raw_graph(
        cpg_feature_path,
        data_path(cfg, "hyperedges"),
        data_path(cfg, "incidence"),
        list(cfg["data"]["relations"]),
        data_path(cfg, "hierarchy", optional=True),
        data_path(cfg, "biological_pairs", optional=True),
        bool(cfg["data"].get("require_all_relations", True)),
    )
    report = {
        "enabled": True,
        "source_hypergraph_dir": str(source_hg),
        "knowledgebase_dir": str(kb_dir),
        "output_dir": str(output_dir),
        "feature_policy": "external_only",
        "excluded_feature_prefixes": list(excluded_prefixes),
        "n_cpg": int(len(raw.cpg_ids)),
        "n_cpg_features": int(raw.cpg_features.shape[1]),
        "feature_names": feature_names,
        "feature_qc": feature_qc,
        "n_hyperedges": int(len(raw.hyperedges)),
        "n_incidence": int(len(raw.incidence)),
        "n_hierarchy_pairs": int(len(hierarchy)),
        "n_biological_pairs": int(len(biological_pairs)),
        "relations": {
            str(key): int(value)
            for key, value in raw.hyperedges["relation"]
            .value_counts()
            .sort_index()
            .items()
        },
    }
    write_json(output_dir / "adapter_manifest.json", report)
    return report


def _load_aligned_features(
    path: Path, cpg_ids: np.ndarray, feature_names: list[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    if not feature_names:
        raise RealDataAdapterError(
            "No external CpG feature columns remain after leakage filtering"
        )
    header = pd.read_csv(path, sep="\t", nrows=0, encoding="utf-8-sig").columns.tolist()
    missing_columns = sorted(set(["cpg_id", *feature_names]) - set(header))
    if missing_columns:
        raise RealDataAdapterError(
            f"{path} is missing feature columns: {missing_columns}"
        )
    table = pd.read_csv(
        path,
        sep="\t",
        usecols=["cpg_id", *feature_names],
        dtype={"cpg_id": str},
        low_memory=False,
        encoding="utf-8-sig",
    )
    table["cpg_id"] = table["cpg_id"].astype(str).str.lower()
    if table["cpg_id"].duplicated().any():
        raise RealDataAdapterError(f"Duplicate CpG IDs in feature table: {path}")
    order = pd.DataFrame({"cpg_id": cpg_ids})
    aligned = order.merge(
        table, on="cpg_id", how="left", validate="one_to_one", indicator=True
    )
    missing_rows = int((aligned["_merge"] != "both").sum())
    if missing_rows:
        raise RealDataAdapterError(
            f"Feature table is incomplete: {missing_rows} graph CpGs have no feature row in {path}"
        )
    numeric = aligned[feature_names].apply(pd.to_numeric, errors="coerce")
    missing_values = {
        key: int(value) for key, value in numeric.isna().sum().items() if value
    }
    numeric = numeric.fillna(0.0)
    features = numeric.to_numpy(dtype=np.float32)
    if not np.isfinite(features).all():
        raise RealDataAdapterError(
            f"Non-finite feature values remain after conversion: {path}"
        )
    zero_variance = [
        feature_names[index]
        for index, value in enumerate(features.var(axis=0, dtype=np.float64))
        if value < 1e-12
    ]
    return features, {
        "missing_values_filled_with_zero": missing_values,
        "zero_variance_columns": zero_variance,
    }


def _build_hierarchy(
    hyperedges: pd.DataFrame, kb_dir: Path, source_manifest: dict[str, Any]
) -> pd.DataFrame:
    scope = str(source_manifest.get("pathway_scope", "leaf"))
    name = (
        "edges_gene_pathway_leaf.tsv"
        if scope == "leaf"
        else "edges_gene_pathway_all_levels.tsv"
    )
    path = kb_dir / name
    links = pd.read_csv(
        path,
        sep="\t",
        usecols=["ensembl_id", "reactome_pathway_id"],
        dtype=str,
        low_memory=False,
        encoding="utf-8-sig",
    ).drop_duplicates()
    links["ensembl_id"] = (
        links["ensembl_id"].astype(str).str.upper().str.split(".").str[0]
    )
    links["reactome_pathway_id"] = links["reactome_pathway_id"].astype(str)
    existing = set(hyperedges["hyperedge_id"].astype(str))
    frames = []
    for suffix in ("eqtm", "positional"):
        frame = pd.DataFrame(
            {
                "child_hyperedge_id": "gene_" + suffix + "::" + links["ensembl_id"],
                "parent_hyperedge_id": "pathway_"
                + suffix
                + "::"
                + links["reactome_pathway_id"],
                "pair_type": "reactome_gene_pathway_" + suffix,
            }
        )
        frame = frame[
            frame["child_hyperedge_id"].isin(existing)
            & frame["parent_hyperedge_id"].isin(existing)
        ]
        frames.append(frame)
    if not frames:
        return pd.DataFrame(
            columns=["child_hyperedge_id", "parent_hyperedge_id", "pair_type"]
        )
    return pd.concat(frames, ignore_index=True).drop_duplicates().reset_index(drop=True)


def _build_biological_pairs(hyperedges: pd.DataFrame) -> pd.DataFrame:
    relation_to_external = {
        relation: set(
            hyperedges.loc[hyperedges["relation"] == relation, "external_id"]
            .dropna()
            .astype(str)
        )
        for relation in (
            "gene_eqtm",
            "gene_positional",
            "pathway_eqtm",
            "pathway_positional",
        )
    }
    rows: list[dict[str, str]] = []
    for entity, left, right in (
        ("gene", "gene_eqtm", "gene_positional"),
        ("pathway", "pathway_eqtm", "pathway_positional"),
    ):
        for external_id in sorted(
            relation_to_external[left] & relation_to_external[right]
        ):
            rows.append(
                {
                    "hyperedge_id_a": f"{left}::{external_id}",
                    "hyperedge_id_b": f"{right}::{external_id}",
                    "pair_type": f"same_{entity}_cross_relation",
                }
            )
    return pd.DataFrame(
        rows, columns=["hyperedge_id_a", "hyperedge_id_b", "pair_type"]
    ).drop_duplicates()


def _validate_source_graph(
    nodes: pd.DataFrame,
    hyperedges: pd.DataFrame,
    incidence: pd.DataFrame,
    manifest: dict[str, Any],
) -> None:
    required = {
        "cpg_node_index.tsv": (nodes, {"cpg_id", "node_index"}),
        "hyperedges.tsv": (
            hyperedges,
            {"hyperedge_id", "relation_type", "external_id"},
        ),
        "incidence.tsv": (incidence, {"cpg_id", "hyperedge_id", "relation_type"}),
    }
    for name, (frame, columns) in required.items():
        missing = columns - set(frame.columns)
        if missing:
            raise RealDataAdapterError(f"{name} is missing columns: {sorted(missing)}")
    expected = {
        "n_nodes": len(nodes),
        "n_hyperedges": len(hyperedges),
        "n_memberships": len(incidence),
    }
    mismatches = {
        key: {"manifest": int(manifest[key]), "observed": int(value)}
        for key, value in expected.items()
        if key in manifest and int(manifest[key]) != int(value)
    }
    if mismatches:
        raise RealDataAdapterError(
            "Source hypergraph files are incomplete or stale relative to hypergraph_manifest.json: "
            + json.dumps(mismatches, ensure_ascii=False)
        )
    if (
        nodes["cpg_id"].isna().any()
        or incidence[["cpg_id", "hyperedge_id", "relation_type"]].isna().any().any()
    ):
        raise RealDataAdapterError(
            "Source graph contains truncated rows or missing identifiers"
        )


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def _read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(
        path, sep="\t", dtype=str, low_memory=False, encoding="utf-8-sig"
    )


def _read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))
