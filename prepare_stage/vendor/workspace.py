from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml


class WorkspaceError(RuntimeError):
    """Raised when a research-workspace artifact violates its data contract."""


def load_workspace_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).expanduser().resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "workspace" not in cfg:
        raise WorkspaceError(f"Missing workspace configuration: {config_path}")
    configured = os.environ.get("PRIORHG_PROJECT_ROOT") or cfg.get("project_root")
    root = Path(configured).expanduser() if configured else config_path.parent.parent
    if not root.is_absolute():
        root = (config_path.parent.parent / root).resolve()
    return cfg, root.resolve()


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(path: Path, *, hash_limit: int = 64 * 1024 * 1024) -> dict[str, Any]:
    stat = path.stat()
    result: dict[str, Any] = {
        "path": str(path),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if stat.st_size <= hash_limit:
        result["sha256"] = sha256(path)
    return result


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary, path)


def _atomic_csv(frame: pd.DataFrame, path: Path, *, sep: str = ",") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, sep=sep, index=False, encoding="utf-8")
    os.replace(temporary, path)


def read_common_probes(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".tsv", ".csv"}:
        sep = "\t" if path.suffix.lower() == ".tsv" else ","
        table = pd.read_csv(path, sep=sep, dtype=str, encoding="utf-8-sig")
        candidates = ["cpg_id", "probe_id", "probe", "cpg", "ilmnid"]
        column = next((name for name in candidates if name in table.columns), table.columns[0])
        values = table[column].tolist()
    else:
        values = path.read_text(encoding="utf-8-sig").splitlines()
    probes = [str(value).strip().lower() for value in values if str(value).strip()]
    if not probes:
        raise WorkspaceError(f"No probes found in {path}")
    invalid = [value for value in probes if not re.fullmatch(r"cg\d+", value)]
    if invalid:
        raise WorkspaceError(f"Invalid CpG identifiers in {path}: {invalid[:5]}")
    duplicates = pd.Series(probes).duplicated()
    if duplicates.any():
        raise WorkspaceError(f"Duplicate CpGs in {path}: {pd.Series(probes)[duplicates].head().tolist()}")
    return probes


def _read_matrix(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".rds":
        try:
            import pyreadr
        except ImportError as exc:  # pragma: no cover - dependency message
            raise WorkspaceError(
                "Reading RDS requires pyreadr. Install requirements.txt in this project."
            ) from exc
        objects = pyreadr.read_r(str(path))
        if len(objects) != 1:
            raise WorkspaceError(f"Expected exactly one object in {path}, found {len(objects)}")
        frame = next(iter(objects.values()))
        if not isinstance(frame, pd.DataFrame):
            frame = pd.DataFrame(frame)
        return frame
    if suffix in {".csv", ".tsv", ".txt"}:
        sep = "\t" if suffix in {".tsv", ".txt"} else ","
        frame = pd.read_csv(path, sep=sep, low_memory=False, encoding="utf-8-sig")
        if frame.shape[1] > 1:
            first = frame.iloc[:, 0].astype(str).str.lower()
            if first.str.fullmatch(r"cg\d+").all():
                frame = frame.set_index(frame.columns[0])
        return frame
    raise WorkspaceError(f"Unsupported matrix format: {path}")


def _meaningful_axis_labels(axis: pd.Index) -> bool:
    if isinstance(axis, pd.RangeIndex):
        return False
    values = [str(value) for value in axis[: min(10, len(axis))]]
    return bool(values) and values != [str(i) for i in range(len(values))]


def _positions(expected: list[str], observed: Iterable[Any], *, lower: bool, label: str) -> np.ndarray:
    expected_key = [value.lower() for value in expected] if lower else expected
    observed_text = [str(value).strip() for value in observed]
    observed_key = [value.lower() for value in observed_text] if lower else observed_text
    if len(observed_key) != len(set(observed_key)):
        raise WorkspaceError(f"Duplicate {label} labels in matrix")
    lookup = {value: index for index, value in enumerate(observed_key)}
    missing = [value for value in expected_key if value not in lookup]
    extra = set(observed_key) - set(expected_key)
    if missing or extra:
        raise WorkspaceError(
            f"Matrix {label} labels differ from contract: missing={missing[:5]}, extra={list(extra)[:5]}"
        )
    return np.asarray([lookup[value] for value in expected_key], dtype=np.int64)


def _write_matrix_npy(
    frame: pd.DataFrame,
    output: Path,
    probes: list[str],
    samples: list[str],
    layout: str,
    chunk_size: int,
) -> dict[str, Any]:
    expected_shape = (
        (len(probes), len(samples)) if layout == "probes_by_samples" else (len(samples), len(probes))
    )
    if tuple(frame.shape) != expected_shape:
        raise WorkspaceError(
            f"Matrix shape {frame.shape} does not match {layout} contract {expected_shape}"
        )
    if layout == "probes_by_samples":
        probe_positions = (
            _positions(probes, frame.index, lower=True, label="probe")
            if _meaningful_axis_labels(frame.index)
            else np.arange(len(probes), dtype=np.int64)
        )
        sample_positions = (
            _positions(samples, frame.columns, lower=False, label="sample")
            if _meaningful_axis_labels(frame.columns)
            else np.arange(len(samples), dtype=np.int64)
        )
    else:
        sample_positions = (
            _positions(samples, frame.index, lower=False, label="sample")
            if _meaningful_axis_labels(frame.index)
            else np.arange(len(samples), dtype=np.int64)
        )
        probe_positions = (
            _positions(probes, frame.columns, lower=True, label="probe")
            if _meaningful_axis_labels(frame.columns)
            else np.arange(len(probes), dtype=np.int64)
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    target = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32, shape=(len(samples), len(probes))
    )
    minimum, maximum = np.inf, -np.inf
    for start in range(0, len(probes), chunk_size):
        stop = min(start + chunk_size, len(probes))
        selected_probes = probe_positions[start:stop]
        if layout == "probes_by_samples":
            values = frame.iloc[selected_probes, sample_positions].to_numpy(dtype=np.float32).T
        else:
            values = frame.iloc[sample_positions, selected_probes].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise WorkspaceError(f"Non-finite beta values in {output.name}, probes {start}:{stop}")
        minimum = min(minimum, float(values.min()))
        maximum = max(maximum, float(values.max()))
        target[:, start:stop] = values
    target.flush()
    del target
    if minimum < -1e-5 or maximum > 1.00001:
        temporary.unlink(missing_ok=True)
        raise WorkspaceError(f"Beta values outside [0, 1]: min={minimum}, max={maximum}")
    os.replace(temporary, output)
    return {
        "shape": [len(samples), len(probes)],
        "dtype": "float32",
        "orientation": "samples_by_probes",
        "min": minimum,
        "max": maximum,
    }


def _unified_pheno(path: Path, cohort: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"sample_id": str, "participant_id": str})
    required = {"sample_id", "diagnosis"}
    if missing := required - set(frame.columns):
        raise WorkspaceError(f"{path} is missing phenotype columns: {sorted(missing)}")
    if frame["sample_id"].isna().any() or frame["sample_id"].duplicated().any():
        raise WorkspaceError(f"{path} has missing or duplicate sample_id values")
    if "keep_final_sample_qc" in frame.columns:
        keep = frame["keep_final_sample_qc"].astype(str).str.lower().isin({"true", "1", "yes"})
        if not keep.all():
            raise WorkspaceError(
                f"{path} contains {(~keep).sum()} rows not passing final QC; input matrix must contain final samples only"
            )
    diagnosis = frame["diagnosis"].astype(str).str.strip().str.upper()
    diagnosis = diagnosis.replace({"CONTROL": "CN", "NORMAL": "CN", "CASE": "AD"})
    if unknown := sorted(set(diagnosis) - {"CN", "AD"}):
        raise WorkspaceError(f"Unsupported diagnosis labels in {path}: {unknown}")
    frame["diagnosis"] = diagnosis
    if "participant_id" not in frame.columns:
        frame["participant_id"] = frame["sample_id"]
    missing_participant = frame["participant_id"].isna() | (frame["participant_id"].str.strip() == "")
    frame.loc[missing_participant, "participant_id"] = frame.loc[missing_participant, "sample_id"]
    if "cohort" in frame.columns:
        frame["cohort"] = cohort
    else:
        insert_at = min(2, len(frame.columns))
        frame.insert(insert_at, "cohort", cohort)
    if "matrix_index" in frame.columns:
        frame = frame.drop(columns="matrix_index")
    frame.insert(1, "matrix_index", np.arange(len(frame), dtype=np.int64))
    return frame


def export_preprocessed_inputs(
    cfg: dict[str, Any], root: Path, *, overwrite: bool = False
) -> dict[str, Any]:
    workspace = cfg["workspace"]
    input_dir = resolve(root, workspace["preprocessed_input_dir"])
    output_dir = resolve(root, workspace["export_dir"])
    common_source = input_dir / workspace.get("common_probes_file", "common_probes.txt")
    probes = read_common_probes(common_source)
    common_sha = hashlib.sha256("\n".join(probes).encode("utf-8")).hexdigest()
    manifest_path = output_dir / "export_manifest.json"
    source_fingerprints: dict[str, Any] = {"common_probes": fingerprint(common_source)}
    for cohort, values in workspace["cohorts"].items():
        source_fingerprints[f"{cohort}.matrix"] = fingerprint(input_dir / values["matrix"])
        source_fingerprints[f"{cohort}.pheno"] = fingerprint(input_dir / values["pheno"])
    if manifest_path.exists() and not overwrite:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = [output_dir / "common_probes.tsv"]
        for cohort in workspace["cohorts"]:
            expected.extend([output_dir / cohort / "beta_common.npy", output_dir / cohort / "pheno.csv"])
        if existing.get("source_fingerprints") == source_fingerprints and all(path.exists() for path in expected):
            return {**existing, "skipped": True}
        raise WorkspaceError(
            f"Export directory is stale or incomplete: {output_dir}. Re-run with --overwrite."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    common_table = pd.DataFrame(
        {"cpg_id": probes, "common_index": np.arange(len(probes), dtype=np.int64)}
    )
    _atomic_csv(common_table, output_dir / "common_probes.tsv", sep="\t")
    cohort_reports: dict[str, Any] = {}
    layout_default = str(workspace.get("matrix_layout", "probes_by_samples"))
    if layout_default not in {"probes_by_samples", "samples_by_probes"}:
        raise WorkspaceError(f"Unsupported matrix_layout: {layout_default}")
    chunk_size = int(workspace.get("probe_chunk_size", 5000))
    for cohort, values in workspace["cohorts"].items():
        phenotype = _unified_pheno(input_dir / values["pheno"], str(cohort))
        cohort_dir = output_dir / str(cohort)
        cohort_dir.mkdir(parents=True, exist_ok=True)
        matrix_path = input_dir / values["matrix"]
        matrix = _read_matrix(matrix_path)
        matrix_report = _write_matrix_npy(
            matrix,
            cohort_dir / "beta_common.npy",
            probes,
            phenotype["sample_id"].astype(str).tolist(),
            str(values.get("layout", layout_default)),
            chunk_size,
        )
        del matrix
        _atomic_csv(phenotype, cohort_dir / "pheno.csv")
        cohort_reports[str(cohort)] = {
            **matrix_report,
            "n_samples": int(len(phenotype)),
            "n_participants": int(phenotype["participant_id"].nunique()),
            "class_counts": {str(k): int(v) for k, v in phenotype["diagnosis"].value_counts().items()},
            "beta": str(cohort_dir / "beta_common.npy"),
            "pheno": str(cohort_dir / "pheno.csv"),
        }
    report = {
        "schema_version": "PriorHG-AD-export-v1",
        "n_common_probes": len(probes),
        "common_probe_order_sha256": common_sha,
        "source_fingerprints": source_fingerprints,
        "cohorts": cohort_reports,
    }
    write_json(manifest_path, report)
    return report


def _filter_tsv(
    source: Path,
    target: Path,
    allowed: set[str],
    *,
    chunksize: int = 200_000,
) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    written = 0
    header = True
    for chunk in pd.read_csv(source, sep="\t", dtype=str, chunksize=chunksize, low_memory=False, encoding="utf-8-sig"):
        if "cpg_id" not in chunk.columns:
            raise WorkspaceError(f"{source} has no cpg_id column")
        keep = chunk["cpg_id"].astype(str).str.lower().isin(allowed)
        selected = chunk.loc[keep].copy()
        if not selected.empty:
            selected["cpg_id"] = selected["cpg_id"].astype(str).str.lower()
            selected.to_csv(temporary, sep="\t", index=False, mode="w" if header else "a", header=header, encoding="utf-8")
            written += len(selected)
            header = False
    if header:
        columns = pd.read_csv(source, sep="\t", nrows=0, encoding="utf-8-sig").columns
        pd.DataFrame(columns=columns).to_csv(temporary, sep="\t", index=False, encoding="utf-8")
    os.replace(temporary, target)
    return written


def align_knowledgebase(
    cfg: dict[str, Any], root: Path, *, overwrite: bool = False
) -> dict[str, Any]:
    workspace = cfg["workspace"]
    export_dir = resolve(root, workspace["export_dir"])
    source_dir = resolve(root, workspace["source_knowledgebase_dir"])
    target_dir = resolve(root, workspace["knowledgebase_dir"])
    probes = read_common_probes(export_dir / "common_probes.tsv")
    allowed = set(probes)
    common_sha = hashlib.sha256("\n".join(probes).encode("utf-8")).hexdigest()
    manifest_path = target_dir / "knowledgebase_manifest.json"
    if manifest_path.exists() and not overwrite:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("common_probe_order_sha256") == common_sha:
            required = [target_dir / "nodes_cpg.tsv", target_dir / "edges_cpg_gene.tsv", target_dir / "cpg_prior_features_global.tsv"]
            if all(path.exists() for path in required):
                return {**existing, "skipped": True}
        raise WorkspaceError(f"Aligned knowledge base is stale: {target_dir}. Re-run with --overwrite.")
    target_dir.mkdir(parents=True, exist_ok=True)

    nodes = pd.read_csv(source_dir / "nodes_cpg.tsv", sep="\t", dtype=str, low_memory=False, encoding="utf-8-sig")
    nodes["cpg_id"] = nodes["cpg_id"].astype(str).str.lower()
    if nodes["cpg_id"].duplicated().any():
        raise WorkspaceError("Source knowledge base has duplicate CpG nodes")
    indexed = nodes.set_index("cpg_id")
    missing = [probe for probe in probes if probe not in indexed.index]
    if missing:
        raise WorkspaceError(f"Source knowledge base misses {len(missing)} common probes: {missing[:5]}")
    aligned_nodes = indexed.loc[probes].reset_index()
    aligned_nodes["node_index"] = np.arange(len(aligned_nodes), dtype=np.int64)
    _atomic_csv(aligned_nodes, target_dir / "nodes_cpg.tsv", sep="\t")

    counts: dict[str, int] = {"nodes_cpg.tsv": len(aligned_nodes)}
    filter_files = ["edges_cpg_gene.tsv"]
    prior_files = ["cpg_prior_features_global.tsv"] + [
        f"cpg_prior_features_outer_{cohort}.tsv" for cohort in workspace["cohorts"]
    ]
    for name in filter_files + prior_files:
        counts[name] = _filter_tsv(source_dir / name, target_dir / name, allowed)
    for name in prior_files:
        table = pd.read_csv(target_dir / name, sep="\t", dtype={"cpg_id": str}, low_memory=False)
        if table["cpg_id"].duplicated().any() or set(table["cpg_id"]) != allowed:
            raise WorkspaceError(f"Aligned prior table does not exactly cover common probes: {name}")
        table = table.set_index("cpg_id").loc[probes].reset_index()
        _atomic_csv(table, target_dir / name, sep="\t")

    static_files = [
        "nodes_gene.tsv", "nodes_pathway.tsv", "nodes_disease.tsv", "gene_xref.tsv",
        "edges_gene_ad.tsv", "edges_gene_pathway_leaf.tsv", "edges_gene_pathway_all_levels.tsv",
        "adsp_unmapped_genes.tsv", "prior_feature_columns.json",
    ]
    for name in static_files:
        source = source_dir / name
        if source.exists():
            shutil.copy2(source, target_dir / name)
            if source.suffix == ".tsv":
                counts[name] = sum(1 for _ in source.open("r", encoding="utf-8-sig")) - 1

    include_direct = bool(workspace.get("include_direct_evidence", False))
    direct_source = source_dir / "edges_cpg_ad_direct.tsv"
    if include_direct:
        counts[direct_source.name] = _filter_tsv(direct_source, target_dir / direct_source.name, allowed)
    else:
        write_json(
            target_dir / "edges_cpg_ad_direct.provenance.json",
            {"materialized": False, "reason": "large optional evidence table", "source": fingerprint(direct_source)},
        )

    qc = pd.DataFrame([{"metric": f"n_rows.{name}", "value": value} for name, value in sorted(counts.items())])
    _atomic_csv(qc, target_dir / "knowledgebase_qc.tsv", sep="\t")
    report = {
        "schema_version": "PriorHG-AD-aligned-KB-v1",
        "alignment_method": "filter integrated external knowledge to fixed common probe universe",
        "source_knowledgebase": str(source_dir),
        "source_manifest": fingerprint(source_dir / "knowledgebase_manifest.json"),
        "cpg_universe_size": len(probes),
        "common_probe_order_sha256": common_sha,
        "direct_evidence_materialized": include_direct,
        "row_counts": counts,
        "folds": list(workspace["cohorts"]),
        "no_single_prior_scalar": True,
    }
    write_json(manifest_path, report)
    return report


def _bool_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def _norm_ensg(value: Any) -> str:
    text = "" if pd.isna(value) else str(value).strip().upper()
    return text.split(".")[0] if text else ""


def _add_groups(
    groups: dict[str, set[str]],
    relation: str,
    cpg_to_idx: dict[str, int],
    incidence: list[dict[str, Any]],
    hyperedges: list[dict[str, Any]],
    minimum: int,
    maximum: int,
    *,
    attributes: dict[str, dict[str, Any]] | None = None,
    names: dict[str, str] | None = None,
) -> None:
    # cpg_to_idx is already a hash table. Rebuilding a 370k-item set for every
    # biological group is quadratic in practice on the production graph.
    for external_id in sorted(groups):
        members = sorted(
            {
                cpg
                for value in groups[external_id]
                if (cpg := str(value).lower()) in cpg_to_idx
            }
        )
        if not minimum <= len(members) <= maximum:
            continue
        index = len(hyperedges)
        attrs = (attributes or {}).get(external_id, {})
        hyperedge_id = f"{relation}::{external_id}"
        hyperedges.append(
            {
                "hyperedge_index": index,
                "hyperedge_id": hyperedge_id,
                "relation_type": relation,
                "external_id": external_id,
                "hyperedge_name": (names or {}).get(external_id, external_id),
                "n_members": len(members),
                "adsp_supported": attrs.get("adsp_supported", False),
                "adsp_cross_analysis": attrs.get("adsp_cross_analysis", False),
                "adsp_cross_ancestry": attrs.get("adsp_cross_ancestry", False),
                "adsp_max_n_support_profiles": attrs.get("adsp_max_n_support_profiles", 0),
            }
        )
        incidence.extend(
            {
                "cpg_id": cpg,
                "cpg_node_index": cpg_to_idx[cpg],
                "hyperedge_index": index,
                "hyperedge_id": hyperedge_id,
                "relation_type": relation,
                "membership_weight": 1.0,
            }
            for cpg in members
        )


def build_hypergraph(
    cfg: dict[str, Any], root: Path, *, overwrite: bool = False
) -> dict[str, Any]:
    workspace = cfg["workspace"]
    kb_dir = resolve(root, workspace["knowledgebase_dir"])
    output_dir = resolve(root, workspace["hypergraph_dir"])
    manifest_path = output_dir / "hypergraph_manifest.json"
    kb_manifest = json.loads((kb_dir / "knowledgebase_manifest.json").read_text(encoding="utf-8"))
    common_sha = kb_manifest["common_probe_order_sha256"]
    if manifest_path.exists() and not overwrite:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        required = [output_dir / "cpg_node_index.tsv", output_dir / "hyperedges.tsv", output_dir / "incidence.tsv"]
        if existing.get("common_probe_order_sha256") == common_sha and all(path.exists() for path in required):
            return {**existing, "skipped": True}
        raise WorkspaceError(f"Hypergraph is stale: {output_dir}. Re-run with --overwrite.")
    output_dir.mkdir(parents=True, exist_ok=True)
    nodes = pd.read_csv(kb_dir / "nodes_cpg.tsv", sep="\t", dtype=str, low_memory=False)
    nodes["cpg_id"] = nodes["cpg_id"].str.lower()
    nodes["node_index"] = pd.to_numeric(nodes["node_index"], errors="raise").astype(int)
    nodes = nodes.sort_values("node_index", kind="stable").reset_index(drop=True)
    cpg_to_idx = dict(zip(nodes["cpg_id"], nodes["node_index"]))
    cpg_gene = pd.read_csv(kb_dir / "edges_cpg_gene.tsv", sep="\t", dtype=str, low_memory=False)
    cpg_gene["cpg_id"] = cpg_gene["cpg_id"].str.lower()
    cpg_gene["ensembl_gene_id"] = cpg_gene["ensembl_gene_id"].map(_norm_ensg)
    cpg_gene = cpg_gene[cpg_gene["ensembl_gene_id"] != ""]
    gene_ad = pd.read_csv(kb_dir / "edges_gene_ad.tsv", sep="\t", dtype=str, low_memory=False)
    gene_attrs: dict[str, dict[str, Any]] = {}
    for gene, group in gene_ad.groupby("ensembl_gene_id"):
        ensg = _norm_ensg(gene)
        if ensg:
            support = pd.to_numeric(group.get("n_support_profiles", pd.Series([0])), errors="coerce").fillna(0)
            gene_attrs[ensg] = {
                "adsp_supported": True,
                "adsp_cross_analysis": bool(_bool_series(group["cross_analysis_support"]).any()),
                "adsp_cross_ancestry": bool(_bool_series(group["cross_ancestry_support"]).any()),
                "adsp_max_n_support_profiles": int(support.max()),
            }
    graph_cfg = workspace.get("hypergraph", {})
    scope = str(graph_cfg.get("pathway_scope", "leaf"))
    reactome_name = "edges_gene_pathway_leaf.tsv" if scope == "leaf" else "edges_gene_pathway_all_levels.tsv"
    reactome = pd.read_csv(kb_dir / reactome_name, sep="\t", dtype=str, low_memory=False)
    reactome["ensembl_id"] = reactome["ensembl_id"].map(_norm_ensg)
    incidence_rows: list[dict[str, Any]] = []
    hyperedge_rows: list[dict[str, Any]] = []
    gene_min = int(graph_cfg.get("gene_min_members", 2))
    gene_max = int(graph_cfg.get("gene_max_members", 200))
    pathway_min = int(graph_cfg.get("pathway_min_members", 3))
    pathway_max = int(graph_cfg.get("pathway_max_members", 200))
    relation_pairs = [("cis_eqtm", "gene_eqtm"), ("positional_annotation", "gene_positional")]
    for source_relation, relation in relation_pairs:
        selected = cpg_gene[cpg_gene["relation_type"] == source_relation]
        groups = {str(gene): set(group["cpg_id"]) for gene, group in selected.groupby("ensembl_gene_id")}
        _add_groups(groups, relation, cpg_to_idx, incidence_rows, hyperedge_rows, gene_min, gene_max, attributes=gene_attrs)
    for source_relation, relation in [("cis_eqtm", "pathway_eqtm"), ("positional_annotation", "pathway_positional")]:
        selected = cpg_gene[cpg_gene["relation_type"] == source_relation][["cpg_id", "ensembl_gene_id"]].drop_duplicates()
        merged = selected.merge(
            reactome[["ensembl_id", "reactome_pathway_id", "pathway_name"]].drop_duplicates(),
            left_on="ensembl_gene_id", right_on="ensembl_id", how="inner",
        )
        groups = {str(pid): set(group["cpg_id"]) for pid, group in merged.groupby("reactome_pathway_id")}
        names = merged.drop_duplicates("reactome_pathway_id").set_index("reactome_pathway_id")["pathway_name"].astype(str).to_dict()
        _add_groups(groups, relation, cpg_to_idx, incidence_rows, hyperedge_rows, pathway_min, pathway_max, names=names)
    hyperedges = pd.DataFrame(hyperedge_rows)
    incidence = pd.DataFrame(incidence_rows)
    if hyperedges.empty or incidence.empty:
        raise WorkspaceError("No hyperedges generated; check knowledge mappings and thresholds")
    _atomic_csv(nodes[["cpg_id", "node_index"]], output_dir / "cpg_node_index.tsv", sep="\t")
    _atomic_csv(hyperedges, output_dir / "hyperedges.tsv", sep="\t")
    _atomic_csv(incidence, output_dir / "incidence.tsv", sep="\t")
    rows = incidence["cpg_node_index"].to_numpy(dtype=np.int64)
    columns = incidence["hyperedge_index"].to_numpy(dtype=np.int64)
    matrix = sp.coo_matrix(
        (np.ones(len(incidence), dtype=np.float32), (rows, columns)),
        shape=(len(nodes), len(hyperedges)),
    ).tocsr()
    sp.save_npz(output_dir / "incidence_binary.npz", matrix)
    np.save(output_dir / "pyg_hyperedge_index.npy", np.vstack([rows, columns]))
    relations = sorted(hyperedges["relation_type"].unique())
    relation_map = {value: index for index, value in enumerate(relations)}
    np.save(output_dir / "hyperedge_relation_type.npy", hyperedges["relation_type"].map(relation_map).to_numpy(dtype=np.int64))
    write_json(output_dir / "relation_type_map.json", relation_map)

    feature_columns = json.loads((kb_dir / "prior_feature_columns.json").read_text(encoding="utf-8"))
    feature_manifest: dict[str, Any] = {}
    for key, name in [("global", "cpg_prior_features_global.tsv")] + [
        (f"outer_{cohort}", f"cpg_prior_features_outer_{cohort}.tsv") for cohort in workspace["cohorts"]
    ]:
        table = pd.read_csv(kb_dir / name, sep="\t", dtype={"cpg_id": str}, low_memory=False)
        table["cpg_id"] = table["cpg_id"].str.lower()
        aligned = nodes[["cpg_id"]].merge(table, on="cpg_id", how="left", validate="one_to_one")
        columns_present = [column for column in feature_columns if column in aligned.columns]
        values = aligned[columns_present].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
        filename = f"node_prior_features_{key}.npy"
        np.save(output_dir / filename, values)
        feature_manifest[key] = {"file": filename, "shape": list(values.shape), "feature_columns": columns_present}
    write_json(output_dir / "node_prior_feature_manifest.json", feature_manifest)
    qc = hyperedges.groupby("relation_type", as_index=False).agg(
        n_hyperedges=("hyperedge_index", "size"),
        median_members=("n_members", "median"),
        min_members=("n_members", "min"),
        max_members=("n_members", "max"),
    )
    coverage = incidence.groupby("relation_type")["cpg_node_index"].nunique().rename("n_cpg_covered").reset_index()
    qc = qc.merge(coverage, on="relation_type", how="left")
    qc["cpg_coverage_fraction"] = qc["n_cpg_covered"] / len(nodes)
    _atomic_csv(qc, output_dir / "hypergraph_qc.tsv", sep="\t")
    report = {
        "schema_version": "PriorHG-AD-Hypergraph-v1",
        "common_probe_order_sha256": common_sha,
        "n_nodes": len(nodes),
        "n_hyperedges": len(hyperedges),
        "n_memberships": len(incidence),
        "relation_types": relation_map,
        "pathway_scope": scope,
        "design_note": "MIAMI evidence remains fold-specific node features, never a global disease hyperedge.",
    }
    write_json(manifest_path, report)
    return report


def validate_workspace(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    workspace = cfg["workspace"]
    export_dir = resolve(root, workspace["export_dir"])
    kb_dir = resolve(root, workspace["knowledgebase_dir"])
    hg_dir = resolve(root, workspace["hypergraph_dir"])
    errors: list[str] = []
    warnings: list[str] = []
    probes = read_common_probes(export_dir / "common_probes.tsv")
    for cohort in workspace["cohorts"]:
        pheno_path = export_dir / cohort / "pheno.csv"
        beta_path = export_dir / cohort / "beta_common.npy"
        if not pheno_path.exists() or not beta_path.exists():
            errors.append(f"Missing exported cohort files: {cohort}")
            continue
        pheno = pd.read_csv(pheno_path)
        beta = np.load(beta_path, mmap_mode="r")
        if beta.shape != (len(pheno), len(probes)):
            errors.append(f"{cohort}: beta shape {beta.shape} != ({len(pheno)}, {len(probes)})")
        if pheno["matrix_index"].tolist() != list(range(len(pheno))):
            errors.append(f"{cohort}: matrix_index is not contiguous and ordered")
        if pheno["sample_id"].duplicated().any():
            errors.append(f"{cohort}: duplicate sample_id")
    nodes = pd.read_csv(hg_dir / "cpg_node_index.tsv", sep="\t", dtype=str)
    node_ids = nodes["cpg_id"].str.lower().tolist()
    if node_ids != probes:
        errors.append("Hypergraph CpG order differs from exported common probe order")
    node_index = pd.to_numeric(nodes["node_index"], errors="coerce")
    if node_index.tolist() != list(range(len(nodes))):
        errors.append("Hypergraph node_index is not contiguous")
    hyperedges = pd.read_csv(hg_dir / "hyperedges.tsv", sep="\t", dtype=str, low_memory=False)
    incidence = pd.read_csv(hg_dir / "incidence.tsv", sep="\t", dtype=str, low_memory=False)
    if incidence[["cpg_node_index", "hyperedge_index"]].duplicated().any():
        errors.append("Duplicate hypergraph incidence memberships")
    declared = pd.to_numeric(hyperedges["n_members"], errors="raise").to_numpy()
    observed = incidence.groupby(pd.to_numeric(incidence["hyperedge_index"], errors="raise")).size()
    if any(int(observed.get(index, 0)) != int(value) for index, value in enumerate(declared)):
        errors.append("Hyperedge membership counts do not match incidence table")
    expected_relations = set(cfg["data"]["relations"])
    actual_relations = set(hyperedges["relation_type"].astype(str))
    if expected_relations != actual_relations:
        errors.append(f"Relation mismatch: expected={sorted(expected_relations)}, actual={sorted(actual_relations)}")
    sparse = sp.load_npz(hg_dir / "incidence_binary.npz")
    if sparse.shape != (len(nodes), len(hyperedges)) or sparse.nnz != len(incidence):
        errors.append(f"Sparse incidence mismatch: shape={sparse.shape}, nnz={sparse.nnz}")
    for name in ["cpg_prior_features_global.tsv"] + [f"cpg_prior_features_outer_{cohort}.tsv" for cohort in workspace["cohorts"]]:
        table = pd.read_csv(kb_dir / name, sep="\t", usecols=["cpg_id"], dtype=str)
        if table["cpg_id"].str.lower().tolist() != probes:
            errors.append(f"Knowledge prior order mismatch: {name}")
    report = {
        "schema_version": "PriorHG-AD-workspace-validation-v1",
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "n_common_probes": len(probes),
        "n_hyperedges": len(hyperedges),
        "n_memberships": len(incidence),
        "cohorts": list(workspace["cohorts"]),
    }
    report_path = resolve(root, workspace.get("validation_report", "results/relational_multiscale_complete/workspace_validation.json"))
    write_json(report_path, report)
    if errors:
        raise WorkspaceError("Workspace validation failed: " + "; ".join(errors[:5]))
    return report
