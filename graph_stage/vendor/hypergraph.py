# -*- coding: utf-8 -*-
"""
09_build_multirel_hypergraph.py

从 integrated KB 构建以 CpG 为节点的多关系超图。

V1 relation types:
1) gene_eqtm
2) gene_positional
3) pathway_eqtm
4) pathway_positional
可选5) cometh

MIAMI-AD direct evidence不构造成一个巨大AD hyperedge，而作为fold-specific
CpG node prior features使用。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml


def norm_text(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def norm_ensg(x) -> str:
    s = norm_text(x).upper()
    return s.split(".")[0] if s else ""


def bool_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def resolve(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else root / p


def read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep="\t", dtype=str, low_memory=False)


def summarize_adsp_gene_attrs(gene_ad: pd.DataFrame) -> dict:
    attrs = {}
    if gene_ad.empty:
        return attrs
    for gene, g in gene_ad.groupby("ensembl_gene_id"):
        ens = norm_ensg(gene)
        if not ens:
            continue
        attrs[ens] = {
            "adsp_supported": True,
            "adsp_cross_analysis": bool_series(g["cross_analysis_support"]).any() if "cross_analysis_support" in g.columns else False,
            "adsp_cross_ancestry": bool_series(g["cross_ancestry_support"]).any() if "cross_ancestry_support" in g.columns else False,
            "adsp_max_n_support_profiles": int(pd.to_numeric(g.get("n_support_profiles", pd.Series([0])), errors="coerce").fillna(0).max()),
        }
    return attrs


def build_groups_from_cpg_gene(edges: pd.DataFrame, relation: str) -> dict:
    z = edges[edges["relation_type"] == relation].copy()
    z["ensembl_gene_id"] = z["ensembl_gene_id"].map(norm_ensg)
    z = z[z["ensembl_gene_id"] != ""]
    return {gene: set(g["cpg_id"]) for gene, g in z.groupby("ensembl_gene_id")}


def build_pathway_groups(cpg_gene_edges: pd.DataFrame, reactome: pd.DataFrame, cpg_relation: str):
    c = cpg_gene_edges[cpg_gene_edges["relation_type"] == cpg_relation].copy()
    c["ensembl_gene_id"] = c["ensembl_gene_id"].map(norm_ensg)
    c = c[c["ensembl_gene_id"] != ""]
    r = reactome.copy(); r["ensembl_id"] = r["ensembl_id"].map(norm_ensg)
    m = c[["cpg_id", "ensembl_gene_id"]].drop_duplicates().merge(
        r[["ensembl_id", "reactome_pathway_id", "pathway_name"]].drop_duplicates(),
        left_on="ensembl_gene_id", right_on="ensembl_id", how="inner"
    )
    groups = {pid: set(g["cpg_id"]) for pid, g in m.groupby("reactome_pathway_id")}
    names = m[["reactome_pathway_id", "pathway_name"]].drop_duplicates("reactome_pathway_id").set_index("reactome_pathway_id")["pathway_name"].to_dict()
    return groups, names


def load_cometh(path: Path):
    x = read_tsv(path)
    id_col = next((c for c in ["module_id", "hyperedge_id", "edge_id"] if c in x.columns), None)
    if id_col is None or "cpg_id" not in x.columns:
        raise ValueError("cometh membership needs module_id/hyperedge_id/edge_id + cpg_id")
    groups = {str(mid): set(g["cpg_id"].astype(str).str.lower()) for mid, g in x.groupby(id_col)}
    names = x[[id_col, "module_name"]].drop_duplicates(id_col).set_index(id_col)["module_name"].to_dict() if "module_name" in x.columns else {k: k for k in groups}
    return groups, names


def add_group_hyperedges(incidence_rows, hyperedge_rows, relation_type, groups, cpg_to_idx, min_members, max_members, gene_attrs=None, name_map=None):
    for external_id in sorted(groups):
        members = sorted({str(c).lower() for c in groups[external_id] if str(c).lower() in cpg_to_idx})
        n = len(members)
        if n < min_members or n > max_members:
            continue
        he_idx = len(hyperedge_rows)
        attr = (gene_attrs or {}).get(external_id, {})
        name = (name_map or {}).get(external_id, external_id)
        hyperedge_rows.append({
            "hyperedge_index": he_idx,
            "hyperedge_id": f"{relation_type}::{external_id}",
            "relation_type": relation_type,
            "external_id": external_id,
            "hyperedge_name": name,
            "n_members": n,
            "adsp_supported": attr.get("adsp_supported", False),
            "adsp_cross_analysis": attr.get("adsp_cross_analysis", False),
            "adsp_cross_ancestry": attr.get("adsp_cross_ancestry", False),
            "adsp_max_n_support_profiles": attr.get("adsp_max_n_support_profiles", 0),
        })
        for cpg in members:
            incidence_rows.append({
                "cpg_id": cpg,
                "cpg_node_index": cpg_to_idx[cpg],
                "hyperedge_index": he_idx,
                "hyperedge_id": f"{relation_type}::{external_id}",
                "relation_type": relation_type,
                "membership_weight": 1.0,
            })


def export_prior_feature_arrays(kb_dir: Path, hg_dir: Path, nodes: pd.DataFrame, folds):
    feature_cols = json.loads((kb_dir / "prior_feature_columns.json").read_text(encoding="utf-8"))
    node_order = nodes[["cpg_id", "node_index"]].sort_values("node_index")
    files = {"global": kb_dir / "cpg_prior_features_global.tsv"}
    for f in folds:
        files[f"outer_{f}"] = kb_dir / f"cpg_prior_features_outer_{f}.tsv"
    meta = {}
    for key, path in files.items():
        if not path.exists():
            continue
        p = read_tsv(path); p["cpg_id"] = p["cpg_id"].astype(str).str.lower()
        m = node_order.merge(p, on="cpg_id", how="left", validate="one_to_one")
        cols = [c for c in feature_cols if c in m.columns]
        arr = m[cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
        np.save(hg_dir / f"node_prior_features_{key}.npy", arr)
        meta[key] = {"file": f"node_prior_features_{key}.npy", "shape": list(arr.shape), "feature_columns": cols}
    (hg_dir / "node_prior_feature_manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cometh-membership", default="", help="可选：source-only consensus co-methylation membership TSV")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(cfg["project_root"])
    kb_dir = resolve(root, cfg["outputs"]["knowledgebase_dir"])
    hg_dir = resolve(root, cfg["outputs"]["hypergraph_dir"]); hg_dir.mkdir(parents=True, exist_ok=True)
    H = cfg["hypergraph"]
    gene_min, gene_max = int(H.get("gene_min_members", 2)), int(H.get("gene_max_members", 200))
    pathway_min, pathway_max = int(H.get("pathway_min_members", 3)), int(H.get("pathway_max_members", 200))
    scope = H.get("pathway_scope", "leaf")
    folds = cfg.get("folds", ["ADNI", "GSE144858", "GSE153712"])

    nodes = read_tsv(kb_dir / "nodes_cpg.tsv")
    nodes["cpg_id"] = nodes["cpg_id"].astype(str).str.lower()
    nodes["node_index"] = pd.to_numeric(nodes["node_index"], errors="raise").astype(int)
    nodes = nodes.sort_values("node_index").reset_index(drop=True)
    cpg_to_idx = dict(zip(nodes["cpg_id"], nodes["node_index"]))

    cpg_gene = read_tsv(kb_dir / "edges_cpg_gene.tsv"); cpg_gene["cpg_id"] = cpg_gene["cpg_id"].astype(str).str.lower()
    gene_ad = read_tsv(kb_dir / "edges_gene_ad.tsv")
    gene_attrs = summarize_adsp_gene_attrs(gene_ad)
    reactome_file = kb_dir / ("edges_gene_pathway_leaf.tsv" if scope == "leaf" else "edges_gene_pathway_all_levels.tsv")
    reactome = read_tsv(reactome_file)

    incidence_rows, hyperedge_rows = [], []

    groups = build_groups_from_cpg_gene(cpg_gene, "cis_eqtm")
    add_group_hyperedges(incidence_rows, hyperedge_rows, "gene_eqtm", groups, cpg_to_idx, gene_min, gene_max, gene_attrs=gene_attrs)

    groups = build_groups_from_cpg_gene(cpg_gene, "positional_annotation")
    add_group_hyperedges(incidence_rows, hyperedge_rows, "gene_positional", groups, cpg_to_idx, gene_min, gene_max, gene_attrs=gene_attrs)

    groups, names = build_pathway_groups(cpg_gene, reactome, "cis_eqtm")
    add_group_hyperedges(incidence_rows, hyperedge_rows, "pathway_eqtm", groups, cpg_to_idx, pathway_min, pathway_max, name_map=names)

    groups, names = build_pathway_groups(cpg_gene, reactome, "positional_annotation")
    add_group_hyperedges(incidence_rows, hyperedge_rows, "pathway_positional", groups, cpg_to_idx, pathway_min, pathway_max, name_map=names)

    if args.cometh_membership.strip():
        groups, names = load_cometh(Path(args.cometh_membership))
        add_group_hyperedges(incidence_rows, hyperedge_rows, "cometh", groups, cpg_to_idx, 3, 500, name_map=names)

    hyperedges = pd.DataFrame(hyperedge_rows); incidence = pd.DataFrame(incidence_rows)
    if hyperedges.empty or incidence.empty:
        raise RuntimeError("No hyperedges generated. Check KB mappings and thresholds.")

    hyperedges.to_csv(hg_dir / "hyperedges.tsv", sep="\t", index=False, encoding="utf-8-sig")
    incidence.to_csv(hg_dir / "incidence.tsv", sep="\t", index=False, encoding="utf-8-sig")
    nodes[["cpg_id", "node_index"]].to_csv(hg_dir / "cpg_node_index.tsv", sep="\t", index=False, encoding="utf-8-sig")

    row = incidence["cpg_node_index"].astype(int).to_numpy()
    col = incidence["hyperedge_index"].astype(int).to_numpy()
    mat = sp.coo_matrix((np.ones(len(incidence), dtype=np.float32), (row, col)), shape=(len(nodes), len(hyperedges))).tocsr()
    sp.save_npz(hg_dir / "incidence_binary.npz", mat)
    np.save(hg_dir / "pyg_hyperedge_index.npy", np.vstack([row, col]).astype(np.int64))

    rel_types = sorted(hyperedges["relation_type"].unique())
    rel_to_id = {r: i for i, r in enumerate(rel_types)}
    np.save(hg_dir / "hyperedge_relation_type.npy", hyperedges["relation_type"].map(rel_to_id).to_numpy(dtype=np.int64))
    (hg_dir / "relation_type_map.json").write_text(json.dumps(rel_to_id, indent=2, ensure_ascii=False), encoding="utf-8")

    export_prior_feature_arrays(kb_dir, hg_dir, nodes, folds)

    rel_qc = hyperedges.groupby("relation_type", as_index=False).agg(
        n_hyperedges=("hyperedge_index", "size"),
        median_members=("n_members", lambda x: float(pd.to_numeric(x).median())),
        min_members=("n_members", lambda x: int(pd.to_numeric(x).min())),
        max_members=("n_members", lambda x: int(pd.to_numeric(x).max())),
        n_adsp_supported=("adsp_supported", lambda x: int(bool_series(x).sum())),
    )
    coverage = incidence.groupby("relation_type")["cpg_node_index"].nunique().rename("n_cpg_covered").reset_index()
    rel_qc = rel_qc.merge(coverage, on="relation_type", how="left")
    rel_qc["cpg_coverage_fraction"] = rel_qc["n_cpg_covered"] / len(nodes)
    rel_qc.to_csv(hg_dir / "hypergraph_qc.tsv", sep="\t", index=False, encoding="utf-8-sig")

    manifest = {
        "schema_version": "PriorHG-AD-Hypergraph-v1", "node_type": "CpG", "n_nodes": len(nodes),
        "n_hyperedges": len(hyperedges), "n_memberships": len(incidence), "relation_types": rel_to_id,
        "pathway_scope": scope,
        "design_note": "MIAMI-AD direct evidence is represented as fold-specific node prior features, not a global AD hyperedge.",
        "optional_cometh_added": bool(args.cometh_membership.strip()),
    }
    (hg_dir / "hypergraph_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 78)
    print("Multi-relational CpG hypergraph built")
    print(f"nodes       : {len(nodes):,}")
    print(f"hyperedges  : {len(hyperedges):,}")
    print(f"memberships : {len(incidence):,}")
    print(f"relations   : {', '.join(rel_types)}")
    print(f"output      : {hg_dir}")
    print("=" * 78)


if __name__ == "__main__":
    main()
