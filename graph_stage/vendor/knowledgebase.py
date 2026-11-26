# -*- coding: utf-8 -*-
"""
08_build_prior_knowledgebase.py

统一五部分知识：
1) MIAMI-AD: CpG -> AD direct evidence
2) Illumina annotation: CpG -> Gene positional mapping + probe metadata
3) FHS whole-blood cis eQTM: CpG -> Gene functional mapping
4) ADSP: Gene/Locus -> AD evidence
5) Reactome: Gene -> Pathway

输出：
- nodes_cpg.tsv / nodes_gene.tsv / nodes_pathway.tsv / nodes_disease.tsv
- edges_cpg_ad_direct.tsv
- edges_cpg_gene.tsv
- edges_gene_ad.tsv
- edges_gene_pathway_leaf.tsv / edges_gene_pathway_all_levels.tsv
- cpg_prior_features_global.tsv
- cpg_prior_features_outer_ADNI.tsv
- cpg_prior_features_outer_GSE144858.tsv
- cpg_prior_features_outer_GSE153712.tsv
- gene_xref.tsv
- knowledgebase_qc.tsv
- knowledgebase_manifest.json

设计原则：
- 不把不同证据粗暴压成一个 prior scalar。
- MIAMI-AD direct evidence 按 phenotype/tissue 分 channel。
- 每个LOCO fold自动剔除来自 target cohort 的 MIAMI direct evidence。
- FHS eQTM 与 Illumina positional mapping 作为不同 relation 保存。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
import yaml


def norm_text(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if s.lower() in {"nan", "none", "na", "n/a", "nat"}:
        return ""
    return s


def norm_cpg(x) -> str:
    return re.sub(r"\s+", "", norm_text(x).lower())


def norm_gene(x) -> str:
    return norm_text(x).upper()


def norm_ensg(x) -> str:
    s = norm_text(x).upper()
    return s.split(".")[0] if s else ""


def resolve(project_root: Path, value: Optional[str]) -> Optional[Path]:
    if value is None or str(value).strip() == "":
        return None
    p = Path(value)
    if not p.is_absolute():
        p = project_root / p
    return p


def read_tsv(path: Path, required: Optional[List[str]] = None) -> pd.DataFrame:
    if path is None or not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    if required:
        miss = [c for c in required if c not in df.columns]
        if miss:
            raise ValueError(f"{path} missing columns: {miss}\nactual={list(df.columns)}")
    return df


def bool_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def safe_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def join_unique(s: Iterable) -> str:
    vals = sorted({norm_text(v) for v in s if norm_text(v)})
    return ";".join(vals)


def read_cpg_universe(path: Optional[Path], annotation: pd.DataFrame) -> List[str]:
    if path is not None and path.exists():
        x = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
        aliases = ["cpg_id", "cpg", "probe_id", "probe", "ilmnid", "Name"]
        hit = next((c for c in aliases if c in x.columns), x.columns[0])
        vals = [norm_cpg(v) for v in x[hit]]
        return sorted({v for v in vals if re.fullmatch(r"cg\d+", v)})
    if "in_common_set" in annotation.columns:
        mask = bool_series(annotation["in_common_set"])
        vals = annotation.loc[mask, "cpg_id"].map(norm_cpg)
        if len(vals) > 0:
            return sorted(set(vals))
    return sorted(set(annotation["cpg_id"].map(norm_cpg)))


def build_gene_xref(symbol_map: pd.DataFrame, fhs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if {"gene_symbol", "ensembl_gene_id"}.issubset(symbol_map.columns):
        for _, r in symbol_map.iterrows():
            sym, ens = norm_gene(r["gene_symbol"]), norm_ensg(r["ensembl_gene_id"])
            if sym and ens:
                rows.append((sym, ens, "org.Hs.eg.db"))
    if {"egene_gene_symbol", "egene_ensembl_base"}.issubset(fhs.columns):
        for _, r in fhs[["egene_gene_symbol", "egene_ensembl_base"]].drop_duplicates().iterrows():
            sym, ens = norm_gene(r["egene_gene_symbol"]), norm_ensg(r["egene_ensembl_base"])
            if sym and ens:
                rows.append((sym, ens, "FHS_eQTM"))
    x = pd.DataFrame(rows, columns=["gene_symbol", "ensembl_gene_id", "xref_source"])
    if x.empty:
        return pd.DataFrame(columns=[
            "gene_symbol", "ensembl_gene_id", "xref_sources",
            "n_ensembl_per_symbol", "symbol_to_ensembl_ambiguous"
        ])
    x = x.drop_duplicates()
    agg = x.groupby(["gene_symbol", "ensembl_gene_id"], as_index=False).agg(
        xref_sources=("xref_source", join_unique)
    )
    counts = agg.groupby("gene_symbol")["ensembl_gene_id"].nunique().rename("n_ensembl_per_symbol")
    agg = agg.merge(counts, on="gene_symbol", how="left")
    agg["symbol_to_ensembl_ambiguous"] = agg["n_ensembl_per_symbol"] > 1
    return agg


def build_cpg_gene_edges(universe: set, illumina_edges: pd.DataFrame, fhs: pd.DataFrame, xref: pd.DataFrame) -> pd.DataFrame:
    parts = []
    keep = [
        "cpg_id", "ensembl_gene_id", "gene_symbol", "relation_type",
        "relation_source", "mapping_confidence_class", "fhs_p_value",
        "r_squared", "fhs_estimate", "replication_assessed_top1000",
        "whi_nominal_replication_helper", "jhs_nominal_replication_helper",
        "replicated_any_nominal_helper", "replicated_both_nominal_helper",
    ]

    # FHS cis eQTM
    f = fhs.copy()
    f["cpg_id"] = f["cpg_id"].map(norm_cpg)
    f = f[f["cpg_id"].isin(universe)].copy()
    f["ensembl_gene_id"] = f["egene_ensembl_base"].map(norm_ensg)
    f["gene_symbol"] = f["egene_gene_symbol"].map(norm_gene)
    f["relation_type"] = "cis_eqtm"
    f["relation_source"] = "FHS_eQTM_2023"
    f["mapping_confidence_class"] = "functional_cis_eqtm"
    for c in keep:
        if c not in f.columns:
            f[c] = pd.NA
    parts.append(f[keep])

    # Illumina positional
    i = illumina_edges.copy()
    i["cpg_id"] = i["cpg_id"].map(norm_cpg)
    i["gene_symbol"] = i["gene_symbol"].map(norm_gene)
    i = i[i["cpg_id"].isin(universe)].copy()
    ix = xref[["gene_symbol", "ensembl_gene_id"]].drop_duplicates()
    i = i.merge(ix, on="gene_symbol", how="left")
    i["relation_type"] = "positional_annotation"
    i["relation_source"] = "Illumina_annotation_hg19"
    i["mapping_confidence_class"] = "positional_only"
    for c in keep:
        if c not in i.columns:
            i[c] = pd.NA
    parts.append(i[keep])

    out = pd.concat(parts, ignore_index=True)
    out["ensembl_gene_id"] = out["ensembl_gene_id"].map(norm_ensg)
    out = out[(out["cpg_id"] != "") & ((out["ensembl_gene_id"] != "") | (out["gene_symbol"] != ""))]
    out["edge_id"] = [
        f"CPGGENE::{rel}::{cpg}::{ens if ens else sym}"
        for rel, cpg, ens, sym in zip(out["relation_type"], out["cpg_id"], out["ensembl_gene_id"], out["gene_symbol"])
    ]
    cols = ["edge_id"] + [c for c in out.columns if c != "edge_id"]
    return out[cols].drop_duplicates().reset_index(drop=True)


def build_gene_ad_edges(adsp: pd.DataFrame, xref: pd.DataFrame):
    a = adsp.copy()
    a["gene_symbol"] = a["gene_symbol_standard"].map(norm_gene)
    ix = xref[["gene_symbol", "ensembl_gene_id", "symbol_to_ensembl_ambiguous"]].drop_duplicates()
    m = a.merge(ix, on="gene_symbol", how="left")
    mapped = m[m["ensembl_gene_id"].fillna("") != ""].copy()
    mapped["disease_id"] = "AD"
    mapped["relation_type"] = "gene_to_ad_adsp"
    mapped["source_database"] = "ADSP_GVC"
    mapped["edge_id"] = [f"GENEAD::{ens}::AD" for ens in mapped["ensembl_gene_id"]]
    keep = [
        "edge_id", "ensembl_gene_id", "gene_symbol", "disease_id", "relation_type", "source_database",
        "n_evidence_items", "n_support_profiles", "supports_SV", "supports_VS", "supports_NHW_EU",
        "supports_Others_multiancestry", "cross_analysis_support", "cross_ancestry_support",
        "symbol_to_ensembl_ambiguous", "source_item_ids", "source_item_labels"
    ]
    for c in keep:
        if c not in mapped.columns:
            mapped[c] = pd.NA
    mapped = mapped[keep].drop_duplicates().reset_index(drop=True)
    unmapped = m[m["ensembl_gene_id"].fillna("") == ""].copy()
    return mapped, unmapped


def build_direct_miami_edges(miami: pd.DataFrame, universe: set) -> pd.DataFrame:
    m = miami.copy()
    m["cpg_id"] = m["cpg_id"].map(norm_cpg)
    m = m[m["cpg_id"].isin(universe)].copy()
    m["disease_id"] = "AD"
    m["relation_type"] = "cpg_to_ad_direct_evidence"
    return m


def miami_channel(row) -> Optional[str]:
    tissue = norm_text(row.get("tissue_group", "")).lower()
    pheno = norm_text(row.get("phenotype_group", "")).lower()
    if tissue == "blood" and pheno == "clinical_diagnosis":
        return "blood_clinical"
    if tissue == "blood" and pheno == "ad_biomarker":
        return "blood_biomarker"
    if tissue == "brain" and pheno == "neuropathology":
        return "brain_neuropathology"
    return None


def aggregate_miami_features(miami: pd.DataFrame, universe: List[str], max_neglog10p: float, target: Optional[str] = None) -> pd.DataFrame:
    m = miami.copy()
    m["cpg_id"] = m["cpg_id"].map(norm_cpg)
    if target is not None:
        col = f"target_overlap_{target}_auto"
        if col in m.columns:
            m = m[~bool_series(m[col])].copy()
    m["channel"] = [miami_channel(r) for _, r in m.iterrows()]
    m = m[m["channel"].notna()].copy()
    m["p_value_num"] = safe_num(m["p_value"])
    m["neglog10p"] = -np.log10(m["p_value_num"].clip(lower=1e-300))
    m["neglog10p"] = m["neglog10p"].clip(upper=max_neglog10p)

    base = pd.DataFrame({"cpg_id": universe})
    for channel in ["blood_clinical", "blood_biomarker", "brain_neuropathology"]:
        z = m[m["channel"] == channel].copy()
        if z.empty:
            base[f"miami_{channel}_n_sources"] = 0
            base[f"miami_{channel}_max_neglog10p"] = 0.0
            base[f"miami_{channel}_mean_top3_neglog10p"] = 0.0
            base[f"miami_{channel}_min_p"] = np.nan
            continue
        zs = z.groupby(["cpg_id", "source_id"], as_index=False).agg(
            neglog10p=("neglog10p", "max"), p_value_num=("p_value_num", "min")
        )
        def top3mean(x):
            vals = sorted([v for v in x if pd.notna(v)], reverse=True)[:3]
            return float(np.mean(vals)) if vals else 0.0
        agg = zs.groupby("cpg_id", as_index=False).agg(**{
            f"miami_{channel}_n_sources": ("source_id", "nunique"),
            f"miami_{channel}_max_neglog10p": ("neglog10p", "max"),
            f"miami_{channel}_mean_top3_neglog10p": ("neglog10p", top3mean),
            f"miami_{channel}_min_p": ("p_value_num", "min"),
        })
        base = base.merge(agg, on="cpg_id", how="left")
        for c in [f"miami_{channel}_n_sources", f"miami_{channel}_max_neglog10p", f"miami_{channel}_mean_top3_neglog10p"]:
            base[c] = base[c].fillna(0)
    return base


def add_indirect_features(features: pd.DataFrame, cpg_gene: pd.DataFrame, gene_ad: pd.DataFrame, fhs: pd.DataFrame, anno: pd.DataFrame) -> pd.DataFrame:
    out = features.copy()
    ad = gene_ad.copy()
    ad["ensembl_gene_id"] = ad["ensembl_gene_id"].map(norm_ensg)
    ad_genes = set(ad["ensembl_gene_id"])
    cross_analysis = set(ad.loc[bool_series(ad["cross_analysis_support"]), "ensembl_gene_id"].map(norm_ensg)) if "cross_analysis_support" in ad.columns else set()
    cross_ancestry = set(ad.loc[bool_series(ad["cross_ancestry_support"]), "ensembl_gene_id"].map(norm_ensg)) if "cross_ancestry_support" in ad.columns else set()

    e = cpg_gene.copy(); e["ensembl_gene_id"] = e["ensembl_gene_id"].map(norm_ensg)
    rows = []
    for cpg, g in e.groupby("cpg_id"):
        eqtm = set(g.loc[g["relation_type"] == "cis_eqtm", "ensembl_gene_id"]) - {""}
        pos = set(g.loc[g["relation_type"] == "positional_annotation", "ensembl_gene_id"]) - {""}
        rows.append({
            "cpg_id": cpg,
            "n_eqtm_genes": len(eqtm), "n_positional_genes": len(pos),
            "adsp_eqtm_n_genes": len(eqtm & ad_genes), "adsp_positional_n_genes": len(pos & ad_genes),
            "adsp_eqtm_cross_analysis_n_genes": len(eqtm & cross_analysis),
            "adsp_eqtm_cross_ancestry_n_genes": len(eqtm & cross_ancestry),
            "adsp_positional_cross_analysis_n_genes": len(pos & cross_analysis),
            "adsp_positional_cross_ancestry_n_genes": len(pos & cross_ancestry),
        })
    if rows:
        out = out.merge(pd.DataFrame(rows), on="cpg_id", how="left")
    int_cols = [
        "n_eqtm_genes", "n_positional_genes", "adsp_eqtm_n_genes", "adsp_positional_n_genes",
        "adsp_eqtm_cross_analysis_n_genes", "adsp_eqtm_cross_ancestry_n_genes",
        "adsp_positional_cross_analysis_n_genes", "adsp_positional_cross_ancestry_n_genes"
    ]
    for c in int_cols:
        if c not in out.columns:
            out[c] = 0
        out[c] = out[c].fillna(0).astype(int)

    f = fhs.copy(); f["cpg_id"] = f["cpg_id"].map(norm_cpg)
    f["fhs_p_value_num"] = safe_num(f["fhs_p_value"]) if "fhs_p_value" in f.columns else np.nan
    f["r_squared_num"] = safe_num(f["r_squared"]) if "r_squared" in f.columns else np.nan
    fagg = f.groupby("cpg_id", as_index=False).agg(
        fhs_cis_n_edges=("egene_ensembl_base", "nunique"),
        fhs_cis_min_p=("fhs_p_value_num", "min"),
        fhs_cis_max_r2=("r_squared_num", "max"),
    )
    out = out.merge(fagg, on="cpg_id", how="left")
    out["fhs_cis_n_edges"] = out["fhs_cis_n_edges"].fillna(0).astype(int)

    a = anno.copy(); a["cpg_id"] = a["cpg_id"].map(norm_cpg)
    keep = [c for c in ["cpg_id", "chr", "pos_hg19", "island_relation", "in_450k", "in_epic", "annotation_chr_conflict", "annotation_pos_conflict"] if c in a.columns]
    out = out.merge(a[keep].drop_duplicates("cpg_id"), on="cpg_id", how="left")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(cfg["project_root"])
    I, O = cfg["inputs"], cfg["outputs"]
    folds = cfg.get("folds", ["ADNI", "GSE144858", "GSE153712"])
    max_logp = float(cfg.get("prior", {}).get("max_neglog10p", 50.0))
    p = {k: resolve(root, v) for k, v in I.items()}
    out_dir = resolve(root, O["knowledgebase_dir"]); out_dir.mkdir(parents=True, exist_ok=True)

    miami = read_tsv(p["miami_evidence"], ["cpg_id", "source_id", "p_value", "tissue_group", "phenotype_group"])
    anno = read_tsv(p["illumina_annotation"], ["cpg_id"])
    illumina_edges = read_tsv(p["illumina_cpg_gene_edges"], ["cpg_id", "gene_symbol"])
    symbol_map = read_tsv(p["gene_symbol_ensembl"], ["gene_symbol", "ensembl_gene_id"])
    fhs = read_tsv(p["fhs_cis_eqtm"], ["cpg_id", "egene_ensembl_base", "egene_gene_symbol"])
    adsp = read_tsv(p["adsp_gene_support"], ["gene_symbol_standard"])
    react_leaf = read_tsv(p["reactome_leaf"], ["ensembl_id", "reactome_pathway_id", "pathway_name"])
    react_all = read_tsv(p["reactome_all_levels"], ["ensembl_id", "reactome_pathway_id", "pathway_name"])
    pathways = read_tsv(p["reactome_pathways"], ["reactome_pathway_id", "pathway_name"])

    universe_list = read_cpg_universe(p.get("cpg_universe"), anno); universe = set(universe_list)
    anno["cpg_id"] = anno["cpg_id"].map(norm_cpg); anno = anno[anno["cpg_id"].isin(universe)].copy()

    xref = build_gene_xref(symbol_map, fhs)
    cpg_gene = build_cpg_gene_edges(universe, illumina_edges, fhs, xref)
    gene_ad, adsp_unmapped = build_gene_ad_edges(adsp, xref)
    react_leaf["ensembl_id"] = react_leaf["ensembl_id"].map(norm_ensg)
    react_all["ensembl_id"] = react_all["ensembl_id"].map(norm_ensg)
    cpg_ad = build_direct_miami_edges(miami, universe)

    # CpG nodes: guarantee every universe CpG exists even if annotation missing.
    node_base = pd.DataFrame({"cpg_id": universe_list, "node_index": np.arange(len(universe_list))})
    nodes_cpg = node_base.merge(anno.drop_duplicates("cpg_id"), on="cpg_id", how="left")

    ens = set(cpg_gene["ensembl_gene_id"].map(norm_ensg)) | set(gene_ad["ensembl_gene_id"].map(norm_ensg)) | set(react_leaf["ensembl_id"].map(norm_ensg)) | set(react_all["ensembl_id"].map(norm_ensg))
    ens.discard("")
    nodes_gene = pd.DataFrame({"ensembl_gene_id": sorted(ens)})
    gene_symbols = xref.groupby("ensembl_gene_id")["gene_symbol"].agg(join_unique).rename("gene_symbols").reset_index()
    nodes_gene = nodes_gene.merge(gene_symbols, on="ensembl_gene_id", how="left")
    nodes_gene["gene_index"] = np.arange(len(nodes_gene))
    nodes_pathway = pathways.copy(); nodes_pathway["pathway_index"] = np.arange(len(nodes_pathway))
    nodes_disease = pd.DataFrame([{"disease_id": "AD", "disease_name": "Alzheimer's disease", "disease_index": 0}])

    feature_tables = {}
    g = aggregate_miami_features(cpg_ad, universe_list, max_logp, None)
    feature_tables["global"] = add_indirect_features(g, cpg_gene, gene_ad, fhs, anno)
    for target in folds:
        x = aggregate_miami_features(cpg_ad, universe_list, max_logp, target)
        feature_tables[target] = add_indirect_features(x, cpg_gene, gene_ad, fhs, anno)

    tables = {
        "nodes_cpg.tsv": nodes_cpg,
        "nodes_gene.tsv": nodes_gene,
        "nodes_pathway.tsv": nodes_pathway,
        "nodes_disease.tsv": nodes_disease,
        "gene_xref.tsv": xref,
        "edges_cpg_ad_direct.tsv": cpg_ad,
        "edges_cpg_gene.tsv": cpg_gene,
        "edges_gene_ad.tsv": gene_ad,
        "edges_gene_pathway_leaf.tsv": react_leaf,
        "edges_gene_pathway_all_levels.tsv": react_all,
        "adsp_unmapped_genes.tsv": adsp_unmapped,
    }
    for name, df in tables.items():
        df.to_csv(out_dir / name, sep="\t", index=False, encoding="utf-8-sig")
        print(f"[WRITE] {name:<42} rows={len(df):,}")

    for key, df in feature_tables.items():
        name = "cpg_prior_features_global.tsv" if key == "global" else f"cpg_prior_features_outer_{key}.tsv"
        df.to_csv(out_dir / name, sep="\t", index=False, encoding="utf-8-sig")
        print(f"[WRITE] {name:<42} rows={len(df):,}")

    global_prior = feature_tables["global"]
    metadata_cols = {
        "cpg_id", "chr", "pos_hg19", "island_relation", "in_450k", "in_epic",
        "annotation_chr_conflict", "annotation_pos_conflict",
        "miami_blood_clinical_min_p", "miami_blood_biomarker_min_p",
        "miami_brain_neuropathology_min_p", "fhs_cis_min_p"
    }
    model_feature_cols = [c for c in global_prior.columns if c not in metadata_cols]
    (out_dir / "prior_feature_columns.json").write_text(json.dumps(model_feature_cols, indent=2, ensure_ascii=False), encoding="utf-8")

    qc = pd.DataFrame([
        ["n_cpg_universe", len(universe)], ["n_cpg_nodes", len(nodes_cpg)], ["n_gene_nodes", len(nodes_gene)],
        ["n_pathway_nodes", len(nodes_pathway)], ["n_miami_direct_rows_in_universe", len(cpg_ad)],
        ["n_cpg_gene_edges", len(cpg_gene)], ["n_cpg_gene_eqtm_edges", int((cpg_gene["relation_type"] == "cis_eqtm").sum())],
        ["n_cpg_gene_positional_edges", int((cpg_gene["relation_type"] == "positional_annotation").sum())],
        ["n_gene_ad_edges", len(gene_ad)], ["n_adsp_unmapped_rows", len(adsp_unmapped)],
        ["n_reactome_leaf_gene_pathway_edges", len(react_leaf)], ["n_reactome_all_gene_pathway_edges", len(react_all)],
    ], columns=["metric", "value"])
    qc.to_csv(out_dir / "knowledgebase_qc.tsv", sep="\t", index=False, encoding="utf-8-sig")

    manifest = {
        "schema_version": "PriorHG-AD-KB-v1", "cpg_universe_size": len(universe), "folds": folds,
        "no_single_prior_scalar": True,
        "design": {
            "MIAMI_AD": "CpG->AD direct evidence; target-overlap removed per LOCO prior table",
            "Illumina": "CpG->Gene positional annotation + CpG metadata",
            "FHS_eQTM": "whole-blood cis CpG->eGene functional mapping",
            "ADSP": "Gene/Locus->AD evidence",
            "Reactome": "Gene->Pathway knowledge"
        }
    }
    (out_dir / "knowledgebase_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[DONE] integrated knowledgebase:", out_dir)


if __name__ == "__main__":
    main()
