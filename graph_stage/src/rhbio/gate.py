from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .utils import read_json, write_json


def build_gate_report(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = cfg["paths"]
    missing = [
        key
        for key in ("structure_metrics", "diagnostics", "biology_validation")
        if not Path(paths[key]).exists()
    ]
    if missing:
        report = {
            "ready_for_patient_stage": False,
            "missing_outputs": missing,
            "checks": [],
        }
        write_json(paths["gate_report"], report)
        return report
    metrics = pd.read_csv(paths["structure_metrics"])
    diagnostics = read_json(paths["diagnostics"])
    biology = read_json(paths["biology_validation"])
    gates = cfg["gates"]
    macro = metrics.loc[metrics["relation"] == "MACRO"].set_index("method")
    gnn_auprc = float(macro.loc["gnn", "auprc"])
    svd_auprc = float(macro.loc["svd", "auprc"])
    relation_rows = metrics.loc[metrics["relation"] != "MACRO"]
    pivot = relation_rows.pivot(index="relation", columns="method", values="auprc")
    relations_beating_svd = int((pivot["gnn"] > pivot["svd"]).sum())
    checks = [
        _check(
            "macro_auprc_gain_over_svd",
            gnn_auprc - svd_auprc,
            ">=",
            float(gates["min_test_auprc_gain_over_svd"]),
        ),
        _check(
            "relations_beating_svd",
            relations_beating_svd,
            ">=",
            int(gates["min_relations_beating_svd"]),
        ),
        _check(
            "mean_pairwise_cosine",
            diagnostics["mean_pairwise_cosine"],
            "<=",
            float(gates["max_mean_pairwise_cosine"]),
        ),
        _check(
            "effective_rank_fraction",
            diagnostics["effective_rank_fraction"],
            ">=",
            float(gates["min_effective_rank_fraction"]),
        ),
        _check(
            "degree_regression_r2",
            diagnostics["degree_regression_r2"],
            "<=",
            float(gates["max_degree_r2"]),
        ),
    ]
    biology_required = bool(gates.get("require_biology_validation", True))
    if biology.get("available", False):
        checks.append(
            _check(
                "biology_pair_auc",
                biology["pair_roc_auc"],
                ">=",
                float(gates["min_biology_pair_auc"]),
            )
        )
    elif biology_required:
        checks.append(
            {
                "name": "biology_pair_auc",
                "value": None,
                "operator": ">=",
                "threshold": float(gates["min_biology_pair_auc"]),
                "passed": False,
                "reason": "Biological validation is required but unavailable",
            }
        )
    report = {
        "ready_for_patient_stage": bool(all(item["passed"] for item in checks)),
        "gnn_macro_auprc": gnn_auprc,
        "svd_macro_auprc": svd_auprc,
        "relations_beating_svd": relations_beating_svd,
        "checks": checks,
    }
    write_json(paths["gate_report"], report)
    return report


def _check(name: str, value: float, operator: str, threshold: float) -> dict[str, Any]:
    passed = value >= threshold if operator == ">=" else value <= threshold
    return {
        "name": name,
        "value": float(value),
        "operator": operator,
        "threshold": float(threshold),
        "passed": bool(passed),
    }
