from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .trainer import compute_embeddings, load_trained_model
from .utils import read_json


def export_hyperedge_embeddings(
    bundle: dict[str, Any], cfg: dict[str, Any], allow_unverified: bool = False
) -> tuple[Path, Path]:
    gate_path = Path(cfg["paths"]["gate_report"])
    if not allow_unverified:
        if not gate_path.exists() or not read_json(gate_path).get(
            "ready_for_patient_stage", False
        ):
            raise RuntimeError(
                "The graph encoder has not passed the acceptance gate. Review gate_report.json or "
                "use --allow-unverified only for debugging."
            )
    model, data, _, checkpoint = load_trained_model(bundle, cfg)
    embeddings = compute_embeddings(model, data)["hyperedge"]
    embedding_path = Path(cfg["paths"]["embeddings"])
    embedding_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        embedding_path,
        hyperedge_ids=np.asarray(bundle["hyperedge_ids"]).astype(str),
        embeddings=embeddings.astype(np.float32),
        # Force a fixed-width Unicode array; a pandas object array would require
        # pickle and cannot be reopened by the security-conscious readers.
        relations=bundle["hyperedges"]["relation"].astype(str).to_numpy(dtype=str),
        best_epoch=np.asarray([checkpoint["best_epoch"]], dtype=np.int64),
        best_val_auprc=np.asarray([checkpoint["best_val_auprc"]], dtype=np.float32),
    )
    mapping_path = Path(cfg["paths"]["embedding_mapping"])
    mapping = bundle["hyperedges"].copy()
    mapping.insert(0, "embedding_row", np.arange(len(mapping)))
    mapping.to_csv(mapping_path, sep="\t", index=False)
    return embedding_path, mapping_path
