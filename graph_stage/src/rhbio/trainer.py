from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn import functional as F

from .model import RelationalHypergraphEncoder
from .objectives import (
    contrastive_loss,
    embedding_decorrelation_loss,
    hierarchy_margin_loss,
    mask_feature_rows,
)
from .utils import choose_device, seed_everything


def create_model(
    bundle: dict[str, Any], cfg: dict[str, Any]
) -> RelationalHypergraphEncoder:
    data = bundle["data"]
    return RelationalHypergraphEncoder(
        int(data["cpg"].x.shape[1]),
        int(data["hyperedge"].x.shape[1]),
        list(bundle["relations"]),
        cfg["model"],
    )


def train_model(bundle: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    seed_everything(int(cfg["seed"]))
    device = choose_device(str(cfg["training"].get("device", "auto")))
    data = bundle["data"].to(device)
    model = create_model(bundle, cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    amp_enabled = bool(
        cfg["training"].get("mixed_precision", True)
    ) and device.startswith("cuda")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    checkpoint_path = Path(cfg["paths"]["checkpoint"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = checkpoint_path.parent / "training_history.csv"
    best_auprc = -np.inf
    best_epoch = -1
    stale = 0
    history: list[dict[str, float]] = []
    for epoch in range(1, int(cfg["training"]["epochs"]) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        original_cpg = data["cpg"].x
        masked_cpg, feature_mask = mask_feature_rows(
            original_cpg, float(cfg["model"]["feature_mask_rate"])
        )
        x_view = {"cpg": masked_cpg, "hyperedge": data["hyperedge"].x}
        with torch.autocast(device_type="cuda", enabled=amp_enabled):
            embeddings = model(x_view, data.edge_index_dict)
            link_loss = _all_relation_incidence_loss(
                model,
                embeddings,
                bundle,
                "train",
                device,
                int(cfg["training"].get("pair_chunk_size", 200000)),
            )
            reconstruction = model.decode_attributes(embeddings["cpg"][feature_mask])
            attribute_loss = F.mse_loss(reconstruction, original_cpg[feature_mask])
            hierarchy_loss = hierarchy_margin_loss(
                embeddings["hyperedge"],
                bundle["hierarchy_pairs"].to(device),
                float(cfg["loss"].get("hierarchy_margin", 0.2)),
            )
            diversity_max_edges = min(
                int(cfg["training"].get("diversity_max_edges", 4096)),
                embeddings["hyperedge"].shape[0],
            )
            diversity_selection = torch.randperm(
                embeddings["hyperedge"].shape[0], device=device
            )[:diversity_max_edges]
            variance_loss, covariance_loss = embedding_decorrelation_loss(
                embeddings["hyperedge"][diversity_selection]
            )
        contrast_weight = float(cfg["loss"].get("contrastive", 0.0))
        if contrast_weight > 0:
            with torch.no_grad():
                second_cpg, _ = mask_feature_rows(
                    original_cpg, float(cfg["model"]["feature_mask_rate"])
                )
                second = model(
                    {"cpg": second_cpg, "hyperedge": data["hyperedge"].x},
                    data.edge_index_dict,
                )["hyperedge"]
            max_edges = min(
                int(cfg["training"].get("contrastive_max_edges", 2048)),
                embeddings["hyperedge"].shape[0],
            )
            selection = torch.randperm(embeddings["hyperedge"].shape[0], device=device)[
                :max_edges
            ]
            contrast = contrastive_loss(
                model.project_contrastive(embeddings["hyperedge"][selection]),
                model.project_contrastive(second[selection]).detach(),
                float(cfg["model"]["contrastive_temperature"]),
            )
        else:
            contrast = link_loss.new_zeros(())
        total = (
            float(cfg["loss"]["incidence"]) * link_loss
            + float(cfg["loss"]["attribute"]) * attribute_loss
            + contrast_weight * contrast
            + float(cfg["loss"].get("hierarchy", 0.0)) * hierarchy_loss
            + float(cfg["loss"].get("embedding_variance", 0.0)) * variance_loss
            + float(cfg["loss"].get("embedding_covariance", 0.0)) * covariance_loss
        )
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(
            model.parameters(), float(cfg["training"]["gradient_clip"])
        )
        scaler.step(optimizer)
        scaler.update()
        val = evaluate_model(model, data, bundle, "val", device, cfg)
        row = {
            "epoch": epoch,
            "loss": float(total.detach().cpu()),
            "incidence_loss": float(link_loss.detach().cpu()),
            "attribute_loss": float(attribute_loss.detach().cpu()),
            "contrastive_loss": float(contrast.detach().cpu()),
            "hierarchy_loss": float(hierarchy_loss.detach().cpu()),
            "embedding_variance_loss": float(variance_loss.detach().cpu()),
            "embedding_covariance_loss": float(covariance_loss.detach().cpu()),
            "val_macro_auprc": float(val["macro_auprc"]),
            "val_macro_roc_auc": float(val["macro_roc_auc"]),
        }
        history.append(row)
        print(
            f"epoch={epoch:03d} loss={row['loss']:.5f} "
            f"val_auprc={row['val_macro_auprc']:.5f} val_auc={row['val_macro_roc_auc']:.5f}"
        )
        if row["val_macro_auprc"] > best_auprc + 1e-6:
            best_auprc = row["val_macro_auprc"]
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": cfg["model"],
                    "relations": bundle["relations"],
                    "cpg_input_dim": int(data["cpg"].x.shape[1]),
                    "hyperedge_input_dim": int(data["hyperedge"].x.shape[1]),
                    "best_epoch": best_epoch,
                    "best_val_auprc": best_auprc,
                    "seed": int(cfg["seed"]),
                },
                checkpoint_path,
            )
        else:
            stale += 1
        _write_history(history_path, history)
        if stale >= int(cfg["training"]["patience"]):
            print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
            break
    return {
        "best_epoch": best_epoch,
        "best_val_auprc": float(best_auprc),
        "device": device,
    }


@torch.no_grad()
def evaluate_model(
    model: RelationalHypergraphEncoder,
    data: Any,
    bundle: dict[str, Any],
    split_name: str,
    device: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    model.eval()
    embeddings = model(data.x_dict, data.edge_index_dict)
    per_relation: dict[str, dict[str, float]] = {}
    for relation in bundle["relations"]:
        pair_set = bundle["pair_sets"][relation][split_name]
        scores = score_pair_set(
            model,
            embeddings,
            relation,
            pair_set,
            device,
            int(cfg["training"].get("pair_chunk_size", 200000)),
        )
        labels = pair_set.labels
        if len(labels) == 0 or len(np.unique(labels)) < 2:
            metrics = {"auprc": float("nan"), "roc_auc": float("nan")}
        else:
            metrics = {
                "auprc": float(average_precision_score(labels, scores)),
                "roc_auc": float(roc_auc_score(labels, scores)),
            }
        per_relation[relation] = metrics
    return {
        "macro_auprc": float(
            np.nanmean([value["auprc"] for value in per_relation.values()])
        ),
        "macro_roc_auc": float(
            np.nanmean([value["roc_auc"] for value in per_relation.values()])
        ),
        "per_relation": per_relation,
    }


def load_trained_model(
    bundle: dict[str, Any], cfg: dict[str, Any], device: str | None = None
) -> tuple[RelationalHypergraphEncoder, Any, str, dict[str, Any]]:
    device = device or choose_device(str(cfg["training"].get("device", "auto")))
    checkpoint = torch.load(
        cfg["paths"]["checkpoint"], map_location=device, weights_only=False
    )
    model = create_model(bundle, cfg).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    data = bundle["data"].to(device)
    return model, data, device, checkpoint


@torch.no_grad()
def compute_embeddings(
    model: RelationalHypergraphEncoder, data: Any
) -> dict[str, np.ndarray]:
    model.eval()
    result = model(data.x_dict, data.edge_index_dict)
    return {key: value.detach().float().cpu().numpy() for key, value in result.items()}


@torch.no_grad()
def score_pair_set(
    model: RelationalHypergraphEncoder,
    embeddings: dict[str, torch.Tensor],
    relation: str,
    pair_set: Any,
    device: str,
    chunk_size: int,
) -> np.ndarray:
    scores: list[np.ndarray] = []
    pair_index = pair_set.edge_index
    for start in range(0, pair_index.shape[1], chunk_size):
        index = torch.as_tensor(
            pair_index[:, start : start + chunk_size], device=device, dtype=torch.long
        )
        scores.append(
            model.score_pairs(embeddings, relation, index).float().cpu().numpy()
        )
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def _all_relation_incidence_loss(
    model: RelationalHypergraphEncoder,
    embeddings: dict[str, torch.Tensor],
    bundle: dict[str, Any],
    split_name: str,
    device: str,
    chunk_size: int,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for relation in bundle["relations"]:
        pair_set = bundle["pair_sets"][relation][split_name]
        if len(pair_set.labels) == 0:
            continue
        labels_np = pair_set.labels
        pos = max(float(labels_np.sum()), 1.0)
        neg = max(float(len(labels_np) - labels_np.sum()), 1.0)
        pos_weight = torch.tensor(neg / pos, device=device)
        total = embeddings["cpg"].new_zeros(())
        count = 0
        for start in range(0, len(labels_np), chunk_size):
            stop = min(start + chunk_size, len(labels_np))
            index = torch.as_tensor(
                pair_set.edge_index[:, start:stop], device=device, dtype=torch.long
            )
            labels = torch.as_tensor(
                labels_np[start:stop], device=device, dtype=torch.float32
            )
            logits = model.score_pairs(embeddings, relation, index)
            total = total + F.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=pos_weight, reduction="sum"
            )
            count += len(labels)
        losses.append(total / max(count, 1))
    if not losses:
        raise RuntimeError(
            f"No labeled incidence pairs are available for split '{split_name}'"
        )
    return torch.stack(losses).mean()


def _write_history(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
