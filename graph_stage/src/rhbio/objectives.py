from __future__ import annotations

import torch
from torch.nn import functional as F


def mask_feature_rows(
    x: torch.Tensor, rate: float
) -> tuple[torch.Tensor, torch.Tensor]:
    mask = torch.rand(x.shape[0], device=x.device) < float(rate)
    if not mask.any():
        mask[torch.randint(0, x.shape[0], (1,), device=x.device)] = True
    masked = x.clone()
    masked[mask] = 0.0
    return masked, mask


def incidence_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    positives = labels.sum().clamp_min(1.0)
    negatives = (1.0 - labels).sum().clamp_min(1.0)
    pos_weight = negatives / positives
    return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)


def contrastive_loss(
    view_a: torch.Tensor, view_b: torch.Tensor, temperature: float
) -> torch.Tensor:
    if view_a.shape[0] < 2:
        return view_a.new_zeros(())
    a = F.normalize(view_a, dim=-1)
    b = F.normalize(view_b, dim=-1)
    logits = a @ b.T / float(temperature)
    targets = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def hierarchy_margin_loss(
    edge_embeddings: torch.Tensor,
    hierarchy_pairs: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    if hierarchy_pairs.numel() == 0:
        return edge_embeddings.new_zeros(())
    child = F.normalize(edge_embeddings[hierarchy_pairs[0]], dim=-1)
    parent = F.normalize(edge_embeddings[hierarchy_pairs[1]], dim=-1)
    negative_parent = parent[torch.randperm(parent.shape[0], device=parent.device)]
    positive_similarity = (child * parent).sum(dim=-1)
    negative_similarity = (child * negative_parent).sum(dim=-1)
    return F.relu(float(margin) - positive_similarity + negative_similarity).mean()


def embedding_decorrelation_loss(
    embeddings: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Penalize collapsed dimensions and correlated embedding coordinates.

    This is a small VICReg-style regularizer applied only to hyperedge
    embeddings.  It improves effective rank without using patient labels or
    altering the structural train/validation/test split.
    """
    if embeddings.shape[0] < 2 or embeddings.shape[1] < 2:
        zero = embeddings.new_zeros(())
        return zero, zero
    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    variance = centered.var(dim=0, unbiased=False)
    variance_loss = F.relu(1.0 - torch.sqrt(variance + 1e-4)).mean()
    standardized = centered / torch.sqrt(variance + 1e-4)
    covariance = standardized.T @ standardized / float(standardized.shape[0])
    off_diagonal = covariance - torch.diag_embed(torch.diagonal(covariance))
    covariance_loss = off_diagonal.square().sum() / float(embeddings.shape[1])
    return variance_loss, covariance_loss
