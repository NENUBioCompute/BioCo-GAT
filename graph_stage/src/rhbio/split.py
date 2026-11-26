from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IncidenceSplit:
    message: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class PairSet:
    edge_index: np.ndarray
    labels: np.ndarray
    group_ids: np.ndarray


def split_by_hyperedge(
    pairs: np.ndarray,
    ratios: dict[str, float],
    min_message_members: int,
    rng: np.random.Generator,
) -> IncidenceSplit:
    """Split `[2, n]` CpG/hyperedge pairs while retaining message members."""
    if pairs.shape[0] != 2:
        raise ValueError("pairs must have shape [2, n]")
    buckets: dict[str, list[np.ndarray]] = {
        key: [] for key in ("message", "train", "val", "test")
    }
    # Group once instead of scanning every membership for every hyperedge.  The
    # previous implementation was O(n_memberships * n_hyperedges), which is
    # prohibitive for the 489k-membership production graph.
    order = np.argsort(pairs[1], kind="stable")
    sorted_edges = pairs[1, order]
    _, starts, counts_per_edge = np.unique(
        sorted_edges, return_index=True, return_counts=True
    )
    for group_start, group_size in zip(starts, counts_per_edge):
        indices = order[group_start : group_start + group_size].copy()
        rng.shuffle(indices)
        n = len(indices)
        counts = _allocate_counts(n, ratios, min_message_members)
        start = 0
        for key in ("message", "train", "val", "test"):
            stop = start + counts[key]
            if stop > start:
                buckets[key].append(pairs[:, indices[start:stop]])
            start = stop
    return IncidenceSplit(
        **{key: _concat_pairs(value) for key, value in buckets.items()}
    )


def make_grouped_negatives(
    positives: np.ndarray,
    full_positive_pairs: np.ndarray,
    cpg_degree: np.ndarray,
    negatives_per_positive: int,
    degree_bins: int,
    rng: np.random.Generator,
    used_negatives: set[tuple[int, int]] | None = None,
) -> PairSet:
    """Keep each positive followed by degree-matched negatives for the same hyperedge."""
    if positives.shape[1] == 0:
        return PairSet(
            np.empty((2, 0), dtype=np.int64),
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.int64),
        )
    existing = {(int(c), int(e)) for c, e in full_positive_pairs.T}
    used_negatives = used_negatives if used_negatives is not None else set()
    existing.update(used_negatives)
    bins = _degree_bin_members(cpg_degree, degree_bins)
    cpg_to_bin = np.empty(len(cpg_degree), dtype=np.int64)
    for bin_id, members in enumerate(bins):
        cpg_to_bin[members] = bin_id
    pair_rows: list[tuple[int, int]] = []
    labels: list[float] = []
    groups: list[int] = []
    all_nodes = np.arange(len(cpg_degree), dtype=np.int64)
    for group_id, (cpg_id, edge_id) in enumerate(positives.T):
        cpg_id, edge_id = int(cpg_id), int(edge_id)
        pair_rows.append((cpg_id, edge_id))
        labels.append(1.0)
        groups.append(group_id)
        candidates = bins[cpg_to_bin[cpg_id]]
        for _ in range(negatives_per_positive):
            negative = _sample_non_member(candidates, all_nodes, edge_id, existing, rng)
            existing.add((negative, edge_id))
            used_negatives.add((negative, edge_id))
            pair_rows.append((negative, edge_id))
            labels.append(0.0)
            groups.append(group_id)
    return PairSet(
        edge_index=np.asarray(pair_rows, dtype=np.int64).T,
        labels=np.asarray(labels, dtype=np.float32),
        group_ids=np.asarray(groups, dtype=np.int64),
    )


def _allocate_counts(
    n: int, ratios: dict[str, float], min_message: int
) -> dict[str, int]:
    counts = {key: int(np.floor(n * ratios[key])) for key in ratios}
    counts["message"] = max(counts["message"], min(min_message, n))
    total = sum(counts.values())
    while total > n:
        candidates = [
            key for key in ("test", "val", "train", "message") if counts[key] > 0
        ]
        key = candidates[0]
        if key == "message" and counts[key] <= min(min_message, n):
            break
        counts[key] -= 1
        total -= 1
    remaining = n - sum(counts.values())
    order = ["message", "train", "val", "test"]
    for i in range(remaining):
        counts[order[i % len(order)]] += 1
    return counts


def _degree_bin_members(degree: np.ndarray, n_bins: int) -> list[np.ndarray]:
    order = np.argsort(degree, kind="stable")
    chunks = [
        chunk for chunk in np.array_split(order, min(n_bins, len(order))) if len(chunk)
    ]
    return [np.asarray(chunk, dtype=np.int64) for chunk in chunks]


def _sample_non_member(
    preferred: np.ndarray,
    fallback: np.ndarray,
    edge_id: int,
    existing: set[tuple[int, int]],
    rng: np.random.Generator,
) -> int:
    for pool in (preferred, fallback):
        for _ in range(100):
            candidate = int(rng.choice(pool))
            if (candidate, edge_id) not in existing:
                return candidate
    raise RuntimeError(f"Could not sample a negative member for hyperedge {edge_id}")


def _concat_pairs(items: list[np.ndarray]) -> np.ndarray:
    if not items:
        return np.empty((2, 0), dtype=np.int64)
    return np.concatenate(items, axis=1).astype(np.int64, copy=False)
