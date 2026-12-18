"""Graph construction utilities for the Longyuan/SDWPF spatial experiment.

Graph order:
    0: geographic distance graph
    1: Pearson correlation graph from TRAIN active-power series
    2: FastDTW graph from TRAIN active-power series

The paper specifies top-K neighbors but does not clearly expose every graph
construction hyperparameter. We therefore make K and DTW sampling explicit.
When the optional `fastdtw` package is unavailable, a band-constrained DTW
fallback is used and is recorded in the preparation metadata.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def _normalise_column_name(name: str) -> str:
    return "".join(ch.lower() for ch in str(name) if ch.isalnum())


def load_turbine_coordinates(path: str, node_ids: np.ndarray) -> np.ndarray:
    """Load x/y coordinates and return them in exactly `node_ids` order.

    Expected common columns include TurbID, x, y (case-insensitive). No
    coordinates are invented: a missing turbine or missing coordinate fails.
    """
    df = pd.read_csv(path)
    lookup = {_normalise_column_name(c): c for c in df.columns}

    id_col = next((lookup[k] for k in ("turbid", "turbineid", "turbine", "id")
                   if k in lookup), None)
    x_col = next((lookup[k] for k in ("x", "xcoord", "xcoordinate", "posx")
                  if k in lookup), None)
    y_col = next((lookup[k] for k in ("y", "ycoord", "ycoordinate", "posy")
                  if k in lookup), None)

    if x_col is None or y_col is None:
        raise ValueError(
            f"Could not identify coordinate columns in {path!r}. "
            f"Found columns: {list(df.columns)}. Expected x/y or x_coord/y_coord."
        )
    if id_col is None:
        raise ValueError(
            f"Could not identify turbine-ID column in {path!r}. "
            "Expected a TurbID/ID column plus x/y coordinates."
        )

    df = df[[id_col, x_col, y_col]].copy()
    df[id_col] = pd.to_numeric(df[id_col], errors="coerce")
    df[x_col] = pd.to_numeric(df[x_col], errors="coerce")
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
    df = df.dropna().drop_duplicates(subset=[id_col], keep="last")
    by_id = {int(row[id_col]): (float(row[x_col]), float(row[y_col]))
             for _, row in df.iterrows()}

    missing = [int(tid) for tid in node_ids if int(tid) not in by_id]
    if missing:
        raise ValueError(
            f"Coordinates missing for {len(missing)} turbines; examples: {missing[:10]}"
        )
    coords = np.asarray([by_id[int(tid)] for tid in node_ids], dtype=np.float32)
    if not np.isfinite(coords).all():
        raise ValueError("Coordinates contain NaN or infinite values.")
    return coords


def _topk_adjacency(scores: np.ndarray, k: int, largest: bool) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    n = scores.shape[0]
    if scores.shape != (n, n):
        raise ValueError(f"Expected square score matrix, got {scores.shape}")
    if n < 2:
        return np.zeros((n, n), dtype=np.float32)

    k = max(1, min(int(k), n - 1))
    s = scores.copy()
    np.fill_diagonal(s, -np.inf if largest else np.inf)
    adj = np.zeros((n, n), dtype=np.float32)

    for i in range(n):
        row = s[i]
        if largest:
            candidates = np.argpartition(row, -k)[-k:]
        else:
            candidates = np.argpartition(row, k - 1)[:k]
        candidates = candidates[np.isfinite(row[candidates])]
        adj[i, candidates] = 1.0

    # Symmetrize the top-K relation so the downstream GCN has a stable
    # undirected adjacency. This is an explicit engineering choice.
    adj = np.maximum(adj, adj.T)
    np.fill_diagonal(adj, 0.0)
    return adj.astype(np.float32)


def _fill_power_for_graph(power: np.ndarray,
                          valid_mask: Optional[np.ndarray]) -> np.ndarray:
    p = np.asarray(power, dtype=np.float64).copy()
    if p.ndim != 2:
        raise ValueError("power must have shape [time, nodes]")
    valid = np.isfinite(p)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)
    for node in range(p.shape[1]):
        vals = p[:, node][valid[:, node]]
        mean = float(vals.mean()) if vals.size else 0.0
        bad = ~np.isfinite(p[:, node]) | ~valid[:, node]
        p[bad, node] = mean
    return p


def _dtw_banded(a: np.ndarray, b: np.ndarray, radius: int = 6) -> float:
    """Memory-efficient constrained DTW fallback (used only without fastdtw)."""
    n, m = len(a), len(b)
    width = max(int(radius), abs(n - m))
    prev = {}
    for i in range(n):
        cur = {}
        j0 = max(0, i - width)
        j1 = min(m, i + width + 1)
        for j in range(j0, j1):
            cost = abs(float(a[i]) - float(b[j]))
            if i == 0 and j == 0:
                cur[j] = cost
                continue
            up = prev.get(j, float("inf"))
            left = cur.get(j - 1, float("inf"))
            diag = prev.get(j - 1, float("inf"))
            cur[j] = cost + min(up, left, diag)
        prev = cur
    value = prev.get(m - 1, float("inf"))
    return float(value / max(n + m, 1))


def _pairwise_dtw_distances(power: np.ndarray,
                            max_points: int = 256,
                            radius: int = 6) -> tuple[np.ndarray, str]:
    n_time, n_nodes = power.shape
    if n_time > max_points:
        indices = np.linspace(0, n_time - 1, max_points).round().astype(int)
        series = power[indices]
    else:
        series = power.copy()

    # Shape-normalize each turbine so the graph emphasizes temporal-pattern
    # similarity rather than absolute capacity differences.
    mean = series.mean(axis=0, keepdims=True)
    std = series.std(axis=0, keepdims=True)
    series = (series - mean) / np.maximum(std, 1e-6)

    try:
        from fastdtw import fastdtw  # type: ignore
        distance_fn = lambda a, b: float(fastdtw(a, b, radius=radius)[0])
        method = "fastdtw"
    except Exception:
        distance_fn = lambda a, b: _dtw_banded(a, b, radius=radius)
        method = "banded_dtw_fallback"

    distances = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            d = distance_fn(series[:, i], series[:, j])
            distances[i, j] = d
            distances[j, i] = d
    return distances, method


def build_graphs_from_arrays(
    train_power: np.ndarray,
    train_valid_mask: Optional[np.ndarray],
    coordinates: np.ndarray,
    k: int = 5,
    max_dtw_points: int = 256,
    dtw_radius: int = 6,
) -> tuple[np.ndarray, dict]:
    """Build [3,N,N] adjacency stack from TRAIN-only power and coordinates."""
    power = _fill_power_for_graph(train_power, train_valid_mask)
    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(f"coordinates must have shape [N,2], got {coordinates.shape}")
    if power.shape[1] != coordinates.shape[0]:
        raise ValueError(
            f"Power node count {power.shape[1]} != coordinate count {coordinates.shape[0]}"
        )

    delta = coordinates[:, None, :] - coordinates[None, :, :]
    dist = np.sqrt(np.square(delta).sum(axis=-1))
    a_dist = _topk_adjacency(dist, k=k, largest=False)

    corr = np.corrcoef(power, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    a_pearson = _topk_adjacency(corr, k=k, largest=True)

    dtw_dist, dtw_method = _pairwise_dtw_distances(
        power, max_points=max_dtw_points, radius=dtw_radius
    )
    a_dtw = _topk_adjacency(dtw_dist, k=k, largest=False)

    graphs = np.stack([a_dist, a_pearson, a_dtw], axis=0).astype(np.float32)
    metadata = {
        "graph_order": ["distance", "pearson", "fastdtw"],
        "graph_k": int(k),
        "graph_shape": list(graphs.shape),
        "dtw_method": dtw_method,
        "dtw_max_points": int(max_dtw_points),
        "dtw_radius": int(dtw_radius),
        "symmetrized": True,
        "pearson_fit_scope": "train_only",
        "dtw_fit_scope": "train_only",
    }
    return graphs, metadata
