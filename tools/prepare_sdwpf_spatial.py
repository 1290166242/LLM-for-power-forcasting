#!/usr/bin/env python
"""Prepare the raw long-format SDWPF CSV for joint 134-turbine forecasting.

Example:
python tools/prepare_sdwpf_spatial.py \
  --csv ./dataset/sdwpf/wtbdata_245days.csv \
  --location_csv ./dataset/sdwpf/sdwpf_baidukddcup2022_turb_location.csv \
  --output_dir ./dataset/sdwpf/processed_spatial \
  --train_ratio 0.8 --val_ratio 0.1 --graph_k 5

The scaler is fitted only on the training period. Pearson and DTW graphs are
also constructed from training-period Patv only. The location graph uses the
provided static turbine coordinates.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_provider.graph.sdwpf_graph import (  # noqa: E402
    build_graphs_from_arrays,
    load_turbine_coordinates,
)

FEATURES = ["Wspd", "Wdir", "Etmp", "Itmp", "Ndir",
            "Pab1", "Pab2", "Pab3", "Prtv", "Patv"]
TARGET = "Patv"
SAMPLES_PER_DAY = 144


def minutes_of_day(value) -> int:
    s = str(value).strip()
    match = re.match(r"^(\d{1,2}):(\d{1,2})(?::\d{1,2})?$", s)
    if not match:
        raise ValueError(f"Unexpected Tmstamp value: {value!r}; expected H:MM")
    hour, minute = int(match.group(1)), int(match.group(2))
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Invalid time of day: {value!r}")
    if minute % 10 != 0:
        raise ValueError(f"Timestamp {value!r} is not on a 10-minute grid.")
    return hour * 60 + minute


def read_raw_arrays(csv_path: Path, chunksize: int):
    required = ["TurbID", "Day", "Tmstamp"] + FEATURES
    # First pass: identify node IDs and the observed day range without loading
    # all 4.7M records into a single pandas DataFrame.
    ids = set()
    min_day, max_day = None, None
    for chunk in pd.read_csv(csv_path, usecols=["TurbID", "Day"], chunksize=chunksize):
        node_values = pd.to_numeric(chunk["TurbID"], errors="coerce").dropna().astype(int)
        day_values = pd.to_numeric(chunk["Day"], errors="coerce").dropna().astype(int)
        ids.update(node_values.tolist())
        if len(day_values):
            lo, hi = int(day_values.min()), int(day_values.max())
            min_day = lo if min_day is None else min(min_day, lo)
            max_day = hi if max_day is None else max(max_day, hi)

    node_ids = np.asarray(sorted(ids), dtype=np.int64)
    if len(node_ids) == 0 or min_day is None:
        raise ValueError("No turbine IDs or Day values found in the CSV.")
    n_days = max_day - min_day + 1
    n_times = n_days * SAMPLES_PER_DAY
    node_lookup = {int(tid): i for i, tid in enumerate(node_ids)}
    values = np.full((n_times, len(node_ids), len(FEATURES)), np.nan, dtype=np.float32)
    row_present = np.zeros((n_times, len(node_ids)), dtype=bool)

    usecols = required
    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=chunksize):
        chunk["TurbID"] = pd.to_numeric(chunk["TurbID"], errors="coerce")
        chunk["Day"] = pd.to_numeric(chunk["Day"], errors="coerce")
        chunk = chunk.dropna(subset=["TurbID", "Day"]).copy()
        chunk["TurbID"] = chunk["TurbID"].astype(int)
        chunk["Day"] = chunk["Day"].astype(int)

        tod = np.asarray([minutes_of_day(v) for v in chunk["Tmstamp"].astype(str)], dtype=np.int32)
        day_offset = chunk["Day"].to_numpy(dtype=np.int64) - int(min_day)
        time_idx = day_offset * SAMPLES_PER_DAY + tod // 10
        node_idx = chunk["TurbID"].map(node_lookup).to_numpy(dtype=np.int64)
        matrix = chunk[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)

        good = (time_idx >= 0) & (time_idx < n_times) & (node_idx >= 0) & (tod % 10 == 0)
        values[time_idx[good], node_idx[good], :] = matrix[good]
        row_present[time_idx[good], node_idx[good]] = True

    return values, row_present, node_ids, int(min_day), int(max_day)


def fit_and_transform(values: np.ndarray, row_present: np.ndarray,
                      train_end: int, target_idx: int):
    """Apply SDWPF target-quality rules, train-only imputation and scaling."""
    clean = values.copy()
    patv_raw = clean[:, :, target_idx].copy()
    wspd = clean[:, :, FEATURES.index("Wspd")]
    wdir = clean[:, :, FEATURES.index("Wdir")]
    ndir = clean[:, :, FEATURES.index("Ndir")]
    blades = clean[:, :, [FEATURES.index("Pab1"), FEATURES.index("Pab2"), FEATURES.index("Pab3")]]

    mask = row_present & np.isfinite(patv_raw)
    mask &= ~((patv_raw <= 0) & np.isfinite(wspd) & (wspd > 2.5))
    mask &= ~np.any(np.isfinite(blades) & (blades > 89.0), axis=-1)
    mask &= ~(np.isfinite(wdir) & ((wdir < -180.0) | (wdir > 180.0)))
    mask &= ~(np.isfinite(ndir) & ((ndir < -720.0) | (ndir > 720.0)))

    # Official SDWPF preprocessing convention: negative power is clipped to 0.
    for power_name in ("Prtv", "Patv"):
        idx = FEATURES.index(power_name)
        neg = np.isfinite(clean[:, :, idx]) & (clean[:, :, idx] < 0)
        clean[:, :, idx][neg] = 0.0

    # Unknown Patv values are excluded from both the loss and evaluation.
    # For input continuity, their numeric placeholder is imputed from train only.
    clean[:, :, target_idx][~mask] = np.nan

    train = clean[:train_end]
    train_mask = mask[:train_end]
    global_means = np.zeros(len(FEATURES), dtype=np.float64)
    node_means = np.zeros((clean.shape[1], len(FEATURES)), dtype=np.float64)

    for f_idx, name in enumerate(FEATURES):
        feat_train = train[:, :, f_idx].astype(np.float64)
        if name == TARGET:
            valid = train_mask & np.isfinite(feat_train)
            vals = feat_train[valid]
        else:
            vals = feat_train[np.isfinite(feat_train)]
        global_mean = float(np.mean(vals)) if vals.size else 0.0
        global_means[f_idx] = global_mean

        for node in range(clean.shape[1]):
            node_vals = feat_train[:, node]
            if name == TARGET:
                node_valid = train_mask[:, node] & np.isfinite(node_vals)
                node_vals = node_vals[node_valid]
            else:
                node_vals = node_vals[np.isfinite(node_vals)]
            node_means[node, f_idx] = float(np.mean(node_vals)) if node_vals.size else global_mean

    for f_idx in range(len(FEATURES)):
        for node in range(clean.shape[1]):
            col = clean[:, node, f_idx]
            bad = ~np.isfinite(col)
            if np.any(bad):
                col[bad] = node_means[node, f_idx]
            clean[:, node, f_idx] = col

    scaler_mean = np.zeros(len(FEATURES), dtype=np.float32)
    scaler_std = np.ones(len(FEATURES), dtype=np.float32)
    for f_idx, name in enumerate(FEATURES):
        train_feat = clean[:train_end, :, f_idx].astype(np.float64)
        if name == TARGET:
            valid = train_mask & np.isfinite(train_feat)
            vals = train_feat[valid]
        else:
            vals = train_feat.reshape(-1)
        mu = float(vals.mean()) if vals.size else 0.0
        sigma = float(vals.std()) if vals.size else 1.0
        if not np.isfinite(sigma) or sigma < 1e-6:
            sigma = 1.0
        scaler_mean[f_idx] = mu
        scaler_std[f_idx] = sigma

    scaled = (clean - scaler_mean[None, None, :]) / scaler_std[None, None, :]
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return scaled, mask.astype(bool), clean, scaler_mean, scaler_std


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Raw wtbdata_245days.csv")
    parser.add_argument("--location_csv", required=True, help="CSV containing TurbID,x,y")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--chunksize", type=int, default=400000)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--graph_k", type=int, default=5)
    parser.add_argument("--dtw_max_points", type=int, default=256)
    parser.add_argument("--dtw_radius", type=int, default=6)
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("Require train_ratio > 0, val_ratio > 0 and train_ratio+val_ratio < 1.")

    csv_path = Path(args.csv)
    loc_path = Path(args.location_csv)
    out_dir = Path(args.output_dir)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {csv_path}")
    if not loc_path.exists():
        raise FileNotFoundError(
            f"Turbine coordinate CSV not found: {loc_path}. "
            "The distance graph requires real turbine coordinates; do not fabricate them."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Reading raw SDWPF CSV in chunks: {csv_path}")
    values, row_present, node_ids, min_day, max_day = read_raw_arrays(csv_path, args.chunksize)
    n_times, n_nodes, n_features = values.shape
    train_end = int(n_times * args.train_ratio)
    val_end = int(n_times * (args.train_ratio + args.val_ratio))
    target_idx = FEATURES.index(TARGET)

    print(f"      time steps={n_times}, turbines={n_nodes}, features={n_features}")
    print(f"      chronological split: train=[0,{train_end}), val=[{train_end},{val_end}), test=[{val_end},{n_times})")

    print("[2/4] Cleaning labels, imputing from train only, and standardizing")
    scaled, target_mask, clean_raw, scaler_mean, scaler_std = fit_and_transform(
        values, row_present, train_end, target_idx
    )

    print("[3/4] Building distance/Pearson/DTW graphs (Pearson and DTW use train only)")
    coords = load_turbine_coordinates(str(loc_path), node_ids)
    train_power = clean_raw[:train_end, :, target_idx]
    train_valid = target_mask[:train_end]
    graphs, graph_meta = build_graphs_from_arrays(
        train_power=train_power,
        train_valid_mask=train_valid,
        coordinates=coords,
        k=args.graph_k,
        max_dtw_points=args.dtw_max_points,
        dtw_radius=args.dtw_radius,
    )

    print("[4/4] Saving cache")
    np.save(out_dir / "values_scaled.npy", scaled)
    np.save(out_dir / "target_mask.npy", target_mask.astype(np.uint8))
    np.save(out_dir / "graph_adj.npy", graphs)
    np.save(out_dir / "node_ids.npy", node_ids)
    np.save(out_dir / "coordinates.npy", coords)

    metadata = {
        "dataset": "sdwpf_spatial",
        "raw_csv": str(csv_path.resolve()),
        "location_csv": str(loc_path.resolve()),
        "node_ids": node_ids.astype(int).tolist(),
        "num_nodes": int(n_nodes),
        "feature_names": FEATURES,
        "target_name": TARGET,
        "target_index": int(target_idx),
        "num_features": int(n_features),
        "num_time_steps": int(n_times),
        "min_day": int(min_day),
        "max_day": int(max_day),
        "samples_per_day": int(SAMPLES_PER_DAY),
        "synthetic_time_origin": "relative Day/Tmstamp index; not a real calendar date",
        "train_ratio": float(args.train_ratio),
        "val_ratio": float(args.val_ratio),
        "test_ratio": float(1.0 - args.train_ratio - args.val_ratio),
        "train_end": int(train_end),
        "val_end": int(val_end),
        "scaler_mean": scaler_mean.astype(float).tolist(),
        "scaler_std": scaler_std.astype(float).tolist(),
        "target_mask_rules": [
            "missing target",
            "Patv <= 0 and Wspd > 2.5",
            "any Pab1/Pab2/Pab3 > 89",
            "Wdir outside [-180,180]",
            "Ndir outside [-720,720]",
        ],
        "negative_power_policy": "clip finite negative Prtv and Patv to 0",
        "imputation_scope": "train-only node-feature mean, global train mean fallback",
        **graph_meta,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved spatial cache to: {out_dir.resolve()}")
    print(f"Graph shape: {graphs.shape}; valid target ratio: {target_mask.mean():.4f}")
    print("Note: for the closest paper reproduction, install `fastdtw`; otherwise the fallback is banded DTW.")


if __name__ == "__main__":
    main()
