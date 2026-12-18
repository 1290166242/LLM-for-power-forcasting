"""Spatial joint-window dataset for SDWPF / Longyuan wind farm.

The preprocessing script must be run once first:
    python tools/prepare_sdwpf_spatial.py ...

Each sample is a dictionary suitable for a spatial model:
    past_values: [T, N, F]
    target:      [H, N, 1]
    target_mask: [H, N, 1]
    graph_adj:   [3, N, N]

Unlike the existing single-turbine SDWPF adapter, this dataset keeps all
turbines aligned on the same 10-minute timeline.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


class SdwpfSpatialDataset(Dataset):
    def __init__(
        self,
        root_path: str = "./dataset/sdwpf",
        flag: str = "train",
        size: Optional[Sequence[int]] = None,
        data_path: str = "wtbdata_245days.csv",
        cache_dir: Optional[str] = None,
        seq_len: int = 36,
        pred_len: int = 1,
        **kwargs,
    ):
        if flag not in {"train", "val", "test"}:
            raise ValueError(f"flag must be train/val/test, got {flag!r}")
        if size is not None:
            seq_len = int(size[0])
            pred_len = int(size[-1])
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.flag = flag

        root = Path(root_path)
        self.cache_dir = Path(cache_dir) if cache_dir else root / "processed_spatial"
        if not (self.cache_dir / "metadata.json").exists():
            raise FileNotFoundError(
                f"Spatial cache not found at {self.cache_dir}. "
                "Run tools/prepare_sdwpf_spatial.py before training."
            )

        self.metadata = json.loads((self.cache_dir / "metadata.json").read_text(encoding="utf-8"))
        self.values = np.load(self.cache_dir / "values_scaled.npy", mmap_mode="r")
        self.target_mask_all = np.load(self.cache_dir / "target_mask.npy", mmap_mode="r")
        self.graph_adj = np.load(self.cache_dir / "graph_adj.npy").astype(np.float32)

        self.node_ids = np.asarray(self.metadata["node_ids"], dtype=np.int64)
        self.feature_names = list(self.metadata["feature_names"])
        self.target_index = int(self.metadata["target_index"])
        self.target_mean = float(self.metadata["scaler_mean"][self.target_index])
        self.target_std = float(self.metadata["scaler_std"][self.target_index])

        self.train_end = int(self.metadata["train_end"])
        self.val_end = int(self.metadata["val_end"])
        self.total_steps = int(self.values.shape[0])

        if flag == "train":
            self.label_start = self.seq_len
            self.label_end = self.train_end
        elif flag == "val":
            self.label_start = self.train_end
            self.label_end = self.val_end
        else:
            self.label_start = self.val_end
            self.label_end = self.total_steps

        self.length = max(0, self.label_end - self.label_start - self.pred_len + 1)
        if self.length <= 0:
            raise ValueError(
                f"Split {flag!r} has no windows: label range "
                f"[{self.label_start},{self.label_end}), pred_len={self.pred_len}"
            )

        self.info = {
            "api_version": "spatial_v1",
            "data_api": "spatial_v1",
            "dataset": "sdwpf_spatial",
            "num_nodes": int(len(self.node_ids)),
            "num_features": int(len(self.feature_names)),
            "feature_names": self.feature_names,
            "target_name": "Patv",
            "target": "Patv",
            "target_index": self.target_index,
            "output_dim": 1,
            "seq_len": self.seq_len,
            "pred_len": self.pred_len,
            "split": self.flag,
            "num_samples": self.length,
            "cache_dir": str(self.cache_dir),
        }

    def __len__(self):
        return self.length

    def __getitem__(self, index: int):
        if index < 0 or index >= self.length:
            raise IndexError(index)
        target_start = self.label_start + int(index)
        x_start = target_start - self.seq_len
        target_end = target_start + self.pred_len

        # Copy mmap slices to writable arrays before converting to tensors.
        x = np.array(self.values[x_start:target_start], dtype=np.float32, copy=True)
        y = np.array(
            self.values[target_start:target_end, :, self.target_index:self.target_index + 1],
            dtype=np.float32,
            copy=True,
        )
        y_mask = np.array(
            self.target_mask_all[target_start:target_end, :, None],
            dtype=np.float32,
            copy=True,
        )
        x_mask = np.array(
            self.target_mask_all[x_start:target_start, :, None],
            dtype=np.float32,
            copy=True,
        )

        return {
            "past_values": torch.from_numpy(x),                    # [T,N,F]
            "past_target": torch.from_numpy(x[:, :, self.target_index:self.target_index + 1].copy()),
            "past_target_mask": torch.from_numpy(x_mask),          # [T,N,1]
            "target": torch.from_numpy(y),                         # [H,N,1]
            "target_mask": torch.from_numpy(y_mask),               # [H,N,1]
            "graph_adj": torch.from_numpy(self.graph_adj.copy()),  # [3,N,N]
            "node_ids": torch.from_numpy(self.node_ids.copy()),
        }

    def inverse_transform_target(self, data):
        """Convert standardized Patv back to kW."""
        return data * self.target_std + self.target_mean
