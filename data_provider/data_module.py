import json
import os

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from data_provider.datasets.base import PowerForecastDataset
from data_provider.datasets.joint_power import JointPowerForecastDataset
from data_provider.preprocessing import PreprocessingPipeline
from utils.timefeatures import time_features
from data_provider.datasets.sdwpf_spatial import (
    SdwpfSpatialDataset
)

def _manual_time_features(timestamps, freq):
    stamp = pd.DataFrame({"date": pd.to_datetime(timestamps)})
    stamp["month"] = stamp.date.dt.month
    stamp["day"] = stamp.date.dt.day
    stamp["weekday"] = stamp.date.dt.weekday
    stamp["hour"] = stamp.date.dt.hour
    freq = str(freq).lower()
    if "min" in freq or freq in {"t", "min"}:
        stamp["minute"] = stamp.date.dt.minute
    return stamp.drop(columns=["date"]).to_numpy(dtype=np.float32)


def build_time_feature_matrix(timestamps, embed, freq):
    # utils/timefeatures.py from the original forecasting framework expects a
    # pandas.DatetimeIndex (its feature classes access .minute/.hour/.day, etc.).
    # Do NOT convert timestamps to a NumPy array here.
    timestamps = pd.DatetimeIndex(pd.to_datetime(timestamps))

    if embed == "timeF":
        matrix = time_features(timestamps, freq=freq)
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix[None, :]
        return matrix.transpose(1, 0)

    return _manual_time_features(timestamps, freq)


class ForecastDataModule:
    """Prepare one canonical time-series table and expose unified V2 DataLoaders."""

    api_version = "power_v2"

    def __init__(self, args, adapter_cls):
        self.args = args
        self.adapter = adapter_cls(args)
        self.run_dir = os.path.abspath(args.run_dir)
        self.artifacts_dir = os.path.join(self.run_dir, "artifacts")
        os.makedirs(self.artifacts_dir, exist_ok=True)
        self.preprocessor_path = os.path.join(self.artifacts_dir, "preprocessor.pkl")
        self.schema_path = os.path.join(self.artifacts_dir, "feature_schema.json")
        self.summary_path = os.path.join(self.artifacts_dir, "dataset_summary.json")

        self.prepared = False
        self.datasets = {}
        self.frame = None
        self.feature_names = None
        self.target_index = None
        self.processed_values = None
        self.time_feature_matrix = None
        self.target_valid_mask = None
        self.pipeline = None
        self.split_bounds = None
        self.info = None
        self.dataset_metadata = {}
        self.joint_turbine_ranges = None

    def prepare(self):
        if self.prepared:
            return

        loaded = self.adapter.load()
        if not isinstance(loaded, tuple) or len(loaded) not in {2, 3}:
            raise TypeError(
                "Dataset adapter.load() must return (frame, feature_names) or "
                "(frame, feature_names, extra_info)."
            )

        frame, feature_names = loaded[:2]
        extra = loaded[2] if len(loaded) == 3 else {}
        extra = extra or {}

        self.frame = frame.reset_index(drop=True)
        self.feature_names = list(feature_names)
        self.dataset_metadata = dict(extra.get("dataset_metadata") or {})

        mask = extra.get("target_valid_mask")
        if mask is None:
            self.target_valid_mask = np.ones(len(self.frame), dtype=bool)
        else:
            self.target_valid_mask = np.asarray(mask, dtype=bool).reshape(-1)
            if len(self.target_valid_mask) != len(self.frame):
                raise ValueError(
                    "Adapter target_valid_mask must have the same number of rows as the canonical frame."
                )

        self._validate_split_ratios()
        if extra.get("joint_turbine_ranges") is not None:
            self._prepare_joint(frame, feature_names, extra)
            return

        adapter_split_bounds = extra.get("split_bounds")
        if adapter_split_bounds is not None:
            self.split_bounds = self._validate_split_bounds(adapter_split_bounds, len(self.frame))
        else:
            self.split_bounds = self._compute_split_bounds(len(self.frame))

        feature_frame = self.frame[self.feature_names].copy()
        train_start, train_end = self.split_bounds["train"]
        train_frame = feature_frame.iloc[train_start:train_end].copy()
        train_target_mask = self.target_valid_mask[train_start:train_end]

        should_load = (
            getattr(self.args, "mode", "train") in {"test", "predict"}
            and os.path.exists(self.preprocessor_path)
        )

        if should_load:
            self.pipeline = PreprocessingPipeline.load(self.preprocessor_path)
            self._validate_loaded_pipeline()
            print(f"Loaded preprocessing artifact: {self.preprocessor_path}")
        else:
            self.pipeline = PreprocessingPipeline(
                feature_names=self.feature_names,
                target_name=self.args.target,
                missing_method=self.args.missing_method,
                outlier_method=self.args.outlier_method,
                outlier_lower_quantile=self.args.outlier_lower_quantile,
                outlier_upper_quantile=self.args.outlier_upper_quantile,
                outlier_iqr_factor=self.args.outlier_iqr_factor,
                outlier_zscore_limit=self.args.outlier_zscore_limit,
                input_scaler=self.args.input_scaler,
                target_scaler=self.args.target_scaler,
                target_capacity=self.args.target_capacity,
            )
            self.pipeline.fit(train_frame, target_valid_mask=train_target_mask)
            self.pipeline.save(self.preprocessor_path)
            print(f"Saved preprocessing artifact: {self.preprocessor_path}")

        self.processed_values = self.pipeline.transform(feature_frame)
        self.target_index = int(self.pipeline.target_index)
        self.time_feature_matrix = build_time_feature_matrix(
            self.frame[self.args.date_col], self.args.embed, self.args.freq
        )

        self.info = {
            "api_version": self.api_version,
            "dataset_name": self.args.data,
            "data_path": self.args.data_path,
            "date_col": self.args.date_col,
            "feature_names": self.feature_names,
            "num_features": len(self.feature_names),
            "target_name": self.args.target,
            "target_index": self.target_index,
            "output_dim": 1,
            "site_id": int(self.args.site_id),
            "split_bounds": self.split_bounds,
            "preprocessing": self.pipeline.describe(),
            "has_target_mask": bool(not np.all(self.target_valid_mask)),
            "valid_target_ratio": float(self.target_valid_mask.mean()),
            "dataset_metadata": self.dataset_metadata,
        }
        self._save_artifacts()
        self.prepared = True

    def _prepare_joint(self, frame, feature_names, extra):
        """Fit preprocessing on pooled train rows and retain turbine boundaries."""
        self.frame = frame.reset_index(drop=True)
        self.feature_names = list(feature_names)
        self.joint_turbine_ranges = list(extra["joint_turbine_ranges"])
        self.target_valid_mask = np.asarray(extra["target_valid_mask"], dtype=bool)
        self.dataset_metadata = dict(extra.get("dataset_metadata") or {})

        feature_frame = self.frame[self.feature_names].copy()
        train_parts = []
        train_masks = []
        for record in self.joint_turbine_ranges:
            offset = int(record["start"])
            local_start, local_end = map(int, record["splits"]["train"])
            a, b = offset + local_start, offset + local_end
            train_parts.append(feature_frame.iloc[a:b])
            train_masks.append(self.target_valid_mask[a:b])

        train_frame = pd.concat(train_parts, axis=0, ignore_index=True)
        train_target_mask = np.concatenate(train_masks).astype(bool)

        should_load = (
            getattr(self.args, "mode", "train") in {"test", "predict"}
            and os.path.exists(self.preprocessor_path)
        )
        if should_load:
            self.pipeline = PreprocessingPipeline.load(self.preprocessor_path)
            self._validate_loaded_pipeline()
            print(f"Loaded preprocessing artifact: {self.preprocessor_path}")
        else:
            self.pipeline = PreprocessingPipeline(
                feature_names=self.feature_names,
                target_name=self.args.target,
                missing_method=self.args.missing_method,
                outlier_method=self.args.outlier_method,
                outlier_lower_quantile=self.args.outlier_lower_quantile,
                outlier_upper_quantile=self.args.outlier_upper_quantile,
                outlier_iqr_factor=self.args.outlier_iqr_factor,
                outlier_zscore_limit=self.args.outlier_zscore_limit,
                input_scaler=self.args.input_scaler,
                target_scaler=self.args.target_scaler,
                target_capacity=self.args.target_capacity,
            )
            self.pipeline.fit(train_frame, target_valid_mask=train_target_mask)
            self.pipeline.save(self.preprocessor_path)
            print(f"Saved joint preprocessing artifact: {self.preprocessor_path}")

        self.processed_values = self.pipeline.transform(feature_frame)
        self.target_index = int(self.pipeline.target_index)
        self.time_feature_matrix = build_time_feature_matrix(
            self.frame[self.args.date_col], self.args.embed, self.args.freq
        )

        self.split_bounds = {
            "strategy": "per_turbine_chronological",
            "ratios": {
                "train": float(self.args.train_ratio),
                "val": float(self.args.val_ratio),
                "test": float(self.args.test_ratio),
            },
        }
        self.info = {
            "api_version": self.api_version,
            "dataset_name": self.args.data,
            "data_path": self.args.data_path,
            "date_col": self.args.date_col,
            "feature_names": self.feature_names,
            "num_features": len(self.feature_names),
            "target_name": self.args.target,
            "target_index": self.target_index,
            "output_dim": 1,
            "site_id": -1,
            "split_bounds": self.split_bounds,
            "preprocessing": self.pipeline.describe(),
            "has_target_mask": bool(not np.all(self.target_valid_mask)),
            "valid_target_ratio": float(self.target_valid_mask.mean()),
            "dataset_metadata": self.dataset_metadata,
            "joint_training": True,
            "num_turbines": len(self.joint_turbine_ranges),
        }
        self._save_joint_artifacts()
        self.prepared = True

    def _joint_records_for_split(self, flag):
        records = []
        for item in self.joint_turbine_ranges:
            records.append({
                "turbine_id": int(item["turbine_id"]),
                "start": int(item["start"]),
                "end": int(item["end"]),
                "splits": item["splits"],
            })
        return records

    def _build_joint_dataset(self, flag):
        return JointPowerForecastDataset(
            values=self.processed_values,
            time_features=self.time_feature_matrix,
            target_valid_mask=self.target_valid_mask,
            target_index=self.target_index,
            seq_len=self.args.seq_len,
            label_len=self.args.label_len,
            pred_len=self.args.pred_len,
            turbine_records=self._joint_records_for_split(flag),
            split=flag,
        )

    def _save_joint_artifacts(self):
        schema = {
            "api_version": self.api_version,
            "dataset_mode": "multi_turbine_joint",
            "date_col": self.args.date_col,
            "feature_names": self.feature_names,
            "target_name": self.args.target,
            "target_index": self.target_index,
            "num_features": len(self.feature_names),
            "output_dim": 1,
            "turbine_ids": [int(x["turbine_id"]) for x in self.joint_turbine_ranges],
            "has_target_mask": bool(not np.all(self.target_valid_mask)),
        }
        with open(self.schema_path, "w", encoding="utf-8") as file:
            json.dump(schema, file, indent=2, ensure_ascii=False)

        split_summary = {}
        for flag in ("train", "val", "test"):
            dataset = self._build_joint_dataset(flag)
            split_summary[flag] = {
                "samples": len(dataset),
                "samples_by_turbine": dataset.turbine_sample_counts(),
            }

        summary = {
            "rows": int(len(self.frame)),
            "num_turbines": len(self.joint_turbine_ranges),
            "turbine_ranges": self.joint_turbine_ranges,
            "sample_counts": split_summary,
            "valid_target_ratio": float(self.target_valid_mask.mean()),
            "preprocessing": self.pipeline.describe(),
            "dataset_metadata": self.dataset_metadata,
        }
        with open(self.summary_path, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, ensure_ascii=False)

    def get_loader(self, flag):
        self.prepare()
        if flag not in {"train", "val", "test"}:
            raise ValueError(
                f"V2 data module currently supports train/val/test, got '{flag}'. "
                "Prediction-only windows will be finalized with future-known covariates/NWP."
            )

        if self.joint_turbine_ranges is not None:
            if flag not in self.datasets:
                self.datasets[flag] = self._build_joint_dataset(flag)
            dataset = self.datasets[flag]
            shuffle = flag == "train"
            loader = DataLoader(
                dataset,
                batch_size=self.args.batch_size,
                shuffle=shuffle,
                num_workers=self.args.num_workers,
                drop_last=(flag == "train"),
                pin_memory=bool(getattr(self.args, "use_gpu", False)),
            )
            print(
                f"{flag}: {len(dataset)} pooled windows from "
                f"{len(self.joint_turbine_ranges)} turbines | "
                f"shuffle={shuffle} | joint_training=True"
            )
            return dataset, loader, self.info

        # Resolve the split bounds on every call. This keeps the logging below
        # valid even when a cached Dataset is reused.
        split_start, split_end = self.split_bounds[flag]

        if flag not in self.datasets:
            self.datasets[flag] = PowerForecastDataset(
                values=self.processed_values,
                time_features=self.time_feature_matrix,
                seq_len=self.args.seq_len,
                label_len=self.args.label_len,
                pred_len=self.args.pred_len,
                split_start=split_start,
                split_end=split_end,
                target_index=self.target_index,
                site_id=self.args.site_id,
                split_name=flag,
                target_valid_mask=self.target_valid_mask,
            )

        dataset = self.datasets[flag]
        if flag == "train":
            shuffle = True
            drop_last = True
        else:
            shuffle = False
            drop_last = False

        loader = DataLoader(
            dataset,
            batch_size=self.args.batch_size,
            shuffle=shuffle,
            num_workers=self.args.num_workers,
            drop_last=drop_last,
        )
        print(
            f"{flag}: {len(dataset)} samples | api={self.api_version} | "
            f"valid_target_ratio={self.target_valid_mask[split_start:split_end].mean():.4f}"
        )
        if self.args.data == "sdwpf_spatial":
            cache_dir = getattr(
                self.args,
                "cache_dir",
                None
            )

            if not cache_dir:
                cache_dir = os.path.join(
                    self.args.root_path,
                    "processed_spatial"
                )

            dataset = SdwpfSpatialDataset(
                root_path=self.args.root_path,
                cache_dir=cache_dir,
                flag=flag,
                seq_len=self.args.seq_len,
                pred_len=self.args.pred_len,
            )

            loader = DataLoader(
                dataset,
                batch_size=self.args.batch_size,
                shuffle=(flag == "train"),
                num_workers=self.args.num_workers,
                drop_last=False,
                pin_memory=bool(
                    getattr(self.args, "use_gpu", False)
                ),
            )

            return dataset, loader, dataset.info
        return dataset, loader, self.info

    def inverse_target(self, values):
        self.prepare()
        return self.pipeline.inverse_target(values)

    def _validate_loaded_pipeline(self):
        if self.pipeline.feature_names != self.feature_names:
            raise ValueError(
                "Current dataset feature schema differs from the saved preprocessing artifact. "
                f"saved={self.pipeline.feature_names}, current={self.feature_names}"
            )
        if self.pipeline.target_name != self.args.target:
            raise ValueError(
                f"Saved target '{self.pipeline.target_name}' != current target '{self.args.target}'."
            )

    def _validate_split_ratios(self):
        ratios = [self.args.train_ratio, self.args.val_ratio, self.args.test_ratio]
        if any(value <= 0 for value in ratios):
            raise ValueError("train/val/test ratios must all be > 0.")
        if abs(sum(ratios) - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + val_ratio + test_ratio must equal 1.0, got {sum(ratios):.6f}."
            )

    def _compute_split_bounds(self, length):
        train_end = int(length * self.args.train_ratio)
        val_size = int(length * self.args.val_ratio)
        val_end = train_end + val_size
        test_end = length
        if train_end <= self.args.seq_len + self.args.pred_len:
            raise ValueError("Training split is too short for seq_len + pred_len.")
        return {
            "train": [0, train_end],
            "val": [train_end, val_end],
            "test": [val_end, test_end],
        }

    def _validate_split_bounds(self, bounds, length):
        expected = {"train", "val", "test"}
        if set(bounds) != expected:
            raise ValueError(f"Adapter split_bounds must contain exactly {expected}.")

        normalized = {}
        previous_end = 0
        for name in ["train", "val", "test"]:
            start, end = map(int, bounds[name])
            if start != previous_end:
                raise ValueError(f"Split '{name}' must start at {previous_end}, got {start}.")
            if not (0 <= start < end <= length):
                raise ValueError(f"Invalid split '{name}': {[start, end]} for length={length}.")
            normalized[name] = [start, end]
            previous_end = end
        if previous_end != length:
            raise ValueError(f"Final test split must end at dataset length={length}.")
        return normalized

    def _save_artifacts(self):
        schema = {
            "api_version": self.api_version,
            "date_col": self.args.date_col,
            "feature_names": self.feature_names,
            "target_name": self.args.target,
            "target_index": self.target_index,
            "num_features": len(self.feature_names),
            "output_dim": 1,
            "site_id": int(self.args.site_id),
            "has_target_mask": bool(not np.all(self.target_valid_mask)),
        }
        with open(self.schema_path, "w", encoding="utf-8") as file:
            json.dump(schema, file, indent=2, ensure_ascii=False)

        split_counts = {}
        split_validity = {}
        for flag, (start, end) in self.split_bounds.items():
            temp = PowerForecastDataset(
                values=self.processed_values,
                time_features=self.time_feature_matrix,
                seq_len=self.args.seq_len,
                label_len=self.args.label_len,
                pred_len=self.args.pred_len,
                split_start=start,
                split_end=end,
                target_index=self.target_index,
                site_id=self.args.site_id,
                split_name=flag,
                target_valid_mask=self.target_valid_mask,
            )
            split_counts[flag] = len(temp)
            split_validity[flag] = {
                "points": int(end - start),
                "valid_target_points": int(self.target_valid_mask[start:end].sum()),
                "valid_target_ratio": float(self.target_valid_mask[start:end].mean()),
            }

        summary = {
            "rows": len(self.frame),
            "date_start": str(self.frame[self.args.date_col].iloc[0]),
            "date_end": str(self.frame[self.args.date_col].iloc[-1]),
            "split_bounds": self.split_bounds,
            "sample_counts": split_counts,
            "target_validity": split_validity,
            "preprocessing": self.pipeline.describe(),
            "dataset_metadata": self.dataset_metadata,
        }
        with open(self.summary_path, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, ensure_ascii=False)
