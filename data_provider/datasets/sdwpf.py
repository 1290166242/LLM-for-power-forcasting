import os
import warnings

import numpy as np
import pandas as pd


class SDWPFDatasetAdapter:
    """
    Adapter for the SDWPF / Baidu KDD Cup 2022 Longyuan wind-power dataset.

    This Step-2 adapter intentionally exposes ONE turbine as a standard
    multivariate-input -> single-target forecasting series. Multi-turbine joint
    modeling is reserved for the later spatial/multi-site extension.

    Expected raw columns from the paper:
        TurbID, Day, Tmstamp, Wspd, Wdir, Etmp, Itmp, Ndir,
        Pab1, Pab2, Pab3, Prtv, Patv

    The adapter also builds a target-validity mask following the caveats stated
    in the dataset paper. Invalid target positions are excluded from training
    loss and evaluation metrics by the V2 trainer, while numeric values are kept
    available for historical context after the shared preprocessing pipeline.
    """

    name = "sdwpf"

    RAW_ID_COLUMNS = ["TurbID", "Day", "Tmstamp"]
    PHYSICAL_COLUMNS = [
        "Wspd", "Wdir", "Etmp", "Itmp", "Ndir",
        "Pab1", "Pab2", "Pab3", "Prtv", "Patv",
    ]
    REQUIRED_VALIDITY_COLUMNS = [
        "Wspd", "Wdir", "Ndir", "Pab1", "Pab2", "Pab3", "Patv"
    ]

    def __init__(self, args):
        self.args = args

    def load(self):
        path = os.path.join(self.args.root_path, self.args.data_path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"SDWPF dataset not found: {path}")

        if bool(getattr(self.args, "sdwpf_joint_training", False)):
            return self._load_all_turbines_joint(path)

        turbine_id = int(self.args.sdwpf_turbine_id)
        frame = self._read_one_turbine(path, turbine_id)
        frame = self._normalize_columns(frame)
        self._validate_raw_schema(frame)

        frame = self._construct_relative_timestamp(frame)
        frame = self._sort_and_deduplicate(frame)

        target_valid_mask = self._build_target_validity_mask(frame)
        frame, target_valid_mask = self._maybe_reindex_grid(
            frame, target_valid_mask
        )

        input_features = self._resolve_input_features(frame)
        target = self.args.target
        if target not in input_features:
            if self.args.include_target_history:
                input_features.append(target)
            else:
                raise ValueError(
                    f"Step 2 requires target '{target}' in historical inputs for legacy channel-wise models. "
                    "Set --include_target_history true or add the target to --input_features."
                )

        non_numeric = [
            name for name in input_features
            if not pd.api.types.is_numeric_dtype(frame[name])
        ]
        if non_numeric:
            raise TypeError(f"SDWPF numeric pipeline received non-numeric features: {non_numeric}")

        split_bounds = self._build_day_aligned_split_bounds(frame)
        metadata = self._build_metadata(frame, target_valid_mask, split_bounds)

        extra = {
            "target_valid_mask": target_valid_mask.astype(bool),
            "split_bounds": split_bounds,
            "dataset_metadata": metadata,
        }
        return frame.reset_index(drop=True), input_features, extra

    def _load_all_turbines_joint(self, path):
        """Load and canonicalize every available SDWPF turbine independently."""
        raw = self._read_all_turbines(path)
        raw = self._normalize_columns(raw)
        self._validate_raw_schema(raw)

        input_features = self._resolve_input_features(raw)
        if self.args.target not in input_features:
            if self.args.include_target_history:
                input_features.append(self.args.target)
            else:
                raise ValueError(
                    f"Target '{self.args.target}' must be included in historical inputs."
                )

        turbine_ids = sorted(pd.to_numeric(raw["TurbID"], errors="coerce").dropna().astype(int).unique().tolist())
        expected_count = int(getattr(self.args, "sdwpf_joint_num_turbines", 134))
        if len(turbine_ids) != expected_count:
            warnings.warn(
                f"Joint SDWPF mode found {len(turbine_ids)} turbine IDs, "
                f"expected {expected_count}. Found IDs: {turbine_ids}",
                RuntimeWarning,
            )

        frames = []
        masks = []
        turbine_ranges = []
        offset = 0

        for turbine_id in turbine_ids:
            part = raw.loc[raw["TurbID"].astype(int) == turbine_id].copy()
            part = self._construct_relative_timestamp(part)
            part = self._sort_and_deduplicate(part)

            valid = self._build_target_validity_mask(part)
            part, valid = self._maybe_reindex_grid(part, valid)

            missing_features = [c for c in input_features if c not in part.columns]
            if missing_features:
                raise KeyError(f"Turbine {turbine_id} missing features: {missing_features}")
            non_numeric = [
                name for name in input_features
                if not pd.api.types.is_numeric_dtype(part[name])
            ]
            if non_numeric:
                raise TypeError(
                    f"Turbine {turbine_id} has non-numeric features: {non_numeric}"
                )

            local_splits = self._build_day_aligned_split_bounds(part)
            if local_splits is None:
                raise RuntimeError("Joint SDWPF mode requires day-aligned splitting.")

            length = len(part)
            turbine_ranges.append({
                "turbine_id": int(turbine_id),
                "start": int(offset),
                "end": int(offset + length),
                "splits": {
                    name: [int(bounds[0]), int(bounds[1])]
                    for name, bounds in local_splits.items()
                },
                "split_days": self._split_day_summary(part),
            })
            frames.append(part.reset_index(drop=True))
            masks.append(np.asarray(valid, dtype=bool))
            offset += length

        if not frames:
            raise ValueError("No SDWPF turbine records were loaded.")

        combined = pd.concat(frames, ignore_index=True)
        combined_mask = np.concatenate(masks).astype(bool)

        metadata = {
            "dataset": "SDWPF",
            "mode": "multi_turbine_joint",
            "turbine_ids": [int(x) for x in turbine_ids],
            "num_turbines": len(turbine_ids),
            "rows_after_adapter": int(len(combined)),
            "target": self.args.target,
            "split_by_day": True,
            "turbine_ranges": turbine_ranges,
            "valid_target_points": int(combined_mask.sum()),
            "invalid_target_points": int((~combined_mask).sum()),
            "valid_target_ratio": float(combined_mask.mean()),
            "note": (
                "Each turbine is split chronologically on its own Day axis. "
                "Windows are constructed per turbine and never cross turbine boundaries."
            ),
        }

        extra = {
            "target_valid_mask": combined_mask,
            "joint_turbine_ranges": turbine_ranges,
            "dataset_metadata": metadata,
        }
        return combined.reset_index(drop=True), input_features, extra

    def _read_all_turbines(self, path):
        header = pd.read_csv(path, nrows=0)
        normalized = {str(c).strip(): c for c in header.columns}

        requested_features = self._requested_feature_names_without_frame()
        needed = set(self.RAW_ID_COLUMNS)
        needed.update(self.REQUIRED_VALIDITY_COLUMNS)
        needed.update(requested_features)
        needed.add(self.args.target)
        if self.args.sdwpf_clip_negative_power:
            needed.add("Prtv")

        missing = [name for name in needed if name not in normalized]
        if missing:
            raise KeyError(
                f"SDWPF file is missing required columns: {missing}. "
                f"Available columns: {list(normalized.keys())}"
            )

        original_needed = {normalized[name] for name in needed}
        chunksize = max(1, int(self.args.sdwpf_chunk_size))
        chunks = []
        for chunk in pd.read_csv(
            path,
            usecols=lambda c: c in original_needed,
            chunksize=chunksize,
            low_memory=False,
        ):
            chunk = self._normalize_columns(chunk)
            chunks.append(chunk)

        if not chunks:
            raise ValueError("SDWPF CSV contains no data rows.")
        return pd.concat(chunks, ignore_index=True)

    def _split_day_summary(self, frame):
        days = np.sort(pd.to_numeric(frame["Day"], errors="coerce").dropna().astype(int).unique())
        n = len(days)
        train_n = max(1, int(n * self.args.train_ratio))
        val_n = max(1, int(n * self.args.val_ratio))
        if train_n + val_n >= n:
            val_n = max(1, n - train_n - 1)
        return {
            "num_days": int(n),
            "train_days": [int(days[0]), int(days[train_n - 1])],
            "val_days": [int(days[train_n]), int(days[train_n + val_n - 1])],
            "test_days": [int(days[train_n + val_n]), int(days[-1])],
        }

        path = os.path.join(self.args.root_path, self.args.data_path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"SDWPF dataset not found: {path}")

        turbine_id = int(self.args.sdwpf_turbine_id)
        frame = self._read_one_turbine(path, turbine_id)
        frame = self._normalize_columns(frame)
        self._validate_raw_schema(frame)

        frame = self._construct_relative_timestamp(frame)
        frame = self._sort_and_deduplicate(frame)

        target_valid_mask = self._build_target_validity_mask(frame)
        frame, target_valid_mask = self._maybe_reindex_grid(
            frame, target_valid_mask
        )

        input_features = self._resolve_input_features(frame)
        target = self.args.target
        if target not in input_features:
            if self.args.include_target_history:
                input_features.append(target)
            else:
                raise ValueError(
                    f"Step 2 requires target '{target}' in historical inputs for legacy channel-wise models. "
                    "Set --include_target_history true or add the target to --input_features."
                )

        non_numeric = [
            name for name in input_features
            if not pd.api.types.is_numeric_dtype(frame[name])
        ]
        if non_numeric:
            raise TypeError(f"SDWPF numeric pipeline received non-numeric features: {non_numeric}")

        split_bounds = self._build_day_aligned_split_bounds(frame)
        metadata = self._build_metadata(frame, target_valid_mask, split_bounds)

        extra = {
            "target_valid_mask": target_valid_mask.astype(bool),
            "split_bounds": split_bounds,
            "dataset_metadata": metadata,
        }
        return frame.reset_index(drop=True), input_features, extra

    def _read_one_turbine(self, path, turbine_id):
        # Read header first so the adapter can tolerate incidental whitespace in
        # column names and avoid loading irrelevant columns into memory.
        header = pd.read_csv(path, nrows=0)
        normalized = {str(c).strip(): c for c in header.columns}

        requested_features = self._requested_feature_names_without_frame()
        needed = set(self.RAW_ID_COLUMNS)
        needed.update(self.REQUIRED_VALIDITY_COLUMNS)
        needed.update(requested_features)
        needed.add(self.args.target)
        if self.args.sdwpf_clip_negative_power:
            needed.add("Prtv")

        missing = [name for name in needed if name not in normalized]
        if missing:
            raise KeyError(
                f"SDWPF file is missing required columns: {missing}. "
                f"Available columns: {list(normalized.keys())}"
            )

        original_needed = {normalized[name] for name in needed}
        chunksize = max(1, int(self.args.sdwpf_chunk_size))
        selected = []

        for chunk in pd.read_csv(
            path,
            usecols=lambda c: c in original_needed,
            chunksize=chunksize,
            low_memory=False,
        ):
            chunk = self._normalize_columns(chunk)
            if "TurbID" not in chunk.columns:
                raise KeyError("Column 'TurbID' is required for SDWPF single-turbine mode.")
            part = chunk.loc[chunk["TurbID"] == turbine_id].copy()
            if len(part):
                selected.append(part)

        if not selected:
            raise ValueError(f"No records found for TurbID={turbine_id}.")

        frame = pd.concat(selected, axis=0, ignore_index=True)
        return frame

    @staticmethod
    def _normalize_columns(frame):
        frame = frame.copy()
        frame.columns = [str(c).strip() for c in frame.columns]
        return frame

    def _validate_raw_schema(self, frame):
        required = set(self.RAW_ID_COLUMNS + self.REQUIRED_VALIDITY_COLUMNS)
        required.add(self.args.target)
        missing = sorted(required - set(frame.columns))
        if missing:
            raise KeyError(f"SDWPF adapter missing required raw columns: {missing}")

        if str(self.args.target) != "Patv":
            warnings.warn(
                "The SDWPF paper defines Patv as the active-power target. "
                f"Current --target is '{self.args.target}'.",
                RuntimeWarning,
            )

    def _construct_relative_timestamp(self, frame):
        frame = frame.copy()
        day = pd.to_numeric(frame["Day"], errors="coerce")
        if day.isna().any():
            raise ValueError("SDWPF column 'Day' contains non-numeric values.")

        # The released schema provides Day + Tmstamp rather than a calendar date.
        # We therefore build a monotonic RELATIVE datetime from a configurable
        # synthetic origin. Hour/minute alignment is real; calendar identity is not.
        time_delta = pd.to_timedelta(frame["Tmstamp"].astype(str) + ":00")
        origin = pd.Timestamp(self.args.sdwpf_synthetic_start_date)
        frame[self.args.date_col] = (
            origin
            + pd.to_timedelta(day.astype(int) - 1, unit="D")
            + time_delta
        )
        return frame

    def _sort_and_deduplicate(self, frame):
        frame = frame.sort_values(self.args.date_col, kind="stable").reset_index(drop=True)
        duplicate_mask = frame.duplicated(subset=[self.args.date_col], keep="first")
        duplicate_count = int(duplicate_mask.sum())
        if duplicate_count:
            warnings.warn(
                f"SDWPF TurbID={int(frame['TurbID'].iloc[0])} contains {duplicate_count} duplicate timestamps; "
                "keeping the first occurrence.",
                RuntimeWarning,
            )
            frame = frame.loc[~duplicate_mask].reset_index(drop=True)
        return frame

    def _build_target_validity_mask(self, frame):
        target = pd.to_numeric(frame["Patv"], errors="coerce")
        wspd = pd.to_numeric(frame["Wspd"], errors="coerce")
        wdir = pd.to_numeric(frame["Wdir"], errors="coerce")
        ndir = pd.to_numeric(frame["Ndir"], errors="coerce")
        pab1 = pd.to_numeric(frame["Pab1"], errors="coerce")
        pab2 = pd.to_numeric(frame["Pab2"], errors="coerce")
        pab3 = pd.to_numeric(frame["Pab3"], errors="coerce")

        # Paper caveat: negative active/reactive power values are treated as zero.
        if self.args.sdwpf_clip_negative_power:
            frame.loc[target < 0, "Patv"] = 0.0
            if "Prtv" in frame.columns:
                prtv = pd.to_numeric(frame["Prtv"], errors="coerce")
                frame.loc[prtv < 0, "Prtv"] = 0.0
            target = pd.to_numeric(frame["Patv"], errors="coerce")

        valid = target.notna()

        if self.args.sdwpf_use_paper_validity_mask:
            # Unknown-value conditions stated in the paper.
            unknown = ((target <= 0) & (wspd > 2.5)) | (pab1 > 89) | (pab2 > 89) | (pab3 > 89)

            # Abnormal-value conditions stated in the paper.
            abnormal = (ndir > 720) | (ndir < -720) | (wdir > 180) | (wdir < -180)

            required_observed = pd.concat(
                [target, wspd, wdir, ndir, pab1, pab2, pab3], axis=1
            ).notna().all(axis=1)
            valid = valid & required_observed & (~unknown) & (~abnormal)

        return valid.to_numpy(dtype=bool)

    def _maybe_reindex_grid(self, frame, target_valid_mask):
        if not self.args.sdwpf_reindex_grid:
            return frame.reset_index(drop=True), np.asarray(target_valid_mask, dtype=bool)

        freq = f"{int(self.args.sdwpf_interval_minutes)}min"
        indexed = frame.copy()
        indexed["__target_valid__"] = np.asarray(target_valid_mask, dtype=bool)
        indexed = indexed.set_index(self.args.date_col)

        full_index = pd.date_range(indexed.index.min(), indexed.index.max(), freq=freq)
        missing_rows = int(len(full_index) - len(indexed))
        indexed = indexed.reindex(full_index)
        indexed.index.name = self.args.date_col

        indexed["__target_valid__"] = indexed["__target_valid__"].fillna(False).astype(bool)

        # Reconstruct identifiers for any inserted grid rows.
        origin = pd.Timestamp(self.args.sdwpf_synthetic_start_date)
        elapsed = indexed.index - origin
        indexed["Day"] = (elapsed.days + 1).astype(int)
        indexed["Tmstamp"] = [f"{ts.hour}:{ts.minute:02d}" for ts in indexed.index]
        indexed["TurbID"] = int(frame["TurbID"].iloc[0])

        valid = indexed.pop("__target_valid__").to_numpy(dtype=bool)
        frame = indexed.reset_index()

        if missing_rows > 0:
            print(f"SDWPF grid reindex inserted {missing_rows} missing 10-minute rows.")
        return frame, valid

    def _resolve_input_features(self, frame):
        value = str(self.args.input_features).strip()
        if value.lower() == "all":
            return [name for name in self.PHYSICAL_COLUMNS if name in frame.columns]

        names = [item.strip() for item in value.split(",") if item.strip()]
        if not names:
            raise ValueError("--input_features cannot be empty.")

        forbidden = [name for name in names if name in self.RAW_ID_COLUMNS or name == self.args.date_col]
        if forbidden:
            raise ValueError(
                f"Identifier/time columns must not be used as numeric SDWPF inputs: {forbidden}"
            )
        missing = [name for name in names if name not in frame.columns]
        if missing:
            raise KeyError(f"input_features not found in SDWPF file: {missing}")
        return names

    def _requested_feature_names_without_frame(self):
        value = str(self.args.input_features).strip()
        if value.lower() == "all":
            return list(self.PHYSICAL_COLUMNS)
        return [item.strip() for item in value.split(",") if item.strip()]

    def _build_day_aligned_split_bounds(self, frame):
        if not self.args.sdwpf_split_by_day:
            return None

        days = np.sort(pd.to_numeric(frame["Day"], errors="coerce").dropna().astype(int).unique())
        if len(days) < 3:
            raise ValueError("SDWPF day-aligned split requires at least 3 unique days.")

        train_days = int(len(days) * self.args.train_ratio)
        val_days = int(len(days) * self.args.val_ratio)
        train_days = max(1, train_days)
        val_days = max(1, val_days)
        if train_days + val_days >= len(days):
            val_days = max(1, len(days) - train_days - 1)

        train_last_day = int(days[train_days - 1])
        val_last_day = int(days[train_days + val_days - 1])

        day_array = pd.to_numeric(frame["Day"], errors="coerce").to_numpy()
        train_end = int(np.searchsorted(day_array, train_last_day + 1, side="left"))
        val_end = int(np.searchsorted(day_array, val_last_day + 1, side="left"))

        return {
            "train": [0, train_end],
            "val": [train_end, val_end],
            "test": [val_end, len(frame)],
        }

    def _build_metadata(self, frame, valid_mask, split_bounds):
        unique_days = int(pd.to_numeric(frame["Day"], errors="coerce").nunique())
        return {
            "dataset": "SDWPF",
            "mode": "single_turbine",
            "turbine_id": int(self.args.sdwpf_turbine_id),
            "rows_after_adapter": int(len(frame)),
            "unique_days": unique_days,
            "interval_minutes": int(self.args.sdwpf_interval_minutes),
            "target": self.args.target,
            "paper_validity_mask": bool(self.args.sdwpf_use_paper_validity_mask),
            "valid_target_points": int(np.asarray(valid_mask, dtype=bool).sum()),
            "invalid_target_points": int((~np.asarray(valid_mask, dtype=bool)).sum()),
            "valid_target_ratio": float(np.asarray(valid_mask, dtype=bool).mean()),
            "split_by_day": bool(self.args.sdwpf_split_by_day),
            "split_bounds": split_bounds,
            "synthetic_time_origin": str(self.args.sdwpf_synthetic_start_date),
            "note": (
                "Tmstamp/Day provide relative time only. A synthetic date origin is used to satisfy "
                "the common timestamp interface; do not interpret its calendar date as real-world metadata."
            ),
        }
