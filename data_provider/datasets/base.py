import numpy as np
from torch.utils.data import Dataset


class PowerForecastDataset(Dataset):
    """
    Unified Step-2 sample protocol.

    All V2 datasets return the same dictionary keys regardless of their raw
    storage format. The forecasting target is always one-dimensional, while the
    historical input may contain any number of covariates.
    """

    def __init__(self, values, time_features, seq_len, label_len, pred_len,
                 split_start, split_end, target_index, site_id=0,
                 split_name="train", target_valid_mask=None):
        self.values = np.asarray(values, dtype=np.float32)
        self.time_features = np.asarray(time_features, dtype=np.float32)
        self.seq_len = int(seq_len)
        self.label_len = int(label_len)
        self.pred_len = int(pred_len)
        self.split_start = int(split_start)
        self.split_end = int(split_end)
        self.target_index = int(target_index)
        self.site_id = int(site_id)
        self.split_name = split_name

        if self.values.ndim != 2:
            raise ValueError(f"values must be [time, feature], got {self.values.shape}")
        if self.time_features.ndim != 2:
            raise ValueError(
                f"time_features must be [time, time_feature], got {self.time_features.shape}"
            )
        if len(self.values) != len(self.time_features):
            raise ValueError("values and time_features must have the same time length.")
        if not (0 <= self.target_index < self.values.shape[1]):
            raise IndexError("target_index is out of range.")
        if self.label_len > self.seq_len:
            raise ValueError("label_len must be <= seq_len.")

        if target_valid_mask is None:
            self.target_valid_mask = np.ones(len(self.values), dtype=bool)
        else:
            self.target_valid_mask = np.asarray(target_valid_mask, dtype=bool).reshape(-1)
            if len(self.target_valid_mask) != len(self.values):
                raise ValueError(
                    "target_valid_mask must have the same time length as values."
                )

        # Forecast targets must live completely inside the requested split, while
        # historical context may come from the immediately preceding split.
        start_min = max(0, self.split_start - self.seq_len)
        start_max = self.split_end - self.seq_len - self.pred_len
        if start_max < start_min:
            self.sample_starts = np.empty((0,), dtype=np.int64)
        else:
            self.sample_starts = np.arange(start_min, start_max + 1, dtype=np.int64)

        if len(self.sample_starts):
            pred_starts = self.sample_starts + self.seq_len
            self.sample_starts = self.sample_starts[pred_starts >= self.split_start]

    def __getitem__(self, index):
        s_begin = int(self.sample_starts[index])
        s_end = s_begin + self.seq_len
        y_end = s_end + self.pred_len
        context_begin = s_end - self.label_len

        past_values = self.values[s_begin:s_end]
        target = self.values[s_end:y_end, self.target_index:self.target_index + 1]
        past_target = self.values[s_begin:s_end, self.target_index:self.target_index + 1]
        decoder_context = self.values[context_begin:s_end]

        target_mask = self.target_valid_mask[s_end:y_end, None]
        past_target_mask = self.target_valid_mask[s_begin:s_end, None]

        past_time_features = self.time_features[s_begin:s_end]
        future_time_features = self.time_features[context_begin:y_end]

        # Reserved tensors keep the protocol extensible for NWP/static/spatial
        # features without changing the trainer again later.
        future_known_covariates = np.empty((self.pred_len, 0), dtype=np.float32)
        static_features = np.empty((0,), dtype=np.float32)

        return {
            "past_values": past_values,
            "past_target": past_target,
            "past_target_mask": past_target_mask,
            "target": target,
            "target_mask": target_mask,
            "past_time_features": past_time_features,
            "future_time_features": future_time_features,
            "decoder_context": decoder_context,
            "future_known_covariates": future_known_covariates,
            "static_features": static_features,
            "target_index": np.int64(self.target_index),
            "site_id": np.int64(self.site_id),
            "sample_start": np.int64(s_begin),
        }

    def __len__(self):
        return int(len(self.sample_starts))
