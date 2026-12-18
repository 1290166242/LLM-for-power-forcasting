import numpy as np
import torch
from torch.utils.data import Dataset


class JointPowerForecastDataset(Dataset):
    """
    Pooled multi-turbine forecasting windows.

    Each item is built wholly within one turbine's time series. For validation
    and test, historical context may come from the preceding split, but target
    timestamps remain entirely inside the requested split.
    """

    def __init__(self, values, time_features, target_valid_mask, target_index,
                 seq_len, label_len, pred_len, turbine_records, split):
        self.values = np.asarray(values, dtype=np.float32)
        self.time_features = np.asarray(time_features, dtype=np.float32)
        self.target_valid_mask = np.asarray(target_valid_mask, dtype=bool)
        self.target_index = int(target_index)
        self.seq_len = int(seq_len)
        self.label_len = int(label_len)
        self.pred_len = int(pred_len)
        self.split = str(split)

        self.samples = []
        self.records = list(turbine_records)

        for rec_idx, record in enumerate(self.records):
            turbine_start = int(record["start"])
            turbine_end = int(record["end"])
            local_split_start, local_split_end = map(
                int, record["splits"][self.split]
            )
            split_start = turbine_start + local_split_start
            split_end = turbine_start + local_split_end

            # Train targets start only after a full history window.
            # Val/test can use earlier observations as history, while all
            # target timestamps remain inside the current split.
            first_target = split_start + (
                self.seq_len if self.split == "train" else 0
            )
            last_target_exclusive = split_end - self.pred_len + 1

            if first_target >= last_target_exclusive:
                raise ValueError(
                    f"Turbine {record['turbine_id']} has too few rows for "
                    f"split={self.split}, bounds={(split_start, split_end)}."
                )

            for target_start in range(first_target, last_target_exclusive):
                x_start = target_start - self.seq_len
                decoder_start = target_start - self.label_len
                target_end = target_start + self.pred_len

                if x_start < turbine_start or target_end > turbine_end:
                    continue
                if decoder_start < turbine_start:
                    continue

                self.samples.append((rec_idx, target_start))

        if not self.samples:
            raise ValueError(
                f"No joint forecasting windows generated for split={self.split}."
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        record_index, target_start = self.samples[index]
        record = self.records[record_index]
        turbine_id = int(record["turbine_id"])

        x_start = target_start - self.seq_len
        x_end = target_start
        decoder_start = target_start - self.label_len
        target_end = target_start + self.pred_len

        x = self.values[x_start:x_end]
        target = self.values[target_start:target_end, self.target_index:self.target_index + 1]
        target_mask = self.target_valid_mask[target_start:target_end].reshape(-1, 1)

        decoder_context = self.values[decoder_start:target_start]
        past_time = self.time_features[x_start:x_end]
        future_time = self.time_features[decoder_start:target_end]
        past_target = self.values[x_start:x_end, self.target_index:self.target_index + 1]

        return {
            "past_values": torch.from_numpy(x.copy()),
            "past_target": torch.from_numpy(past_target.copy()),
            "target": torch.from_numpy(target.copy()),
            "target_mask": torch.from_numpy(target_mask.copy()),
            "past_time_features": torch.from_numpy(past_time.copy()),
            "future_time_features": torch.from_numpy(future_time.copy()),
            "decoder_context": torch.from_numpy(decoder_context.copy()),
            "target_index": torch.tensor(self.target_index, dtype=torch.long),
            "site_id": torch.tensor(turbine_id, dtype=torch.long),
            "sample_start": torch.tensor(target_start, dtype=torch.long),
        }

    def turbine_sample_counts(self):
        counts = {}
        for record_index, _ in self.samples:
            turbine_id = int(self.records[record_index]["turbine_id"])
            counts[turbine_id] = counts.get(turbine_id, 0) + 1
        return counts
