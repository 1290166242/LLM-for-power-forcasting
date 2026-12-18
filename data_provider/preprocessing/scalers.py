import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


class IdentityScaler:
    def fit(self, values):
        return self

    def transform(self, values):
        return np.asarray(values, dtype=np.float64)

    def inverse_transform(self, values):
        return np.asarray(values, dtype=np.float64)


class CapacityScaler:
    def __init__(self, capacity):
        if capacity is None or float(capacity) <= 0:
            raise ValueError("CapacityScaler requires --target_capacity > 0.")
        self.capacity = float(capacity)

    def fit(self, values):
        return self

    def transform(self, values):
        return np.asarray(values, dtype=np.float64) / self.capacity

    def inverse_transform(self, values):
        return np.asarray(values, dtype=np.float64) * self.capacity


def build_scaler(name, capacity=None):
    name = str(name).lower()
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    if name == "robust":
        return RobustScaler()
    if name in {"none", "identity"}:
        return IdentityScaler()
    if name == "capacity":
        return CapacityScaler(capacity)
    raise ValueError(
        f"Unknown scaler '{name}'. Supported: standard, minmax, robust, none, capacity(target only)."
    )


class TargetAwareScaler:
    """
    Scale non-target input columns and the target column separately while
    preserving the original feature order. This is useful for power forecasting:
    target power can later use capacity normalization while weather variables keep
    another scaler.
    """

    def __init__(self, feature_names, target_name, input_scaler="standard",
                 target_scaler="standard", target_capacity=None):
        self.feature_names = list(feature_names)
        self.target_name = target_name
        if target_name not in self.feature_names:
            raise ValueError(
                f"Target '{target_name}' must be included in feature_names for Step 2 legacy-model compatibility."
            )
        self.target_index = self.feature_names.index(target_name)
        self.non_target_names = [name for name in self.feature_names if name != target_name]
        self.input_scaler_name = input_scaler
        self.target_scaler_name = target_scaler
        self.target_capacity = target_capacity
        if str(input_scaler).lower() == "capacity":
            raise ValueError("capacity scaling is only supported for the target column.")
        self.input_scaler = build_scaler(input_scaler)
        self.target_scaler = build_scaler(target_scaler, capacity=target_capacity)
        self.fitted = False

    def fit(self, frame, target_valid_mask=None):
        frame = self._validate_frame(frame)
        if self.non_target_names:
            self.input_scaler.fit(frame[self.non_target_names].to_numpy(dtype=np.float64))

        target_values = frame[[self.target_name]].to_numpy(dtype=np.float64)
        if target_valid_mask is not None:
            mask = np.asarray(target_valid_mask, dtype=bool).reshape(-1)
            if len(mask) != len(frame):
                raise ValueError("target_valid_mask length must match scaler fit frame.")
            target_values = target_values[mask]
            if len(target_values) == 0:
                raise ValueError("No valid target samples are available to fit the target scaler.")

        self.target_scaler.fit(target_values)
        self.fitted = True
        return self

    def transform(self, frame):
        if not self.fitted:
            raise RuntimeError("TargetAwareScaler must be fitted before transform().")
        frame = self._validate_frame(frame)
        output = np.empty((len(frame), len(self.feature_names)), dtype=np.float32)

        if self.non_target_names:
            scaled_non_target = self.input_scaler.transform(
                frame[self.non_target_names].to_numpy(dtype=np.float64)
            )
            for local_idx, name in enumerate(self.non_target_names):
                output[:, self.feature_names.index(name)] = scaled_non_target[:, local_idx]

        scaled_target = self.target_scaler.transform(
            frame[[self.target_name]].to_numpy(dtype=np.float64)
        ).reshape(-1)
        output[:, self.target_index] = scaled_target
        return output

    def inverse_target(self, values):
        if not self.fitted:
            raise RuntimeError("TargetAwareScaler must be fitted before inverse_target().")
        array = np.asarray(values, dtype=np.float64)
        original_shape = array.shape
        restored = self.target_scaler.inverse_transform(array.reshape(-1, 1))
        return restored.reshape(original_shape).astype(np.float32)

    def _validate_frame(self, frame):
        if not isinstance(frame, pd.DataFrame):
            frame = pd.DataFrame(frame, columns=self.feature_names)
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise KeyError(f"Missing feature columns for scaler: {missing}")
        return frame[self.feature_names]

    def describe(self):
        return {
            "feature_names": self.feature_names,
            "target_name": self.target_name,
            "target_index": self.target_index,
            "input_scaler": self.input_scaler_name,
            "target_scaler": self.target_scaler_name,
            "target_capacity": self.target_capacity,
        }
