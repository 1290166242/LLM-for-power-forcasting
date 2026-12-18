import numpy as np
import pandas as pd


class MissingValueProcessor:
    def __init__(self, method="none"):
        self.method = str(method).lower()
        self.fill_values = None
        self.fitted = False

    def fit(self, frame):
        frame = frame.copy()
        if self.method == "mean":
            self.fill_values = frame.mean(numeric_only=True)
        else:
            # Median is also used as a safe fallback for ffill/linear edge NaNs.
            self.fill_values = frame.median(numeric_only=True)
        self.fitted = True
        return self

    def transform(self, frame):
        if not self.fitted:
            raise RuntimeError("MissingValueProcessor must be fitted before transform().")
        frame = frame.copy()

        if self.method == "none":
            pass
        elif self.method == "ffill":
            frame = frame.ffill()
        elif self.method == "bfill":
            frame = frame.bfill()
        elif self.method == "linear":
            # Offline interpolation can use future observations. It is available
            # for controlled experiments, but ffill/median are safer defaults for
            # causal forecasting pipelines.
            frame = frame.interpolate(method="linear", limit_direction="both")
        elif self.method in {"mean", "median"}:
            pass
        else:
            raise ValueError(
                f"Unknown missing-value method '{self.method}'. Supported: none, ffill, bfill, linear, mean, median."
            )

        if self.method == "mean":
            frame = frame.fillna(self.fill_values)
        elif self.method != "none":
            frame = frame.fillna(self.fill_values)

        if frame.isna().any().any():
            bad = frame.columns[frame.isna().any()].tolist()
            raise ValueError(
                f"NaN values remain after missing-value method '{self.method}' in columns: {bad}. "
                "Choose a filling strategy or clean the source dataset."
            )
        return frame

    def describe(self):
        return {"method": self.method}
