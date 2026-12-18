import numpy as np
import pandas as pd


class OutlierProcessor:
    """Fit clipping thresholds on training data only; never delete time steps."""

    def __init__(self, method="none", lower_quantile=0.001, upper_quantile=0.999,
                 iqr_factor=3.0, zscore_limit=5.0):
        self.method = str(method).lower()
        self.lower_quantile = float(lower_quantile)
        self.upper_quantile = float(upper_quantile)
        self.iqr_factor = float(iqr_factor)
        self.zscore_limit = float(zscore_limit)
        self.lower = None
        self.upper = None
        self.fitted = False

    def fit(self, frame):
        frame = frame.copy()
        if self.method == "none":
            self.lower = None
            self.upper = None
        elif self.method == "quantile":
            self.lower = frame.quantile(self.lower_quantile)
            self.upper = frame.quantile(self.upper_quantile)
        elif self.method == "iqr":
            q1 = frame.quantile(0.25)
            q3 = frame.quantile(0.75)
            iqr = q3 - q1
            self.lower = q1 - self.iqr_factor * iqr
            self.upper = q3 + self.iqr_factor * iqr
        elif self.method == "zscore":
            mean = frame.mean()
            std = frame.std(ddof=0).replace(0, np.nan)
            self.lower = (mean - self.zscore_limit * std).fillna(-np.inf)
            self.upper = (mean + self.zscore_limit * std).fillna(np.inf)
        else:
            raise ValueError(
                f"Unknown outlier method '{self.method}'. Supported: none, quantile, iqr, zscore."
            )
        self.fitted = True
        return self

    def transform(self, frame):
        if not self.fitted:
            raise RuntimeError("OutlierProcessor must be fitted before transform().")
        if self.method == "none":
            return frame.copy()
        return frame.clip(lower=self.lower, upper=self.upper, axis=1)

    def describe(self):
        return {
            "method": self.method,
            "lower_quantile": self.lower_quantile,
            "upper_quantile": self.upper_quantile,
            "iqr_factor": self.iqr_factor,
            "zscore_limit": self.zscore_limit,
        }
