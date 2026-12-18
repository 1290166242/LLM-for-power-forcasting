"""
True XGBoost baseline for Wind/PV Baseline V2.

This is deliberately NOT an nn.Module. XGBoost should not be forced through
the PyTorch optimizer/backward loop.

Recommended use:
    model = XGBoostForecaster(...)
    model.fit(train_x, train_y, train_mask)
    pred = model.predict(test_x)

Shapes:
    train_x: [N, seq_len, F]
    train_y: [N, pred_len, 1]
    pred:    [N, pred_len, 1]

Implementation:
- one XGBRegressor per forecast horizon (direct multi-step strategy);
- identical flattened history/covariates for every horizon;
- optional sample masking per horizon.
"""

from __future__ import annotations

import numpy as np


class XGBoostForecaster:
    def __init__(
        self,
        pred_len,
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=2021,
        n_jobs=-1,
        tree_method="hist",
    ):
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "XGBoost baseline requires `pip install xgboost`."
            ) from exc

        self.XGBRegressor = XGBRegressor
        self.pred_len = int(pred_len)
        self.params = dict(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            learning_rate=float(learning_rate),
            subsample=float(subsample),
            colsample_bytree=float(colsample_bytree),
            reg_lambda=float(reg_lambda),
            random_state=int(random_state),
            n_jobs=int(n_jobs),
            objective="reg:squarederror",
            tree_method=tree_method,
        )
        self.models = []

    @staticmethod
    def _flatten_x(x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 3:
            raise ValueError(f"x must be [N,T,F], got {x.shape}")
        return x.reshape(x.shape[0], -1)

    def fit(self, x, y, mask=None):
        X = self._flatten_x(x)
        y = np.asarray(y, dtype=np.float32)
        if y.ndim != 3 or y.shape[-1] != 1:
            raise ValueError(f"y must be [N,H,1], got {y.shape}")
        if y.shape[1] != self.pred_len:
            raise ValueError(f"Expected H={self.pred_len}, got {y.shape[1]}")

        if mask is None:
            mask = np.ones_like(y, dtype=bool)
        else:
            mask = np.asarray(mask, dtype=bool)

        self.models = []
        for h in range(self.pred_len):
            valid = mask[:, h, 0] & np.isfinite(y[:, h, 0])
            if valid.sum() == 0:
                raise ValueError(f"No valid training labels at horizon {h + 1}")

            model = self.XGBRegressor(**self.params)
            model.fit(X[valid], y[valid, h, 0])
            self.models.append(model)
        return self

    def predict(self, x):
        if len(self.models) != self.pred_len:
            raise RuntimeError("Call fit() before predict().")
        X = self._flatten_x(x)
        pred = np.stack([m.predict(X) for m in self.models], axis=1)
        return pred[..., None].astype(np.float32)

    def save(self, directory):
        from pathlib import Path
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for h, model in enumerate(self.models, start=1):
            model.save_model(directory / f"horizon_{h:03d}.json")
