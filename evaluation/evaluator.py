import csv
import json
import os

import numpy as np

from utils.metrics import metric_dict


def _safe_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _flatten_valid(pred, true, mask):
    pred = np.asarray(pred)
    true = np.asarray(true)
    if mask is None:
        mask = np.ones_like(true, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
    valid = mask & np.isfinite(pred) & np.isfinite(true)
    return pred[valid], true[valid], valid


def _extra_metrics(pred, true, mask=None, capacity=None):
    p, y, valid = _flatten_valid(pred, true, mask)
    total = int(np.asarray(true).size)
    count = int(y.size)

    if count == 0:
        result = {
            "SMAPE": float("nan"),
            "R2": float("nan"),
            "BIAS": float("nan"),
            "MAX_AE": float("nan"),
            "valid_target_points": 0,
            "total_target_points": total,
            "valid_target_ratio": 0.0 if total else float("nan"),
        }
        if capacity is not None:
            result["nMAE"] = float("nan")
            result["nRMSE"] = float("nan")
        return result

    error = p - y
    abs_error = np.abs(error)
    denom = np.abs(p) + np.abs(y)
    smape_valid = denom > 1e-12
    smape = (
        np.mean(2.0 * abs_error[smape_valid] / denom[smape_valid])
        if np.any(smape_valid)
        else float("nan")
    )

    ss_res = float(np.sum(error ** 2))
    centered = y - np.mean(y)
    ss_tot = float(np.sum(centered ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")

    result = {
        "SMAPE": float(smape),
        "R2": float(r2),
        "BIAS": float(np.mean(error)),
        "MAX_AE": float(np.max(abs_error)),
        "valid_target_points": count,
        "total_target_points": total,
        "valid_target_ratio": float(count / total) if total else float("nan"),
    }

    if capacity is not None and float(capacity) > 0:
        mae = float(np.mean(abs_error))
        rmse = float(np.sqrt(np.mean(error ** 2)))
        result["nMAE"] = mae / float(capacity)
        result["nRMSE"] = rmse / float(capacity)

    return result


class ForecastEvaluator:
    """Centralized point/horizon evaluation for forecasting experiments."""

    CORE_METRICS = ("MAE", "MSE", "RMSE", "MAPE", "WAPE")

    def __init__(self, metrics_dir, mape_threshold=1e-5, capacity=None):
        self.metrics_dir = os.path.abspath(metrics_dir)
        os.makedirs(self.metrics_dir, exist_ok=True)
        self.mape_threshold = float(mape_threshold)
        self.capacity = capacity

    def evaluate(self, pred, true, valid_mask=None):
        result = metric_dict(
            pred,
            true,
            mape_threshold=self.mape_threshold,
            valid_mask=valid_mask,
        )
        result.update(
            _extra_metrics(
                pred,
                true,
                mask=valid_mask,
                capacity=self.capacity,
            )
        )
        return result

    def horizon_metrics(self, pred, true, valid_mask=None):
        pred = np.asarray(pred)
        true = np.asarray(true)
        if pred.ndim < 2 or true.ndim < 2:
            raise ValueError("Horizon metrics require [N, H, ...] arrays.")
        if pred.shape != true.shape:
            raise ValueError(f"pred/true shape mismatch: {pred.shape} != {true.shape}")

        if valid_mask is None:
            valid_mask = np.ones_like(true, dtype=bool)
        else:
            valid_mask = np.asarray(valid_mask, dtype=bool)

        rows = []
        for horizon in range(pred.shape[1]):
            item = self.evaluate(
                pred[:, horizon:horizon + 1, ...],
                true[:, horizon:horizon + 1, ...],
                valid_mask[:, horizon:horizon + 1, ...],
            )
            row = {"horizon": horizon + 1, **item}
            rows.append(row)
        return rows

    def save(self, overall, horizon_rows, filename="test_metrics.json"):
        with open(
            os.path.join(self.metrics_dir, filename),
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(overall, file, indent=2, ensure_ascii=False, allow_nan=True)

        horizon_json = os.path.join(self.metrics_dir, "horizon_metrics.json")
        with open(horizon_json, "w", encoding="utf-8") as file:
            json.dump(horizon_rows, file, indent=2, ensure_ascii=False, allow_nan=True)

        horizon_csv = os.path.join(self.metrics_dir, "horizon_metrics.csv")
        if horizon_rows:
            preferred = [
                "horizon",
                "MAE", "MSE", "RMSE", "MAPE", "WAPE",
                "SMAPE", "R2", "BIAS", "MAX_AE",
                "nMAE", "nRMSE",
                "valid_target_points", "total_target_points", "valid_target_ratio",
            ]
            keys = []
            for key in preferred:
                if any(key in row for row in horizon_rows):
                    keys.append(key)
            for row in horizon_rows:
                for key in row:
                    if key not in keys:
                        keys.append(key)

            with open(horizon_csv, "w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(file, fieldnames=keys)
                writer.writeheader()
                writer.writerows(horizon_rows)

        return {
            "overall_json": os.path.join(self.metrics_dir, filename),
            "horizon_json": horizon_json,
            "horizon_csv": horizon_csv,
        }
