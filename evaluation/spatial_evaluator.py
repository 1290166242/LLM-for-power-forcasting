"""Spatial forecasting metrics for the SDWPF joint-turbine task.

Accepted arrays:
    pred, true, mask: [samples, horizon, turbines, 1]
Predictions/targets are assumed to be in standardized target space and are
converted back to kW with target_mean / target_std before metrics are computed.

`MAE`, `MSE`, `RMSE`, `MAPE`, and `WAPE` use the V2 evaluator's conventions
(MAPE and WAPE are ratios, not percentages). The paper-specific normalized
metrics are emitted in percentage units.
"""
from __future__ import annotations

import numpy as np


def _as_3d(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim == 4 and value.shape[-1] == 1:
        value = value[..., 0]
    if value.ndim != 3:
        raise ValueError(
            f"{name} must be [samples,horizon,nodes] or [samples,horizon,nodes,1], "
            f"got {value.shape}"
        )
    return value


def _safe_mean(values, mask):
    count = int(np.count_nonzero(mask))
    if count == 0:
        return float("nan")
    return float(np.sum(np.where(mask, values, 0.0)) / count)


def evaluate_spatial(
    pred,
    true,
    target_mask,
    target_mean: float = 0.0,
    target_std: float = 1.0,
    rated_power_kw=None,
    mape_threshold: float = 1e-5,
    eps: float = 1e-8,
) -> dict:
    pred = _as_3d(pred, "pred") * float(target_std) + float(target_mean)
    true = _as_3d(true, "true") * float(target_std) + float(target_mean)
    mask = _as_3d(target_mask, "target_mask").astype(bool)

    if pred.shape != true.shape or pred.shape != mask.shape:
        raise ValueError(
            f"Shape mismatch: pred={pred.shape}, true={true.shape}, mask={mask.shape}"
        )
    valid = mask & np.isfinite(pred) & np.isfinite(true)
    total = int(valid.size)
    count = int(valid.sum())
    if count == 0:
        raise ValueError("No valid target points remain after applying target_mask.")

    error = pred - true
    abs_error = np.abs(error)
    sq_error = np.square(error)
    mae = _safe_mean(abs_error, valid)
    mse = _safe_mean(sq_error, valid)
    rmse = float(np.sqrt(mse))

    mape_mask = valid & (np.abs(true) > float(mape_threshold))
    mape = (
        float(np.mean(abs_error[mape_mask] / np.abs(true[mape_mask])))
        if mape_mask.any() else float("nan")
    )
    wape_den = float(np.sum(np.where(valid, np.abs(true), 0.0)))
    wape = float(np.sum(np.where(valid, abs_error, 0.0)) / max(wape_den, eps))

    y_valid = true[valid]
    p_valid = pred[valid]
    ss_tot = float(np.sum(np.square(y_valid - y_valid.mean())))
    r2 = (
        float(1.0 - np.sum(np.square(p_valid - y_valid)) / ss_tot)
        if ss_tot > eps else float("nan")
    )

    result = {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE": mape,
        "WAPE": wape,
        "R2": r2,
        "valid_target_points": count,
        "total_target_points": total,
        "valid_target_ratio": float(count / max(total, 1)),
        "metric_scale": "original",
        "MAE_kW": mae,
        "MSE_kW2": mse,
        "RMSE_kW": rmse,
        "MAPE_percent": mape * 100.0 if np.isfinite(mape) else float("nan"),
        "WAPE_percent": wape * 100.0,
    }

    if rated_power_kw is not None:
        n_nodes = pred.shape[-1]
        rated = np.asarray(rated_power_kw, dtype=np.float64)
        if rated.ndim == 0:
            rated = np.full(n_nodes, float(rated), dtype=np.float64)
        if rated.shape != (n_nodes,):
            raise ValueError(
                f"rated_power_kw must be scalar or shape [{n_nodes}], got {rated.shape}"
            )
        if not np.isfinite(rated).all() or np.any(rated <= 0):
            raise ValueError("Rated power values must be finite and positive.")

        nmae_turbines = []
        nrmse_turbines = []
        for node in range(n_nodes):
            node_valid = valid[:, :, node]
            if not node_valid.any():
                continue
            node_err = error[:, :, node][node_valid]
            nmae_turbines.append(
                float(np.mean(np.abs(node_err)) / rated[node] * 100.0)
            )
            nrmse_turbines.append(
                float(np.sqrt(np.mean(np.square(node_err))) / rated[node] * 100.0)
            )

        # At each sample/horizon point, aggregate only observed turbine labels.
        # This avoids interpreting unknown labels as zero generation.
        farm_pred = np.sum(np.where(valid, pred, 0.0), axis=-1)
        farm_true = np.sum(np.where(valid, true, 0.0), axis=-1)
        farm_valid = valid.any(axis=-1)
        farm_capacity = np.sum(
            valid * rated.reshape(1, 1, -1), axis=-1
        )
        farm_err = farm_pred - farm_true
        cap = np.maximum(farm_capacity[farm_valid], eps)
        farm_abs_norm = np.abs(farm_err[farm_valid]) / cap
        farm_sq_norm = np.square(farm_err[farm_valid] / cap)

        nmae_wt = float(np.mean(nmae_turbines)) if nmae_turbines else float("nan")
        nrmse_wt = float(np.mean(nrmse_turbines)) if nrmse_turbines else float("nan")
        nmae_farm = float(np.mean(farm_abs_norm) * 100.0) if cap.size else float("nan")
        nrmse_farm = float(np.sqrt(np.mean(farm_sq_norm)) * 100.0) if cap.size else float("nan")

        result.update({
            "NMAE_wt_percent": nmae_wt,
            "NRMSE_wt_percent": nrmse_wt,
            "NMAE_farm_percent": nmae_farm,
            "NRMSE_farm_percent": nrmse_farm,
            "NMAE_comprehensive_percent": nmae_wt + nmae_farm,
            "NRMSE_comprehensive_percent": nrmse_wt + nrmse_farm,
            "rated_power_kw_per_turbine": rated.tolist(),
        })
    return result


def spatial_horizon_metrics(
    pred,
    true,
    target_mask,
    target_mean: float = 0.0,
    target_std: float = 1.0,
    rated_power_kw=None,
    mape_threshold: float = 1e-5,
):
    pred = _as_3d(pred, "pred")
    true = _as_3d(true, "true")
    mask = _as_3d(target_mask, "target_mask")
    rows = []
    for h in range(pred.shape[1]):
        metrics = evaluate_spatial(
            pred[:, h:h + 1],
            true[:, h:h + 1],
            mask[:, h:h + 1],
            target_mean=target_mean,
            target_std=target_std,
            rated_power_kw=rated_power_kw,
            mape_threshold=mape_threshold,
        )
        row = {
            "horizon_step": h + 1,
            "MAE": metrics["MAE"],
            "MSE": metrics["MSE"],
            "RMSE": metrics["RMSE"],
            "MAPE": metrics["MAPE"],
            "WAPE": metrics["WAPE"],
            "valid_target_points": metrics["valid_target_points"],
            "total_target_points": metrics["total_target_points"],
            "valid_target_ratio": metrics["valid_target_ratio"],
        }
        for key in (
            "NMAE_wt_percent",
            "NRMSE_wt_percent",
            "NMAE_farm_percent",
            "NRMSE_farm_percent",
            "NMAE_comprehensive_percent",
            "NRMSE_comprehensive_percent",
        ):
            if key in metrics:
                row[key] = metrics[key]
        rows.append(row)
    return rows
