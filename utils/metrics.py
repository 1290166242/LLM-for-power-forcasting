import numpy as np


def RSE(pred, true):
    denom = np.sqrt(np.sum((true - true.mean()) ** 2))
    if denom < 1e-12:
        return np.nan
    return np.sqrt(np.sum((true - pred) ** 2)) / denom


def CORR(pred, true):
    pred_mean = pred.mean(0)
    true_mean = true.mean(0)
    u = ((true - true_mean) * (pred - pred_mean)).sum(0)
    d = np.sqrt(
        ((true - true_mean) ** 2).sum(0) * ((pred - pred_mean) ** 2).sum(0)
    )
    return np.nanmean(u / (d + 1e-12))


def MAE(pred, true):
    return np.mean(np.abs(pred - true))


def MSE(pred, true):
    return np.mean((pred - true) ** 2)


def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))


def MAPE(pred, true, threshold=1e-5):
    mask = np.abs(true) > threshold
    if not np.any(mask):
        return np.nan
    return np.mean(np.abs((pred[mask] - true[mask]) / true[mask]))


def WAPE(pred, true, eps=1e-12):
    denom = np.sum(np.abs(true))
    if denom <= eps:
        return np.nan
    return np.sum(np.abs(pred - true)) / denom


def MSPE(pred, true, threshold=1e-5):
    mask = np.abs(true) > threshold
    if not np.any(mask):
        return np.nan
    return np.mean(np.square((pred[mask] - true[mask]) / true[mask]))


def _masked_flatten(pred, true, valid_mask):
    pred = np.asarray(pred)
    true = np.asarray(true)
    mask = np.asarray(valid_mask, dtype=bool)
    if mask.shape != true.shape:
        try:
            mask = np.broadcast_to(mask, true.shape)
        except ValueError as exc:
            raise ValueError(
                f"valid_mask shape {mask.shape} cannot broadcast to true shape {true.shape}."
            ) from exc

    finite = np.isfinite(pred) & np.isfinite(true)
    mask = mask & finite
    return pred[mask], true[mask], mask


def metric(pred, true, mape_threshold=1e-5, valid_mask=None):
    if valid_mask is not None:
        pred, true, _ = _masked_flatten(pred, true, valid_mask)
        if pred.size == 0:
            return (np.nan,) * 7

    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true, threshold=mape_threshold)
    mspe = MSPE(pred, true, threshold=mape_threshold)
    rse = RSE(pred, true)
    corr = CORR(pred, true)
    return mae, mse, rmse, mape, mspe, rse, corr


def metric_dict(pred, true, mape_threshold=1e-5, valid_mask=None):
    if valid_mask is not None:
        filtered_pred, filtered_true, resolved_mask = _masked_flatten(
            pred, true, valid_mask
        )
        total_points = int(np.asarray(true).size)
        valid_points = int(resolved_mask.sum())
        valid_ratio = valid_points / total_points if total_points else np.nan
    else:
        filtered_pred = pred
        filtered_true = true
        total_points = int(np.asarray(true).size)
        valid_points = total_points
        valid_ratio = 1.0

    if np.asarray(filtered_pred).size == 0:
        mae = mse = rmse = mape = mspe = rse = corr = wape = np.nan
    else:
        mae, mse, rmse, mape, mspe, rse, corr = metric(
            filtered_pred,
            filtered_true,
            mape_threshold=mape_threshold,
            valid_mask=None,
        )
        wape = WAPE(filtered_pred, filtered_true)

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "MAPE": float(mape),
        "WAPE": float(wape),
        "MSPE": float(mspe),
        "RSE": float(rse),
        "CORR": float(corr),
        "valid_target_points": valid_points,
        "total_target_points": total_points,
        "valid_target_ratio": float(valid_ratio),
    }
