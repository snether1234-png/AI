from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    error = y_true - y_pred
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))

    non_zero_mask = np.abs(y_true) > 1e-12
    if non_zero_mask.any():
        mape = float(np.mean(np.abs(error[non_zero_mask] / y_true[non_zero_mask])) * 100)
    else:
        mape = float("nan")

    direction_accuracy = float(np.mean(np.sign(y_true) == np.sign(y_pred)))

    total_sum = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if total_sum > 0:
        r2 = float(1 - np.sum(error**2) / total_sum)
    else:
        r2 = float("nan")

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "Direction Accuracy": direction_accuracy,
        "R2": r2,
    }
