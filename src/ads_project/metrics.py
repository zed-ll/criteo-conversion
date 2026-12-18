"""模型概率指标与校准指标。

所有概率指标都在真实原始分布上计算。不要对测试集人为平衡后再汇报 LogLoss/ECE。
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 20,
) -> float:
    """计算等宽分桶 ECE，并忽略空桶。"""

    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(y_true) != len(y_prob) or len(y_true) == 0:
        raise ValueError("ECE 需要同长度且非空的标签与概率。")
    bin_index = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)
    total = float(len(y_true))
    ece = 0.0
    for bucket in range(n_bins):
        mask = bin_index == bucket
        if not np.any(mask):
            continue
        ece += mask.sum() / total * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float | None]:
    """统一计算 AUC、PR-AUC、LogLoss、Brier、ECE。

    某个分区如果只有一个类别，AUC/PR-AUC 没有定义；返回 None 而不是伪造 0。
    """

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)
    if len(y_true) == 0:
        raise ValueError("无法对空分区计算指标。")
    one_class = len(np.unique(y_true)) < 2
    return {
        "rows": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "roc_auc": None if one_class else float(roc_auc_score(y_true, y_prob)),
        "pr_auc": None if one_class else float(average_precision_score(y_true, y_prob)),
        "logloss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece_20": expected_calibration_error(y_true, y_prob, n_bins=20),
    }
