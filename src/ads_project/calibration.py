"""轻量概率校准器。

将模型概率先转为 logit，再用验证期 LogisticRegression 做 Platt scaling。
校准器只允许在 validation 上拟合，最终 test 只允许 transform。
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def probabilities_to_logits(probabilities: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1.0 - 1e-7)
    return np.log(p / (1.0 - p)).reshape(-1, 1)


class PlattCalibrator:
    """可 joblib 序列化的二分类 Platt scaling 包装。"""

    def __init__(self) -> None:
        self.model = LogisticRegression(solver="lbfgs", max_iter=200)
        self.is_fitted = False

    def fit(self, probabilities: np.ndarray, labels: np.ndarray) -> "PlattCalibrator":
        labels = np.asarray(labels, dtype=int)
        if len(np.unique(labels)) < 2:
            raise ValueError("验证集只有一个类别，无法拟合校准器。")
        self.model.fit(probabilities_to_logits(probabilities), labels)
        self.is_fitted = True
        return self

    def predict(self, probabilities: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("校准器尚未 fit。")
        return self.model.predict_proba(probabilities_to_logits(probabilities))[:, 1]
