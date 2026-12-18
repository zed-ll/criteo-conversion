"""概率指标的基本性质测试。"""

import numpy as np
import pytest

from ads_project.metrics import binary_metrics, expected_calibration_error


def test_metric_suite_contains_calibration_metrics() -> None:
    metrics = binary_metrics(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.4, 0.7]))
    assert set(metrics) == {"rows", "positive_rate", "roc_auc", "pr_auc", "logloss", "brier", "ece_20"}
    assert metrics["rows"] == 4
    assert 0.0 <= metrics["ece_20"] <= 1.0


def test_one_class_auc_is_not_fabricated() -> None:
    metrics = binary_metrics(np.array([0, 0]), np.array([0.2, 0.3]))
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None


def test_empty_ece_is_rejected() -> None:
    with pytest.raises(ValueError, match="非空"):
        expected_calibration_error(np.array([]), np.array([]))
