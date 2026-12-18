"""多天汇总不能静默使用不完整、错日或样本不一致的冻结窗口。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _write_metrics(
    path: Path,
    payload_key: str,
    day: int,
    *,
    split_day: int | None = None,
    rows: int = 10,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    split_day = day if split_day is None else split_day
    payload = {
        "split": {
            "train_days": [split_day - 3, split_day - 2],
            "valid_day": split_day - 1,
            "test_day": split_day,
        },
        payload_key: {
            "rows": rows,
            "positive_rate": 0.1,
            "roc_auc": 0.8,
            "pr_auc": 0.3,
            "logloss": 0.2,
            "brier": 0.05,
            "ece_20": 0.01,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _run_aggregate(tmp_path: Path, root: Path, days: list[int]) -> subprocess.CompletedProcess:
    script = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_multi_day.py"
    return subprocess.run(
        [
            sys.executable,
            str(script),
            "--root",
            str(root),
            "--days",
            *[str(day) for day in days],
            "--verification-day",
            "22",
            "--out-json",
            str(tmp_path / "out.json"),
            "--out-md",
            str(tmp_path / "out.md"),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )


def test_aggregate_fails_on_missing_day(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    _write_metrics(root / "lr" / "test_day=22" / "metrics.json", "test_metrics_calibrated", 22)
    _write_metrics(
        root / "deepfm" / "test_day=22" / "metrics.json",
        "test_metrics_uncalibrated",
        22,
    )
    _write_metrics(root / "lr" / "test_day=23" / "metrics.json", "test_metrics_calibrated", 23)
    # day 23 缺少 DeepFM 结果，窗口只剩 1/2 天，不能继续生成报告。
    completed = _run_aggregate(tmp_path, root, [22, 23])
    assert completed.returncode != 0
    assert "缺少必需的逐日模型结果" in completed.stderr
    assert not (tmp_path / "out.json").exists()


def test_aggregate_rejects_wrong_split_day(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    for day in (22, 23):
        _write_metrics(
            root / "lr" / f"test_day={day}" / "metrics.json",
            "test_metrics_calibrated",
            day,
        )
        _write_metrics(
            root / "deepfm" / f"test_day={day}" / "metrics.json",
            "test_metrics_uncalibrated",
            day,
        )
    # 文件放在 test_day=23 目录，但内容声称是 test_day=22 的结果。
    _write_metrics(
        root / "lr" / "test_day=23" / "metrics.json",
        "test_metrics_calibrated",
        23,
        split_day=22,
    )
    completed = _run_aggregate(tmp_path, root, [22, 23])
    assert completed.returncode != 0
    assert "split.test_day" in completed.stderr
    assert not (tmp_path / "out.json").exists()


def test_aggregate_rejects_model_row_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    for day in (22, 23):
        _write_metrics(
            root / "lr" / f"test_day={day}" / "metrics.json",
            "test_metrics_calibrated",
            day,
        )
        _write_metrics(
            root / "deepfm" / f"test_day={day}" / "metrics.json",
            "test_metrics_uncalibrated",
            day,
        )
    # LR 与 DeepFM 对同一天的样本数不一致。
    _write_metrics(
        root / "deepfm" / "test_day=22" / "metrics.json",
        "test_metrics_uncalibrated",
        22,
        rows=11,
    )
    completed = _run_aggregate(tmp_path, root, [22, 23])
    assert completed.returncode != 0
    assert "test rows 不一致" in completed.stderr
    assert not (tmp_path / "out.json").exists()
