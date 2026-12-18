"""多天汇总不能静默使用不完整的冻结窗口。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _write_metrics(path: Path, payload_key: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        payload_key: {
            "rows": 10,
            "roc_auc": 0.8,
            "pr_auc": 0.3,
            "logloss": 0.2,
            "brier": 0.05,
            "ece_20": 0.01,
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_aggregate_fails_on_missing_day(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    _write_metrics(root / "lr" / "test_day=22" / "metrics.json", "test_metrics_calibrated")
    _write_metrics(root / "deepfm" / "test_day=22" / "metrics.json", "test_metrics_uncalibrated")
    _write_metrics(root / "lr" / "test_day=23" / "metrics.json", "test_metrics_calibrated")
    # day 23 缺少 DeepFM 结果，窗口只剩 1/2 天，不能继续生成报告。
    script = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_multi_day.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--root",
            str(root),
            "--days",
            "22",
            "23",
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
    assert completed.returncode != 0
    assert "缺少必需的逐日模型结果" in completed.stderr
    assert not (tmp_path / "out.json").exists()
