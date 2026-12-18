"""数据审计的核心完整性检查测试。"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

from ads_project.audit import audit_raw
from ads_project.config import load_yaml
from ads_project.schema import OFFICIAL_COLUMNS


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OFFICIAL_COLUMNS, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, 0) for column in OFFICIAL_COLUMNS})


def test_audit_checks_attribution_and_conversion_timestamps(tmp_path: Path) -> None:
    raw = tmp_path / "sample.tsv.gz"
    _write_rows(
        raw,
        [
            {
                "timestamp": 100,
                "campaign": 1,
                "conversion": 1,
                "conversion_timestamp": 200,
                "conversion_id": 1,
                "attribution": 1,
                "click": 1,
            },
            {
                "timestamp": 200,
                "campaign": 1,
                "conversion": 0,
                "conversion_timestamp": -1,
                "attribution": 1,
                "click": 0,
            },
            {
                "timestamp": 300,
                "campaign": 2,
                "conversion": 1,
                "conversion_timestamp": 250,
                "conversion_id": 2,
                "attribution": 0,
                "click": 1,
            },
            {
                "timestamp": 400,
                "campaign": 2,
                "conversion": 0,
                "conversion_timestamp": 500,
                "attribution": 0,
                "click": 0,
            },
        ],
    )
    config = load_yaml(Path(__file__).parents[1] / "configs" / "dataset.yaml")
    config["raw_path"] = str(raw)
    report = audit_raw(config)
    assert report["rows_scanned"] == 4
    assert report["timestamp_monotonic_violations"] == 0
    assert report["attribution_without_conversion"] == 1
    assert report["conversion_timestamp_consistency_violations"] == 1
    assert report["conversion_timestamp_before_impression"] == 1
    assert report["passed"] is False
