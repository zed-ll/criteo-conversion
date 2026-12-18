"""原始 TSV 审计：在训练前尽早暴露 schema 和时间问题。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ads_project.config import load_yaml
from ads_project.schema import assert_official_schema


def audit_raw(config: dict, max_rows: int | None = None) -> dict:
    raw_path = Path(config["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(f"找不到原始文件：{raw_path}")
    names = config["expected_columns"]
    delimiter = config["delimiter"]
    chunksize = int(config["chunksize"])
    binary = config["binary_columns"]
    assert_official_schema(names, binary)

    rows = 0
    malformed = 0
    monotonic_violations = 0
    previous_timestamp: int | None = None
    label_sums = {name: 0 for name in binary}
    daily_rows: dict[int, int] = {}
    daily_positive: dict[int, int] = {}
    attribution_without_conversion = 0
    conversion_timestamp_consistency_violations = 0
    conversion_timestamp_before_impression = 0
    conversion_timestamp_invalid = 0
    campaigns: set[str] = set()

    reader = pd.read_csv(
        raw_path,
        sep=delimiter,
        names=names,
        header=0 if config.get("has_header") else None,
        compression="infer",
        chunksize=chunksize,
        # schema 审计阶段绝不能静默跳过坏行；否则行数、日统计和后续 Parquet
        # 都可能悄悄不一致。pandas 会带着原始行号抛出错误，便于回查文件。
        on_bad_lines="error",
        low_memory=False,
    )
    for chunk in reader:
        if max_rows is not None and rows >= max_rows:
            break
        if max_rows is not None:
            chunk = chunk.iloc[: max_rows - rows]
        if list(chunk.columns) != names:
            raise AssertionError("读取列顺序与 dataset.yaml 不一致。")
        # timestamp 和二元标签不可解析的行会使后续统计不可信，直接计数并停止。
        numeric = pd.to_numeric(chunk["timestamp"], errors="coerce")
        malformed += int(numeric.isna().sum())
        if numeric.isna().any():
            raise ValueError("timestamp 出现非数值；请检查分隔符、header 或原始文件。")
        timestamps = numeric.astype("int64")
        if previous_timestamp is not None:
            monotonic_violations += int(timestamps.iloc[0] < previous_timestamp)
        monotonic_violations += int((timestamps.diff().fillna(0) < 0).sum())
        previous_timestamp = int(timestamps.iloc[-1])
        day = timestamps // int(config["seconds_per_day"])
        numeric_labels: dict[str, pd.Series] = {}
        for name in binary:
            values = pd.to_numeric(chunk[name], errors="coerce")
            if not values.isin([0, 1]).all():
                bad = values[~values.isin([0, 1])].head(5).tolist()
                raise ValueError(f"{name} 不是二元 0/1，样例：{bad}")
            numeric_labels[name] = values.astype("int64")
            label_sums[name] += int(values.sum())

        # 核心完整性检查：attribution 必须发生在 conversion 上；conversion_timestamp
        # 必须且仅在 conversion=1 时存在，并且不早于展示时间。
        conversion_values = pd.to_numeric(chunk["conversion_timestamp"], errors="coerce")
        if conversion_values.isna().any():
            raise ValueError("conversion_timestamp 出现非数值。")
        conversion_values = conversion_values.astype("int64")
        converted = numeric_labels["conversion"].eq(1)
        conversion_timestamp_consistency_violations += int(
            (converted & conversion_values.eq(-1)).sum()
            + (~converted & conversion_values.ne(-1)).sum()
        )
        conversion_timestamp_invalid += int(conversion_values.lt(-1).sum())
        conversion_timestamp_before_impression += int(
            (converted & conversion_values.ge(0) & conversion_values.lt(timestamps)).sum()
        )
        attribution_without_conversion += int(
            (numeric_labels["attribution"].eq(1) & ~converted).sum()
        )
        campaigns.update(str(value) for value in chunk["campaign"].dropna().unique().tolist())

        for date, count in day.value_counts().items():
            daily_rows[int(date)] = daily_rows.get(int(date), 0) + int(count)
        conversion_by_day = pd.DataFrame({"day": day, "conversion": numeric_labels["conversion"]}).groupby("day")["conversion"].sum()
        for date, count in conversion_by_day.items():
            daily_positive[int(date)] = daily_positive.get(int(date), 0) + int(count)
        rows += len(chunk)
        if max_rows is not None and rows >= max_rows:
            break

    if rows == 0:
        raise ValueError("审计未读取到任何行。")
    failures = []
    if monotonic_violations:
        failures.append(f"timestamp 倒序 {monotonic_violations} 次")
    if malformed:
        failures.append(f"timestamp 非数值 {malformed} 行")
    if attribution_without_conversion:
        failures.append(f"attribution=1 但 conversion=0 共 {attribution_without_conversion} 行")
    if conversion_timestamp_consistency_violations:
        failures.append(
            "conversion/conversion_timestamp 不一致共 "
            f"{conversion_timestamp_consistency_violations} 行"
        )
    if conversion_timestamp_invalid:
        failures.append(
            f"conversion_timestamp 小于 -1 共 {conversion_timestamp_invalid} 行"
        )
    if conversion_timestamp_before_impression:
        failures.append(
            "conversion_timestamp 早于展示时间共 "
            f"{conversion_timestamp_before_impression} 行"
        )
    return {
        "raw_path": raw_path.as_posix(),
        "rows_scanned": rows,
        "max_rows": max_rows,
        "is_full_scan": max_rows is None,
        "expected_column_count": len(names),
        "distinct_campaigns_scanned": len(campaigns),
        "timestamp_monotonic_violations": monotonic_violations,
        "malformed_timestamp_rows": malformed,
        "attribution_without_conversion": attribution_without_conversion,
        "conversion_timestamp_consistency_violations": conversion_timestamp_consistency_violations,
        "conversion_timestamp_invalid": conversion_timestamp_invalid,
        "conversion_timestamp_before_impression": conversion_timestamp_before_impression,
        "label_positive_counts": label_sums,
        "label_positive_rates": {name: label_sums[name] / rows for name in binary},
        "daily_rows": daily_rows,
        "daily_conversions": daily_positive,
        "passed": not failures,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="审计 Criteo Attribution 原始 TSV。")
    parser.add_argument("--config", default="configs/dataset.yaml")
    parser.add_argument("--output", default="artifacts/audit/raw_audit.json")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()
    report = audit_raw(load_yaml(args.config), max_rows=args.max_rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["failures"]:
        raise SystemExit("审计失败，请停止训练并调查：" + "；".join(report["failures"]))


if __name__ == "__main__":
    main()
