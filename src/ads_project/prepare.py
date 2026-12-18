"""将官方 TSV 流式写为按天分区的 Parquet。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ads_project.config import load_yaml
from ads_project.features import derive_time_features
from ads_project.schema import assert_official_schema


def prepare_parquet(
    config: dict,
    max_rows: int | None = None,
    audit_report_path: Path | None = None,
) -> dict:
    raw_path = Path(config["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(f"找不到原始文件：{raw_path}")
    output_dir = Path(config["processed_dir"])
    # 重跑时若从 part-00000 覆盖一部分文件，旧的尾部分片会残留，进而导致训练
    # 行数被悄悄重复计算。因此默认拒绝向已有分区写入；确认后请显式换新目录或
    # 由操作者审查后删除旧数据再重跑。
    existing_parts = list(output_dir.glob("day=*/*.parquet")) if output_dir.exists() else []
    if existing_parts:
        raise FileExistsError(
            f"处理目录已有 {len(existing_parts)} 个 Parquet 分片：{output_dir}。"
            "为避免混入旧分片，停止转换；请审查后清空该目录或在配置中指定新 processed_dir。"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    names = config["expected_columns"]
    assert_official_schema(names, config["binary_columns"])
    rows = 0
    written_files = 0
    parts_per_day: dict[int, int] = {}

    reader = pd.read_csv(
        raw_path,
        sep=config["delimiter"],
        names=names,
        header=0 if config.get("has_header") else None,
        compression="infer",
        chunksize=int(config["chunksize"]),
        low_memory=False,
    )
    for chunk_index, chunk in enumerate(reader):
        if max_rows is not None and rows >= max_rows:
            break
        if max_rows is not None:
            chunk = chunk.iloc[: max_rows - rows]
        if len(chunk.columns) != len(names):
            raise ValueError("字段数不为 22；停止写入。")
        chunk = derive_time_features(chunk)
        # 每天单独写 part，避免在内存中积攒整天的 50 万以上记录。
        for day, frame in chunk.groupby("day", sort=False):
            day = int(day)
            day_dir = output_dir / f"day={day:02d}"
            day_dir.mkdir(parents=True, exist_ok=True)
            part = parts_per_day.get(day, 0)
            path = day_dir / f"part-{part:05d}.parquet"
            frame.to_parquet(path, index=False, engine="pyarrow", compression="zstd")
            parts_per_day[day] = part + 1
            written_files += 1
        rows += len(chunk)
        print(f"\r已转换 {rows:,} 行，写入 {written_files} 个 Parquet 分片", end="", flush=True)
        if max_rows is not None and rows >= max_rows:
            break
    print()
    report = {
        "rows_converted": rows,
        "processed_dir": str(output_dir),
        "parquet_files_written": written_files,
        "parts_per_day": parts_per_day,
    }
    # 若用户已按标准流程完成全量 audit，则用其行数作一个跨阶段不变量。
    # max_rows 的 smoke run 不可与全量 audit 比较，故不触发这个断言。
    if audit_report_path is not None and audit_report_path.exists() and max_rows is None:
        audit = json.loads(audit_report_path.read_text(encoding="utf-8"))
        if audit.get("is_full_scan"):
            expected_rows = int(audit["rows_scanned"])
            report["audit_report"] = str(audit_report_path)
            report["audit_rows"] = expected_rows
            report["row_count_matches_audit"] = rows == expected_rows
            if rows != expected_rows:
                raise AssertionError(
                    f"Parquet 行数 {rows} 与全量 raw audit 行数 {expected_rows} 不一致；停止。"
                )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="流式将 Criteo TSV 转为按天分区的 Parquet。")
    parser.add_argument("--config", default="configs/dataset.yaml")
    parser.add_argument("--output", default="artifacts/prepare/prepare_report.json")
    parser.add_argument(
        "--audit-report",
        default="artifacts/audit/raw_audit.json",
        help="全量 audit 报告存在时，转换后必须与其行数一致。",
    )
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()
    report = prepare_parquet(
        load_yaml(args.config),
        max_rows=args.max_rows,
        audit_report_path=Path(args.audit_report),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
