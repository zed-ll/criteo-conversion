"""处理后 Parquet 的分区读取工具。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pandas as pd


def day_files(processed_dir: str | Path, days: list[int] | tuple[int, ...]) -> list[Path]:
    """列出指定 day 分区中的全部 Parquet part，并按路径排序保证可复现顺序。

    每个请求的 day 都必须至少有一个 part；否则训练会悄悄少用一天的数据。
    """

    root = Path(processed_dir)
    files: list[Path] = []
    for day in sorted(days):
        folder = root / f"day={int(day):02d}"
        if not folder.exists():
            raise FileNotFoundError(f"缺少日分区：{folder}")
        day_parts = sorted(folder.glob("*.parquet"))
        if not day_parts:
            raise FileNotFoundError(f"日分区没有 Parquet 文件：{folder}")
        files.extend(day_parts)
    if not files:
        raise FileNotFoundError(f"没有找到 days={days} 的 Parquet 文件。")
    return files


def iter_day_frames(
    processed_dir: str | Path,
    days: list[int] | tuple[int, ...],
    columns: list[str],
    batch_rows: int,
) -> Iterator[pd.DataFrame]:
    """逐 part、逐 Arrow record batch 产出 pandas DataFrame。

    这个函数的目标是让 16.5M 行数据也能在有限 RAM 下训练。调用方不应把生成器
    转为 list。
    """

    import pyarrow.parquet as pq

    for path in day_files(processed_dir, days):
        parquet = pq.ParquetFile(path)
        available = set(parquet.schema_arrow.names)
        missing = set(columns) - available
        if missing:
            raise KeyError(f"{path} 缺少列：{sorted(missing)}")
        for batch in parquet.iter_batches(batch_size=batch_rows, columns=columns):
            yield batch.to_pandas()
