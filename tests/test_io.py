"""按天读取时必须拒绝存在但为空的分区目录。"""

from pathlib import Path

import pytest

from ads_project.io import day_files


def test_day_files_rejects_existing_but_empty_day(tmp_path: Path) -> None:
    (tmp_path / "day=01").mkdir()
    complete_day = tmp_path / "day=02"
    complete_day.mkdir()
    (complete_day / "part-00000.parquet").write_bytes(b"placeholder")

    with pytest.raises(FileNotFoundError, match="没有 Parquet 文件"):
        day_files(tmp_path, [1, 2])


def test_day_files_keeps_requested_days_in_order(tmp_path: Path) -> None:
    for day in (2, 1):
        folder = tmp_path / f"day={day:02d}"
        folder.mkdir()
        (folder / "part-00000.parquet").write_bytes(b"placeholder")

    files = day_files(tmp_path, [2, 1])

    assert [path.parent.name for path in files] == ["day=01", "day=02"]
