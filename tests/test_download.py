"""官方 ZIP 兼容层的离线测试。

测试只构造几字节的本地 ZIP，不下载 Criteo 数据，更不把合成数据当实验结果。
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

import pytest

from ads_project import download
from ads_project.download import extract_dataset_member, find_dataset_member, sha256_file


MEMBER = "criteo_attribution_dataset.tsv.gz"


def _write_zip(path: Path, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, payload in entries.items():
            bundle.writestr(name, payload)


def test_extracts_only_expected_member_atomically(tmp_path: Path) -> None:
    archive = tmp_path / "official.zip"
    expected = b"compressed-tsv-placeholder"
    _write_zip(
        archive,
        {
            "README.md": b"metadata",
            f"release/{MEMBER}": expected,
            "Experiments.ipynb": b"notebook",
        },
    )
    destination = tmp_path / "raw" / MEMBER

    extracted = extract_dataset_member(archive, destination)

    assert extracted == f"release/{MEMBER}"
    assert destination.read_bytes() == expected
    assert not destination.with_name(f"{destination.name}.extract.part").exists()


def test_rejects_zip_slip_dataset_member(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    _write_zip(archive, {f"../{MEMBER}": b"not-safe"})

    with pytest.raises(ValueError, match="不安全"):
        find_dataset_member(archive)


def test_rejects_ambiguous_dataset_members(tmp_path: Path) -> None:
    archive = tmp_path / "ambiguous.zip"
    _write_zip(archive, {MEMBER: b"one", f"nested/{MEMBER}": b"two"})

    with pytest.raises(ValueError, match="多个"):
        find_dataset_member(archive)


def test_sha256_streams_the_actual_file(tmp_path: Path) -> None:
    payload = b"real-file-bytes"
    path = tmp_path / "sample.bin"
    path.write_bytes(payload)

    assert sha256_file(path, block_size=3) == hashlib.sha256(payload).hexdigest()


def test_existing_raw_does_not_force_a_second_archive_download(tmp_path: Path, monkeypatch) -> None:
    raw = tmp_path / MEMBER
    raw.write_bytes(b"already-extracted-real-raw")

    def unexpected_download(*_args, **_kwargs) -> None:
        raise AssertionError("已有 raw 时不应重新下载 ZIP")

    monkeypatch.setattr(download, "download_with_resume", unexpected_download)
    download._download_zip_then_extract(
        {
            "archive_path": str(tmp_path / "not-present.zip"),
            "raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
        },
        "https://example.invalid/official.zip",
        raw,
    )

def test_direct_raw_branch_checks_raw_sha256(tmp_path: Path, monkeypatch) -> None:
    """当前配置走直链 TSV.GZ 分支；raw_sha256 必须真正参与校验。"""
    raw = tmp_path / "criteo_attribution_dataset.tsv.gz"
    raw.write_bytes(b"existing-real-file")
    config = {
        "source_url": "https://example.invalid/criteo_attribution_dataset.tsv.gz",
        "raw_path": str(raw),
        "archive_path": "",
        "raw_sha256": "0" * 64,
    }
    monkeypatch.setattr(download, "load_yaml", lambda _path: config)
    monkeypatch.setattr(sys, "argv", ["download", "--config", "ignored.yaml"])
    with pytest.raises(SystemExit, match="不匹配"):
        download.main()
