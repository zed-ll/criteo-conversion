"""下载并安全解包官方 Criteo Attribution 数据。

官方入口目前提供的是 ZIP 包，而训练/审计程序读取其中的
``criteo_attribution_dataset.tsv.gz``。这里明确把两个文件区分开：

* ZIP 下载到 ``archive_path``，使用 ``.part`` 和 HTTP Range 续传；
* 只从 ZIP 中原子地提取经确认的数据成员到 ``raw_path``；
* 不使用 ``extractall``，避免归档内意外路径写到数据目录以外。

保留对旧版“URL 直接指向 TSV/TSV.GZ”的兼容，便于在官方发布方式变化时
仍可以通过配置切换，而不是改训练代码。
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import stat
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from ads_project.config import load_yaml


DEFAULT_MEMBER = "criteo_attribution_dataset.tsv.gz"


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    """以固定块大小计算文件哈希，避免把压缩包读入内存。"""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def assert_expected_sha256(path: Path, expected: str, *, label: str) -> None:
    """当配置提供官方哈希时强制校验；空值表示上游未公开该哈希。"""

    expected = expected.strip().lower()
    actual = sha256_file(path)
    print(f"{label} SHA256: {actual}")
    if expected and actual != expected:
        raise SystemExit(
            f"{label} SHA256 不匹配。请删除损坏文件、核对官方哈希/URL 后重试；不会继续处理。"
        )


def download_with_resume(url: str, destination: Path) -> None:
    """使用 HTTP Range 从 ``.part`` 文件续传。

    某些镜像不支持 Range，会返回完整内容（非 206）。此时从头覆盖临时文件，
    防止把两个完整文件拼接到一起。下载完后才原子替换目标文件。
    """

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f"{destination.name}.part")
    start = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if start:
        headers["Range"] = f"bytes={start}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response:
        status = getattr(response, "status", None)
        append = start > 0 and status == 206
        if start > 0 and not append:
            print("远端未接受 Range；将从头重新下载。", file=sys.stderr)
            start = 0
        mode = "ab" if append else "wb"
        with partial.open(mode) as writer:
            downloaded = start
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                writer.write(chunk)
                downloaded += len(chunk)
                print(f"\r已下载 {downloaded / 1024**2:.1f} MiB", end="", flush=True)
    print()
    partial.replace(destination)


def _is_safe_member(info: zipfile.ZipInfo) -> bool:
    """只允许普通相对文件，拒绝 Zip Slip 路径、目录和 POSIX 符号链接。"""

    path = PurePosixPath(info.filename.replace("\\", "/"))
    if info.is_dir() or path.is_absolute() or ".." in path.parts:
        return False
    # ZIP 没有统一的 symlink 标志；Unix 创建者会把文件类型写入高位。
    unix_mode = info.external_attr >> 16
    if unix_mode and stat.S_ISLNK(unix_mode):
        return False
    return True


def find_dataset_member(archive: Path, member_name: str = DEFAULT_MEMBER) -> zipfile.ZipInfo:
    """在官方 ZIP 中定位唯一的原始 TSV/TSV.GZ 成员。

    官方 ZIP 的历史版本可能给文件增加目录前缀，因此匹配 basename；如果出现
    多个同名候选则拒绝猜测，避免悄悄使用错误文件。
    """

    wanted = PurePosixPath(member_name).name
    with zipfile.ZipFile(archive) as bundle:
        candidates = [
            info
            for info in bundle.infolist()
            if PurePosixPath(info.filename.replace("\\", "/")).name == wanted
        ]
    if not candidates:
        raise FileNotFoundError(f"ZIP 内找不到官方数据成员 {wanted!r}：{archive}")
    if len(candidates) != 1:
        names = [entry.filename for entry in candidates]
        raise ValueError(f"ZIP 内存在多个同名数据成员，拒绝猜测：{names}")
    info = candidates[0]
    if not _is_safe_member(info):
        raise ValueError(f"ZIP 数据成员路径不安全：{info.filename!r}")
    if info.flag_bits & 0x1:
        raise ValueError("官方数据 ZIP 成员被加密，无法在无密码条件下安全处理。")
    if info.file_size <= 0:
        raise ValueError(f"ZIP 数据成员为空：{info.filename!r}")
    return info


def extract_dataset_member(archive: Path, destination: Path, member_name: str = DEFAULT_MEMBER) -> str:
    """仅提取官方原始数据成员，并以原子 rename 保证目标非半成品。"""

    info = find_dataset_member(archive, member_name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f"{destination.name}.extract.part")
    with zipfile.ZipFile(archive) as bundle, bundle.open(info) as source, partial.open("wb") as writer:
        shutil.copyfileobj(source, writer, length=1024 * 1024)
    partial.replace(destination)
    return info.filename


def _url_is_zip(url: str) -> bool:
    """根据 URL path 判断下载物是否应按 ZIP 处理。"""

    return urllib.parse.urlparse(url).path.lower().endswith(".zip")


def _download_direct_raw(url: str, target: Path, expected_sha256: str) -> None:
    """兼容旧版：官方 URL 直接指向 TSV 或 TSV.GZ 时的下载流程。"""

    if target.exists():
        print(f"原始文件已存在：{target}")
    else:
        print(f"开始下载原始 TSV 到：{target}")
        download_with_resume(url, target)
    assert_expected_sha256(target, expected_sha256, label="原始数据")


def _download_zip_then_extract(config: dict, url: str, raw_target: Path) -> None:
    """下载官方 ZIP，校验（若提供）并提取唯一 TSV.GZ。"""

    archive_value = str(config.get("archive_path", "")).strip()
    archive = Path(archive_value) if archive_value else raw_target.with_suffix(".zip")
    # 用户可能已经从同一官方包手工提取了原始 TSV.GZ，却没有保留 ZIP。此时不应
    # 强制重下 600+ MB 归档；仍会对已有 raw（如果配置了哈希）执行校验。
    if raw_target.exists() and not archive.exists():
        print(f"原始 TSV.GZ 已存在且 ZIP 不在本地：{raw_target}；跳过重复下载。")
        assert_expected_sha256(raw_target, str(config.get("raw_sha256", "")), label="原始数据")
        return
    if archive.exists():
        print(f"官方 ZIP 已存在：{archive}")
    else:
        print(f"开始下载官方 ZIP 到：{archive}")
        download_with_resume(url, archive)
    assert_expected_sha256(archive, str(config.get("archive_sha256", "")), label="官方 ZIP")

    if raw_target.exists():
        print(f"原始 TSV.GZ 已存在：{raw_target}")
    else:
        member = str(config.get("archive_member", DEFAULT_MEMBER))
        extracted = extract_dataset_member(archive, raw_target, member)
        print(f"已从 ZIP 原子提取：{extracted} -> {raw_target}")
    assert_expected_sha256(raw_target, str(config.get("raw_sha256", "")), label="原始数据")


def main() -> None:
    parser = argparse.ArgumentParser(description="下载并安全解包 Criteo Attribution 官方原始数据。")
    parser.add_argument("--config", default="configs/dataset.yaml")
    parser.add_argument(
        "--url",
        default=os.environ.get("CRITEO_SOURCE_URL", ""),
        help="优先级最高；也可用环境变量 CRITEO_SOURCE_URL。无法直连官方源时可指定同 revision 的镜像。",
    )
    parser.add_argument(
        "--direct-raw",
        action="store_true",
        help="明确声明 URL 直接返回 TSV/TSV.GZ，而不是官方 ZIP。",
    )
    args = parser.parse_args()
    config = load_yaml(args.config)
    url = args.url or str(config.get("source_url", "")).strip()
    raw_target = Path(config["raw_path"])
    if not url:
        raise SystemExit("source_url 为空；请在配置或 CRITEO_SOURCE_URL 中提供确认过的官方 URL。")

    # 配置 archive_path 是最强信号：即使 URL 经重定向且 path 不以 .zip 结尾，也按 ZIP 处理。
    has_archive = bool(str(config.get("archive_path", "")).strip())
    if not args.direct_raw and (has_archive or _url_is_zip(url)):
        _download_zip_then_extract(config, url, raw_target)
    else:
        # 兼容旧版直链 TSV/TSV.GZ；与 ZIP 分支共用 raw_sha256 字段。
        _download_direct_raw(url, raw_target, str(config.get("raw_sha256", "")))
    print("下载、解包与哈希检查完成。")


if __name__ == "__main__":
    main()
