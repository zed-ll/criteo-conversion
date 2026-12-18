"""小而明确的 YAML 配置读取工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取 YAML，并把空文件/非字典配置视作错误。

    实验配置是证据链的一部分。静默接受错误结构会让后续训练使用意外默认值，
    因此这里宁可尽早失败。
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到配置文件：{path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"配置文件必须是 YAML 字典：{path}")
    return payload
