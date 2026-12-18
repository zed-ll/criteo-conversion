"""只用允许字段构建可复现的类别特征。"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


def derive_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    """从当前展示 timestamp 派生可在当前时刻知道的时间特征。

    原始 timestamp 从 0 开始，单位为秒。这里不尝试推断真实日历日期，而使用
    相对小时/星期位置；它们在 impression 发生时可得。
    """

    result = frame.copy()
    ts = result["timestamp"].astype("int64")
    result["day"] = ts // 86400
    result["hour_of_day"] = (ts // 3600) % 24
    result["day_of_week"] = result["day"] % 7
    return result


def frame_to_tokens(frame: pd.DataFrame, features: list[str]) -> list[list[str]]:
    """将一批样本转为 HashingVectorizer 所需的 token 列表。

    给字段加前缀非常重要：campaign=7 和 cat1=7 不能撞成同一个语义 token。
    """

    records: list[list[str]] = []
    for row in frame[features].itertuples(index=False, name=None):
        records.append(
            [f"{feature}={value}" for feature, value in zip(features, row, strict=True)]
        )
    return records


def stable_bucket(feature: str, value: object, num_buckets: int) -> int:
    """跨进程稳定的 hash bucket。

    Python 内置 hash 默认会随机化进程种子，不能用于需要复现的 embedding 索引。
    """

    text = f"{feature}={value}".encode("utf-8")
    digest = hashlib.blake2b(text, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % num_buckets


def frame_to_bucket_matrix(
    frame: pd.DataFrame,
    features: list[str],
    num_buckets: int,
) -> np.ndarray:
    """将一批 DataFrame 转为 DeepFM 使用的 [batch, feature_count] bucket matrix。"""

    output = np.empty((len(frame), len(features)), dtype=np.int64)
    for column_index, feature in enumerate(features):
        output[:, column_index] = [
            stable_bucket(feature, value, num_buckets) for value in frame[feature].tolist()
        ]
    return output
