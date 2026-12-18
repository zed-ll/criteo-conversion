"""严格时间滚动切分。

广告日志中的“今天”并不是独立样本。随机切分会让未来 campaign 状态和延迟转化
模式进入训练，因此本模块只依据 day 做连续时间切分。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class RollingSplit:
    """某个 test_day 对应的 train / valid / test 日集合。"""

    train_days: tuple[int, ...]
    valid_day: int
    test_day: int


def make_rolling_split(test_day: int, train_window_days: int = 21) -> RollingSplit:
    """构造 [test_day-window, test_day-1] 的训练窗口。

    最后一天作为 validation，用于 early stopping 或校准；其余天作为训练。
    test_day 不参与任何参数选择。
    """

    if train_window_days < 3:
        raise ValueError("train_window_days 至少为 3，才能保留独立 validation。")
    if test_day < train_window_days:
        raise ValueError(
            "test_day 小于训练窗口长度，会产生不存在的负数 day；请选择足够靠后的测试日。"
        )
    first_day = test_day - train_window_days
    all_train_days = list(range(first_day, test_day))
    valid_day = all_train_days[-1]
    train_days = tuple(all_train_days[:-1])
    return RollingSplit(train_days=train_days, valid_day=valid_day, test_day=test_day)


def select_days(frame: pd.DataFrame, days: tuple[int, ...] | list[int]) -> pd.DataFrame:
    """只选择明确列出的天，且保留原顺序。"""

    if "day" not in frame.columns:
        raise KeyError("数据缺少 day 列；请先运行 prepare_parquet。")
    return frame.loc[frame["day"].isin(days)].copy()


def assert_temporal_order(train: pd.DataFrame, valid: pd.DataFrame, test: pd.DataFrame) -> None:
    """用 timestamp 再次验证分区边界，防止 day 计算/过滤写错。"""

    for name, part in (("train", train), ("valid", valid), ("test", test)):
        if part.empty:
            raise ValueError(f"{name} 分区为空；请检查 test_day、数据天数和切分配置。")
    if train["timestamp"].max() >= valid["timestamp"].min():
        raise AssertionError("train 与 valid 时间重叠或倒置。")
    if valid["timestamp"].max() >= test["timestamp"].min():
        raise AssertionError("valid 与 test 时间重叠或倒置。")
