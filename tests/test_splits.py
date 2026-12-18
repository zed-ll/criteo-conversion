"""时间滚动切分测试，重点验证不会意外使用未来 day。"""

import pandas as pd
import pytest

from ads_project.splits import assert_temporal_order, make_rolling_split, select_days


def test_rolling_split_withholds_validation_and_future_test() -> None:
    split = make_rolling_split(test_day=22, train_window_days=21)
    assert split.train_days == tuple(range(1, 21))
    assert split.valid_day == 21
    assert split.test_day == 22
    assert max(split.train_days) < split.valid_day < split.test_day


def test_rolling_split_rejects_negative_day_window() -> None:
    with pytest.raises(ValueError, match="负数"):
        make_rolling_split(test_day=5, train_window_days=21)


def test_temporal_order_rejects_overlap() -> None:
    train = pd.DataFrame({"timestamp": [1, 10]})
    valid = pd.DataFrame({"timestamp": [10, 20]})
    test = pd.DataFrame({"timestamp": [21, 30]})
    with pytest.raises(AssertionError, match="train"):
        assert_temporal_order(train, valid, test)


def test_select_days_keeps_original_row_order() -> None:
    frame = pd.DataFrame({"day": [2, 1, 2], "row": ["a", "b", "c"]})
    assert select_days(frame, [2])["row"].tolist() == ["a", "c"]
