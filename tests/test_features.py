"""稳定哈希和 token 字段前缀的防回归测试。"""

import pandas as pd

from ads_project.features import derive_time_features, frame_to_tokens, stable_bucket


def test_tokens_retain_field_names() -> None:
    frame = pd.DataFrame({"campaign": [7], "cat1": [7]})
    assert frame_to_tokens(frame, ["campaign", "cat1"]) == [["campaign=7", "cat1=7"]]


def test_stable_bucket_is_deterministic() -> None:
    assert stable_bucket("cat1", "value", 1024) == stable_bucket("cat1", "value", 1024)


def test_time_features_are_available_from_timestamp() -> None:
    derived = derive_time_features(pd.DataFrame({"timestamp": [90000]}))
    assert derived.loc[0, "day"] == 1
    assert derived.loc[0, "hour_of_day"] == 1
    assert derived.loc[0, "day_of_week"] == 1


def test_integral_float_and_int_produce_same_token_and_bucket() -> None:
    integer_frame = pd.DataFrame({"campaign": [7], "cat1": [7]})
    float_frame = pd.DataFrame({"campaign": [7.0], "cat1": [7.0]})

    assert frame_to_tokens(integer_frame, ["campaign", "cat1"]) == frame_to_tokens(
        float_frame, ["campaign", "cat1"]
    )
    assert stable_bucket("campaign", 7, 1024) == stable_bucket("campaign", 7.0, 1024)
