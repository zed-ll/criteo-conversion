"""特征白名单必须在训练前阻断后验字段。"""

import pytest

from ads_project.contracts import assert_no_overlap, validate_feature_contract


def contract() -> dict:
    return {
        "allowed_features": ["campaign", "cat1", "hour_of_day"],
        "forbidden_features": ["conversion", "cost", "attribution"],
        "labels": {"conversion": "conversion"},
    }


def test_allowed_features_pass() -> None:
    assert validate_feature_contract(["campaign", "cat1"], contract()) == ["campaign", "cat1"]


def test_label_and_cost_are_blocked() -> None:
    with pytest.raises(ValueError, match="禁止|标签"):
        validate_feature_contract(["campaign", "conversion", "cost"], contract())


def test_unknown_feature_is_blocked() -> None:
    with pytest.raises(ValueError, match="白名单"):
        validate_feature_contract(["campaign", "mystery_feature"], contract())


def test_overlap_assertion() -> None:
    with pytest.raises(AssertionError, match="重叠"):
        assert_no_overlap(["train"], ["valid", "train"], "split")
