"""打分请求的时间派生特征必须与 timestamp 一致。"""

from pathlib import Path

import pytest

from ads_project.config import load_yaml
from ads_project.contracts import validate_feature_contract

pytest.importorskip("fastapi")
from ads_project.service import ScoreRequest, payload_to_frame  # noqa: E402

CONTRACT_PATH = Path(__file__).resolve().parents[1] / "configs" / "feature_contract.yaml"


def _allowed_features(monkeypatch) -> list[str]:
    monkeypatch.setenv("ADS_FEATURE_CONTRACT", str(CONTRACT_PATH))
    contract = load_yaml(CONTRACT_PATH)
    return validate_feature_contract(contract["allowed_features"], contract)


def _base_features() -> dict[str, int]:
    return {"campaign": 1, **{f"cat{i}": i for i in range(1, 10)}}


def test_timestamp_fills_derived_time_features(monkeypatch) -> None:
    frame = payload_to_frame(
        ScoreRequest(features=_base_features(), timestamp=90000),
        _allowed_features(monkeypatch),
    )

    assert int(frame.loc[0, "hour_of_day"]) == 1
    assert int(frame.loc[0, "day_of_week"]) == 1


def test_timestamp_rejects_inconsistent_time_feature(monkeypatch) -> None:
    features = {**_base_features(), "hour_of_day": 2}

    with pytest.raises(ValueError, match="不一致"):
        payload_to_frame(
            ScoreRequest(features=features, timestamp=90000),
            _allowed_features(monkeypatch),
        )
