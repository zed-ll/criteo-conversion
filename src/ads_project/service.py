"""仅用于演示的 FastAPI LR 打分骨架。

服务不会自行下载模型，不会自动下单，也不会接收任何标签或展示后的后验字段。
上线前还必须补充鉴权、限流、监控、版本登记、训练-服务特征一致性和隐私评审。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ads_project.config import load_yaml
from ads_project.contracts import validate_feature_contract
from ads_project.features import derive_time_features
from ads_project.train_lr import frame_to_text


class ScoreRequest(BaseModel):
    """调用方只提交展示发生时可知的原始字段。

    timestamp 是可选的；若提供，它可以填补 hour_of_day / day_of_week。若不提供，
    这两个派生特征也必须由调用方明确提交，便于排查线上时钟问题。
    """

    features: dict[str, str | int | float] = Field(..., description="展示时刻可用的特征字典")
    timestamp: int | None = Field(default=None, ge=0)


def bundle_path() -> Path:
    return Path(os.environ.get("ADS_LR_BUNDLE", "artifacts/lr/lr_bundle.joblib"))


def contract_path() -> Path:
    return Path(os.environ.get("ADS_FEATURE_CONTRACT", "configs/feature_contract.yaml"))


@lru_cache(maxsize=1)
def load_bundle(path_text: str) -> dict[str, Any]:
    """懒加载 joblib，保证 import service 时不因尚未训练而崩溃。"""

    path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 LR bundle：{path}。先运行训练，或设置 ADS_LR_BUNDLE。"
        )
    bundle = joblib.load(path)
    required = {"vectorizer", "classifier", "calibrator", "features"}
    if missing := required - set(bundle):
        raise ValueError(f"LR bundle 缺少字段：{sorted(missing)}")
    return bundle


def payload_to_frame(request: ScoreRequest, allowed_features: list[str]) -> pd.DataFrame:
    """严格拒绝未知/后验字段，并补足合法的时间派生字段。"""

    supplied = dict(request.features)
    contract = load_yaml(contract_path())
    forbidden = set(contract["forbidden_features"])
    forbidden_supplied = forbidden & set(supplied)
    if forbidden_supplied:
        raise ValueError(f"请求含禁止的后验字段：{sorted(forbidden_supplied)}")
    unknown = set(supplied) - set(allowed_features)
    if unknown:
        raise ValueError(f"请求含未在模型契约中的字段：{sorted(unknown)}")
    if request.timestamp is not None:
        time_frame = derive_time_features(pd.DataFrame({"timestamp": [request.timestamp]}))
        for key in ("hour_of_day", "day_of_week"):
            derived = int(time_frame.iloc[0][key])
            if key in supplied:
                try:
                    provided_number = float(supplied[key])
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{key} 不是数值：{supplied[key]!r}") from error
                if not provided_number.is_integer() or int(provided_number) != derived:
                    raise ValueError(
                        f"{key}={supplied[key]!r} 与 timestamp 派生值 {derived} 不一致"
                    )
            else:
                supplied[key] = derived
    missing = set(allowed_features) - set(supplied)
    if missing:
        raise ValueError(f"请求缺少模型必需字段：{sorted(missing)}")
    # 固定列顺序，防止 JSON 字典插入顺序影响 hash token 语义。
    return pd.DataFrame([{name: supplied[name] for name in allowed_features}])


app = FastAPI(
    title="Criteo Conversion LR Demo Scorer",
    version="0.1.0",
    description="离线项目的打分骨架；不是竞价/投放生产服务。",
)


@app.get("/health")
def health() -> dict[str, Any]:
    """无需加载模型的健康检查，部署系统可以据此发现模型挂载错误。"""

    path = bundle_path()
    return {"status": "ok", "bundle_path": str(path), "bundle_exists": path.exists()}


@app.post("/score")
def score(request: ScoreRequest) -> dict[str, Any]:
    """返回经 validation 拟合的 Platt 校准 conversion 概率。"""

    try:
        bundle = load_bundle(str(bundle_path()))
        configured_contract = load_yaml(contract_path())
        features = validate_feature_contract(bundle["features"], configured_contract)
        frame = payload_to_frame(request, features)
        x = bundle["vectorizer"].transform(frame_to_text(frame, features))
        raw_probability = float(bundle["classifier"].predict_proba(x)[:, 1][0])
        probability = float(bundle["calibrator"].predict([raw_probability])[0])
    except (FileNotFoundError, KeyError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "p_conversion": probability,
        "model_type": "HashingVectorizer + SGDClassifier(log_loss) with validation-only Platt calibration",
        "warning": "仅为离线项目服务骨架；不得直接用于自动出价或线上 ROI 声明。",
    }
