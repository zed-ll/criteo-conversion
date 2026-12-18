"""可流式训练的 Hash + SGD Logistic Regression 基线。

它不是精确 FTRL；之所以保留它，是因为它简单、快、可用于验证数据切分、标签、
特征白名单和评测链路是否正确。复杂网络必须与它使用相同协议比较。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

from ads_project.calibration import PlattCalibrator
from ads_project.config import load_yaml
from ads_project.contracts import validate_feature_contract
from ads_project.features import frame_to_tokens
from ads_project.io import iter_day_frames
from ads_project.metrics import binary_metrics
from ads_project.splits import make_rolling_split


def whitespace_tokenize(text: str) -> list[str]:
    """保留完整 field=value token，不能让默认正则把等号两侧拆开。"""

    return text.split()


def make_vectorizer(n_features: int) -> HashingVectorizer:
    """固定 tokenizer 参数，保证训练、推理、服务完全一致。"""

    return HashingVectorizer(
        n_features=n_features,
        alternate_sign=False,
        norm=None,
        lowercase=False,
        # 默认 token_pattern 会把 campaign=7 拆成 campaign 和 7，使不同字段的
        # 相同取值丢失区分。显式 whitespace tokenizer 保留完整 field=value。
        tokenizer=whitespace_tokenize,
        token_pattern=None,
    )


def frame_to_text(frame: pd.DataFrame, features: list[str]) -> list[str]:
    """HashingVectorizer 需要字符串；每行由带字段前缀的 token 拼成。"""

    return [" ".join(tokens) for tokens in frame_to_tokens(frame, features)]


def collect_predictions(
    classifier: SGDClassifier,
    vectorizer: HashingVectorizer,
    frames,
    features: list[str],
    label: str,
    calibrator: PlattCalibrator | None = None,
    keep_columns: list[str] | None = None,
    max_rows: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[pd.DataFrame]]:
    """逐块预测，避免 test_day 整体载入内存。"""

    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    emitted: list[pd.DataFrame] = []
    used = 0
    for frame in frames:
        if max_rows is not None and used >= max_rows:
            break
        if max_rows is not None:
            frame = frame.iloc[: max_rows - used]
        x = vectorizer.transform(frame_to_text(frame, features))
        raw_prob = classifier.predict_proba(x)[:, 1]
        prob = calibrator.predict(raw_prob) if calibrator is not None else raw_prob
        y = frame[label].to_numpy(dtype=int)
        all_y.append(y)
        all_p.append(prob)
        if keep_columns is not None:
            out = frame[keep_columns].copy()
            out["p_conversion"] = prob
            emitted.append(out)
        used += len(frame)
    return np.concatenate(all_y), np.concatenate(all_p), emitted


def main() -> None:
    parser = argparse.ArgumentParser(description="训练严格时间切分的 Hash + SGD LR 基线。")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--feature-contract", default="configs/feature_contract.yaml")
    parser.add_argument("--train-config", default="configs/lr_baseline.yaml")
    parser.add_argument("--test-day", required=True, type=int)
    parser.add_argument("--output-dir", default="artifacts/lr")
    args = parser.parse_args()

    dataset = load_yaml(args.dataset_config)
    contract = load_yaml(args.feature_contract)
    config = load_yaml(args.train_config)
    features = validate_feature_contract(contract["allowed_features"], contract)
    label = str(config["label"])
    if label != "conversion":
        raise ValueError("当前项目只输出 conversion 概率；训练配置的 label 必须为 conversion。")
    split = make_rolling_split(args.test_day, int(config["split"]["train_window_days"]))
    output = Path(args.output_dir) / f"test_day={args.test_day:02d}"
    output.mkdir(parents=True, exist_ok=True)

    vectorizer = make_vectorizer(int(config["hashing_dim"]))
    # partial_fit 每个 batch 只遍历一遍；训练轮数不由 SGDClassifier 的
    # max_iter 控制，因此这里不再从配置读取一个无效的 max_iter。
    classifier = SGDClassifier(
        loss="log_loss",
        alpha=float(config["alpha"]),
        random_state=int(config["seed"]),
        tol=None,
    )
    columns = features + [label]
    classes = np.array([0, 1], dtype=int)
    rows_seen = 0
    for frame in iter_day_frames(
        dataset["processed_dir"], split.train_days, columns, int(config["batch_rows"])
    ):
        x = vectorizer.transform(frame_to_text(frame, features))
        classifier.partial_fit(x, frame[label].to_numpy(dtype=int), classes=classes)
        rows_seen += len(frame)
        if rows_seen % 1_000_000 < len(frame):
            print(f"LR 已训练 {rows_seen:,} 行")

    # 校准只看 validation，且截断行数以控制内存。
    valid_frames = iter_day_frames(
        dataset["processed_dir"], [split.valid_day], columns, int(config["batch_rows"])
    )
    valid_y, valid_raw, _ = collect_predictions(
        classifier,
        vectorizer,
        valid_frames,
        features,
        label,
        max_rows=int(config["calibration"]["max_rows"]),
    )
    calibrator = PlattCalibrator().fit(valid_raw, valid_y)
    valid_metrics = binary_metrics(valid_y, calibrator.predict(valid_raw))

    eval_columns = sorted(
        set(
            columns
            + [
                "day",
                "timestamp",
                "attribution",
                "click",
                "click_pos",
                "click_nb",
                "cost",
                "cpo",
                "time_since_last_click",
            ]
        )
    )
    test_frames = iter_day_frames(
        dataset["processed_dir"], [split.test_day], eval_columns, int(config["batch_rows"])
    )
    test_y, test_prob, prediction_parts = collect_predictions(
        classifier,
        vectorizer,
        test_frames,
        features,
        label,
        calibrator=calibrator,
        keep_columns=eval_columns,
    )
    test_metrics = binary_metrics(test_y, test_prob)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    predictions.to_parquet(output / "test_predictions.parquet", index=False)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classifier": classifier,
            "calibrator": calibrator,
            "features": features,
            "label": label,
            "split": split,
        },
        output / "lr_bundle.joblib",
    )
    report = {
        "model": "HashingVectorizer + SGDClassifier(log_loss); LR-like baseline, not exact FTRL",
        "split": {
            "train_days": list(split.train_days),
            "valid_day": split.valid_day,
            "test_day": split.test_day,
        },
        "rows_trained": rows_seen,
        "valid_metrics_calibrated": valid_metrics,
        "test_metrics_calibrated": test_metrics,
        "warning": "test metrics are valid only if this test_day was not used for model selection.",
    }
    (output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
