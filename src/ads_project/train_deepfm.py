"""按时间窗口训练 DeepFM，并输出冻结 test day 的预测与指标。"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ads_project.config import load_yaml
from ads_project.contracts import validate_feature_contract
from ads_project.deepfm import DeepFM
from ads_project.features import frame_to_bucket_matrix
from ads_project.io import iter_day_frames
from ads_project.metrics import binary_metrics
from ads_project.splits import make_rolling_split


def set_seed(seed: int) -> None:
    """尽力提高复现性；GPU 算子仍可能存在少量非确定性。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_tensors(frame: pd.DataFrame, features: list[str], buckets: int, label: str, device: torch.device):
    x = torch.from_numpy(frame_to_bucket_matrix(frame, features, buckets)).to(device)
    y = torch.from_numpy(frame[label].to_numpy(dtype=np.float32)).to(device)
    return x, y


@torch.no_grad()
def predict_frames(
    model: DeepFM,
    frames,
    features: list[str],
    buckets: int,
    label: str,
    device: torch.device,
    keep_columns: list[str] | None = None,
    max_rows: int | None = None,
):
    """流式预测一个或多个 day，返回标签、概率、可选输出分片。"""

    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    outputs: list[pd.DataFrame] = []
    used = 0
    for frame in frames:
        if max_rows is not None and used >= max_rows:
            break
        if max_rows is not None:
            frame = frame.iloc[: max_rows - used]
        x, y = to_tensors(frame, features, buckets, label, device)
        p = torch.sigmoid(model(x)).detach().cpu().numpy()
        labels.append(y.detach().cpu().numpy().astype(int))
        probabilities.append(p)
        if keep_columns is not None:
            out = frame[keep_columns].copy()
            out["p_conversion"] = p
            outputs.append(out)
        used += len(frame)
    return np.concatenate(labels), np.concatenate(probabilities), outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Criteo 时间滚动 DeepFM。")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--feature-contract", default="configs/feature_contract.yaml")
    parser.add_argument("--train-config", default="configs/deepfm.yaml")
    parser.add_argument("--test-day", required=True, type=int)
    parser.add_argument("--output-dir", default="artifacts/deepfm")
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

    set_seed(int(config["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("警告：未检测到 CUDA，将在 CPU 上训练，速度会很慢。")
    model = DeepFM(
        num_buckets=int(config["num_buckets"]),
        field_count=len(features),
        embedding_dim=int(config["embedding_dim"]),
        hidden_dims=list(config["hidden_dims"]),
        dropout=float(config["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=bool(config["mixed_precision"]) and device.type == "cuda")
    batch_rows = int(config["batch_size"])
    buckets = int(config["num_buckets"])
    max_train_rows = config.get("max_train_rows")
    best_state: dict | None = None
    best_valid_loss = float("inf")
    epoch_reports: list[dict] = []

    columns = features + [label]
    for epoch in range(int(config["epochs"])):
        model.train()
        seen = 0
        loss_sum = 0.0
        for frame in iter_day_frames(dataset["processed_dir"], split.train_days, columns, batch_rows):
            if max_train_rows is not None and seen >= int(max_train_rows):
                break
            if max_train_rows is not None:
                frame = frame.iloc[: int(max_train_rows) - seen]
            x, y = to_tensors(frame, features, buckets, label, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=bool(config["mixed_precision"]) and device.type == "cuda",
            ):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            seen += len(frame)
            loss_sum += float(loss.detach().cpu()) * len(frame)
            if seen % 1_000_000 < len(frame):
                print(f"epoch={epoch + 1} 已训练 {seen:,} 行")

        valid_y, valid_p, _ = predict_frames(
            model,
            iter_day_frames(dataset["processed_dir"], [split.valid_day], columns, batch_rows),
            features,
            buckets,
            label,
            device,
            max_rows=int(config["max_valid_rows"]) if config.get("max_valid_rows") else None,
        )
        valid_metrics = binary_metrics(valid_y, valid_p)
        epoch_report = {
            "epoch": epoch + 1,
            "train_rows": seen,
            "train_logloss_proxy": loss_sum / max(seen, 1),
            "valid_metrics": valid_metrics,
        }
        epoch_reports.append(epoch_report)
        print(json.dumps(epoch_report, ensure_ascii=False))
        if valid_metrics["logloss"] < best_valid_loss:
            best_valid_loss = float(valid_metrics["logloss"])
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("没有可保存的 best checkpoint。")
    model.load_state_dict(best_state)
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
    test_y, test_p, prediction_parts = predict_frames(
        model,
        iter_day_frames(dataset["processed_dir"], [split.test_day], eval_columns, batch_rows),
        features,
        buckets,
        label,
        device,
        keep_columns=eval_columns,
    )
    test_metrics = binary_metrics(test_y, test_p)
    pd.concat(prediction_parts, ignore_index=True).to_parquet(
        output / "test_predictions.parquet", index=False
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "features": features,
            "model_config": {
                key: config[key]
                for key in ("num_buckets", "embedding_dim", "hidden_dims", "dropout")
            },
            "label": label,
            "split": split,
        },
        output / "deepfm.pt",
    )
    report = {
        "model": "Hash-Embedding DeepFM",
        "device": str(device),
        "split": {
            "train_days": list(split.train_days),
            "valid_day": split.valid_day,
            "test_day": split.test_day,
        },
        "epochs": epoch_reports,
        "test_metrics_uncalibrated": test_metrics,
        "warning": "DeepFM 概率尚未单独校准；若用于 bidder，必须仅在 validation 上拟合校准器。",
    }
    (output / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
