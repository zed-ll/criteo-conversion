#!/usr/bin/env python3
"""Aggregate real per-day LR / DeepFM metrics into a final report.

Reads only existing JSON artifacts produced by scripts 04/05 for test days
22..28; never fills in numbers that were not produced by a real run.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def read_json(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_day_split(day: int, model: str, payload: dict) -> dict:
    """防止把旧文件、错日文件或非滚动协议的结果汇总进冻结窗口。"""

    split = payload.get("split")
    if not isinstance(split, dict):
        raise SystemExit(f"day {day}: {model} metrics 缺少 split，拒绝汇总。")
    if split.get("test_day") != day:
        raise SystemExit(
            f"day {day}: {model} metrics 的 split.test_day={split.get('test_day')}，"
            f"与目录 day={day} 不一致。"
        )
    valid_day = split.get("valid_day")
    if valid_day != day - 1:
        raise SystemExit(
            f"day {day}: {model} metrics 的 split.valid_day={valid_day}，"
            f"期望 {day - 1}（test day 前一天）。"
        )
    train_days = split.get("train_days")
    if (
        not isinstance(train_days, list)
        or not train_days
        or any(not isinstance(item, int) for item in train_days)
        or max(train_days) >= valid_day
    ):
        raise SystemExit(
            f"day {day}: {model} metrics 的 split.train_days={train_days!r} "
            "不是落在 validation 之前的训练日集合。"
        )
    return split


def validate_pair(day: int, lr: dict, deepfm: dict) -> None:
    """同一 test day 的两个模型必须使用同一时间切分和同一批样本。"""

    lr_split = validate_day_split(day, "lr", lr)
    deepfm_split = validate_day_split(day, "deepfm", deepfm)
    if lr_split != deepfm_split:
        raise SystemExit(f"day {day}: LR 与 DeepFM 的 split 不一致，拒绝汇总。")

    lr_metrics = lr.get("test_metrics_calibrated")
    deepfm_metrics = deepfm.get("test_metrics_uncalibrated")
    for key in ("rows", "positive_rate"):
        left = None if lr_metrics is None else lr_metrics.get(key)
        right = None if deepfm_metrics is None else deepfm_metrics.get(key)
        if left is None or right is None:
            raise SystemExit(
                f"day {day}: LR/DeepFM test metrics 缺少 {key}，无法确认样本一致。"
            )
        if key == "rows":
            if int(left) != int(right):
                raise SystemExit(
                    f"day {day}: LR 与 DeepFM 的 test rows 不一致：{left} vs {right}"
                )
        elif not math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12):
            raise SystemExit(
                f"day {day}: LR 与 DeepFM 的 positive_rate 不一致：{left} vs {right}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="artifacts")
    parser.add_argument("--days", type=int, nargs="+", default=list(range(22, 29)))
    parser.add_argument("--verification-day", type=int, default=22)
    parser.add_argument("--out-json", default="artifacts/reports/final_multi_day_metrics.json")
    parser.add_argument("--out-md", default="artifacts/reports/final_multi_day_report.md")
    args = parser.parse_args()

    root = Path(args.root)
    days = sorted(args.days)
    if days != list(range(days[0], days[-1] + 1)):
        raise SystemExit(f"days 必须是连续窗口，收到：{days}")
    if args.verification_day not in days:
        raise SystemExit(
            f"verification day {args.verification_day} 不在汇总 days={days} 中。"
        )
    rows = []
    missing = []
    for day in days:
        tag = f"test_day={day:02d}"
        lr = read_json(root / "lr" / tag / "metrics.json")
        deepfm = read_json(root / "deepfm" / tag / "metrics.json")
        lr_metrics = (lr or {}).get("test_metrics_calibrated")
        deepfm_metrics = (deepfm or {}).get("test_metrics_uncalibrated")
        if lr_metrics is None:
            missing.append(f"day {day}: 缺少 lr test_metrics_calibrated")
        if deepfm_metrics is None:
            missing.append(f"day {day}: 缺少 deepfm test_metrics_uncalibrated")
        # 只要两个模型都存在，就在汇总前检查时间切分与样本一致性；
        # 缺失的模型仍由下面的 missing 检查统一报错。
        if lr is not None:
            validate_day_split(day, "lr", lr)
        if deepfm is not None:
            validate_day_split(day, "deepfm", deepfm)
        if lr is not None and deepfm is not None:
            validate_pair(day, lr, deepfm)
        rows.append(
            {
                "day": day,
                "lr": lr_metrics,
                "deepfm": deepfm_metrics,
            }
        )
    if missing:
        raise SystemExit(
            "缺少必需的逐日模型结果，拒绝生成不完整窗口汇总：\n" + "\n".join(missing)
        )

    frozen = [r for r in rows if r["day"] != args.verification_day]
    if not frozen:
        raise SystemExit("验证日之外没有冻结测试日，无法生成汇总。")

    def mean_metric(getter):
        values = [getter(r) for r in frozen if getter(r) is not None]
        if not values:
            return None
        return float(np.mean(values))

    def std_metric(getter):
        values = [getter(r) for r in frozen if getter(r) is not None]
        if not values:
            return None
        return float(np.std(values))

    fields = [
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("logloss", "LogLoss"),
        ("brier", "Brier"),
        ("ece_20", "ECE(20)"),
    ]
    summary = {
        "protocol": (
            "retrospective label-complete rolling-origin protocol: train=[d-21,d-1) "
            "(20 days), valid=d-1, test=d. Training/validation labels are final "
            "30-day-window outcomes and become fully observable only around d+29, "
            "so this is not an online prequential evaluation and must not be read "
            "as a day-d deployable model; no label-maturity truncation was applied. "
            "Day 22 is the non-frozen pipeline verification day; days 23-28 are the "
            "frozen consecutive test window. All values are offline metrics "
            "from real runs, never online ROI. conversion=1 means a conversion "
            "occurred within 30 days after the impression (not attribution to this "
            "impression); row-level metrics count repeated impressions of the same "
            "converting user. mean/std are descriptive across frozen days (std uses "
            "ddof=0), not a confidence interval."
        ),
        "verification_day": args.verification_day,
        "frozen_test_days": [r["day"] for r in frozen],
        "models": {},
    }
    for model, getter in (
        ("lr_calibrated", lambda r: r["lr"]),
        ("deepfm_uncalibrated", lambda r: r["deepfm"]),
    ):
        summary["models"][model] = {
            name: {
                "mean": mean_metric(lambda r, g=getter, f=f: (g(r) or {}).get(f)),
                "std": std_metric(lambda r, g=getter, f=f: (g(r) or {}).get(f)),
                "daily": {str(r["day"]): ((getter(r) or {}).get(f)) for r in rows},
            }
            for f, name in fields
        }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Criteo 转化预测多天冻结窗口最终报告",
        "",
        "本报告只汇总真实运行产物。day 22 用于确认链路与配置，23-28 为冻结连续测试窗口；",
        "所有数字均为离线指标，不是线上 ROI、因果增益或 A/B 结果。",
        "",
        "本报告是**回顾性、标签完整（label-complete）**的滚动评估：对 test day=d，",
        "训练/validation 标签最晚要到 d+29 才完全可见，因此不是在线式 prequential，",
        "也不能当成第 d 天可上线模型的证据。当前数据只有约 30 天，无法构造标签成熟后的",
        "训练/验证窗口；本项目没有做标签成熟度截断。",
        "",
        f"- 验证日：day {args.verification_day}",
        f"- 冻结测试日：{[r['day'] for r in frozen]}",
        "",
        "## 逐日模型指标",
        "",
        "| day | LR ROC-AUC | LR LogLoss | LR ECE20 | DeepFM ROC-AUC | DeepFM LogLoss | DeepFM ECE20 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lr = r["lr"] or {}
        df = r["deepfm"] or {}
        lines.append(
            "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                r["day"],
                lr.get("roc_auc", float("nan")),
                lr.get("logloss", float("nan")),
                lr.get("ece_20", float("nan")),
                df.get("roc_auc", float("nan")),
                df.get("logloss", float("nan")),
                df.get("ece_20", float("nan")),
            )
        )
    lines.extend(["", "## 冻结窗口均值", "", "| 指标 | LR 校准后均值±std | DeepFM 未校准均值±std |", "| --- | ---: | ---: |"])
    for f, name in fields:
        lr_m = summary["models"]["lr_calibrated"][name]
        df_m = summary["models"]["deepfm_uncalibrated"][name]
        lines.append(
            f"| {name} | {lr_m['mean']:.4f} ± {lr_m['std']:.4f} | {df_m['mean']:.4f} ± {df_m['std']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 边界声明",
            "",
            "- LR 概率经 validation 上的 Platt 校准；DeepFM 概率未单独校准。",
            "- AUC / PR-AUC 可用于比较排序能力；LogLoss、Brier、ECE 受校准状态影响。",
            "- `conversion=1` 表示曝光后 30 天内用户发生过转化；一次转化会让此前窗口内的多条曝光成为正例。",
            "- 指标按曝光行计算，同一用户/同一转化的多条行相关；均值和标准差只是跨天描述性统计（std 使用 ddof=0），不是置信区间。",
            "- 所有数字均为离线评估指标，不是线上 ROI、因果效果或 A/B 结果。",
            "",
        ]
    )
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"已写入 {out_json} 与 {out_md}")


if __name__ == "__main__":
    main()
