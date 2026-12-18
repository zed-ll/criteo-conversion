#!/usr/bin/env python3
"""Aggregate real per-day LR / DeepFM metrics into a final report.

Reads only existing JSON artifacts produced by scripts 04/05 for test days
22..28; never fills in numbers that were not produced by a real run.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def read_json(path: Path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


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
            "retrospective time-rolling protocol: train=[d-21,d-1), valid=d-1, test=d. "
            "Hyperparameters fixed during the verification day; days 23-28 are the "
            "frozen consecutive test window. All values are offline metrics from "
            "real runs, never online ROI. Conversion labels are final 30-day-window "
            "outcomes; no extra label-maturity truncation was applied."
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
        "本报告只汇总真实运行产物。day 22 用于确认全部超参数与链路，23-28 为冻结连续测试窗口；",
        "所有数字均为离线指标，不是线上 ROI、因果增益或 A/B 结果。",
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
            "- 所有数字均为离线滚动回测指标，不是线上 ROI、因果效果或 A/B 结果。",
            "",
        ]
    )
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"已写入 {out_json} 与 {out_md}")


if __name__ == "__main__":
    main()
