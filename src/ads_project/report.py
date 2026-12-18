"""将真实运行产物整理为可审计的 Markdown 报告。

报告器只读取已经存在的 JSON 产物，不会为缺失阶段填入默认指标。当前项目只
包含 Hash-LR 与 DeepFM 两个转化预测模型；所有指标均为回顾性离线评估指标。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any] | None:
    """安全读取一个可选 JSON 文件；文件不存在时返回 None。"""

    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"期望 JSON object，实际得到 {type(value).__name__}: {path}")
    return value


def metric_table(name: str, metrics: dict[str, Any] | None) -> list[str]:
    """把模型指标转为一个小表。None 不会伪装成 0。"""

    if metrics is None:
        return [f"- {name}：尚未产生真实运行产物。", ""]
    fields = ["rows", "positive_rate", "roc_auc", "pr_auc", "logloss", "brier", "ece_20"]
    lines = [f"### {name}", "", "| 指标 | 值 |", "| --- | ---: |"]
    for field in fields:
        value = metrics.get(field)
        rendered = "未定义" if value is None else str(value)
        lines.append(f"| {field} | {rendered} |")
    lines.append("")
    return lines


def build_report(
    test_day: int,
    lr: dict[str, Any] | None,
    deepfm: dict[str, Any] | None,
    source_paths: dict[str, Path],
) -> str:
    """构造报告正文；所有结论均明确标记为离线实验。"""

    lines = [
        f"# Criteo 转化预测实验报告：test_day={test_day:02d}",
        "",
        "## 使用前必读",
        "",
        "数据是历史已展示日志；所有转化预测指标都是回顾性离线评估指标，"
        "不能表述为线上 ROI、因果增益或 A/B 实验结果。",
        "",
        "这是事后、标签完整的评估：对 test day=d，训练/validation 使用的 30 天最终标签"
        "最晚要到 d+29 才完全可见，因此不是在线式 prequential，也不能当作第 d 天可上线模型。",
        "",
        "## 产物路径",
        "",
    ]
    for name, path in source_paths.items():
        lines.append(f"- {name}: {path} ({'存在' if path.exists() else '未生成'})")
    lines.extend(["", "## 预测模型", ""])
    lines.extend(metric_table("Hash + SGD LR（validation 校准后 test）", None if lr is None else lr.get("test_metrics_calibrated")))
    lines.extend(metric_table("Hash-Embedding DeepFM（test，概率未单独校准）", None if deepfm is None else deepfm.get("test_metrics_uncalibrated")))
    lines.extend(
        [
            "",
            "AUC / PR-AUC 是排序指标，可用于比较模型区分能力；LogLoss、Brier、ECE "
            "还受校准状态影响。LR 在 validation 上做了 Platt 校准，DeepFM 在当前结果中"
            "未单独校准，因此这两类概率指标不能直接作为同条件结论。",
            "",
            "## 复现检查单",
            "",
            "- [ ] 已保存原始下载 URL、许可确认、SHA256 与 raw audit。",
            "- [ ] 已冻结特征白名单、训练配置和 test day，再查看 test 指标。",
            "- [ ] 已保留逐日模型预测与 metrics，而非只挑选单日最好结果。",
            "- [ ] 对外陈述中将所有指标仅称为离线转化预测结果。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="把已有真实产物汇总为 Markdown 实验报告。")
    parser.add_argument("--test-day", required=True, type=int)
    parser.add_argument("--lr-metrics", default=None)
    parser.add_argument("--deepfm-metrics", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    default_root = Path("artifacts")
    paths = {
        "lr_metrics": Path(args.lr_metrics or default_root / "lr" / f"test_day={args.test_day:02d}" / "metrics.json"),
        "deepfm_metrics": Path(args.deepfm_metrics or default_root / "deepfm" / f"test_day={args.test_day:02d}" / "metrics.json"),
    }
    output = Path(args.output or default_root / "reports" / f"test_day={args.test_day:02d}" / "summary.md")
    output.parent.mkdir(parents=True, exist_ok=True)
    content = build_report(
        args.test_day,
        read_json(paths["lr_metrics"]),
        read_json(paths["deepfm_metrics"]),
        paths,
    )
    output.write_text(content, encoding="utf-8")
    print(f"已写入报告：{output}")


if __name__ == "__main__":
    main()
