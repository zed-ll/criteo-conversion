#!/usr/bin/env python3
"""Write the Criteo conversion experiment audit report and data manifest.

Reads the real raw audit report and existing model summaries. It never fills
in integrity counts or model metrics that were not present in those artifacts.
"""
import hashlib
import json
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ads_project.config import load_yaml  # noqa: E402

RAW = Path("data/raw/criteo_attribution_dataset.tsv.gz")
CONFIG = Path("configs/dataset.yaml")
AUDIT = Path("artifacts/audit/raw_audit.json")
FINAL = Path("artifacts/reports/final_multi_day_metrics.json")


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"缺少必要产物：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    config = load_yaml(CONFIG)
    audit = read_json(AUDIT)
    summary = read_json(FINAL)
    required_audit_keys = {
        "rows_scanned",
        "is_full_scan",
        "timestamp_monotonic_violations",
        "attribution_without_conversion",
        "conversion_timestamp_consistency_violations",
        "conversion_timestamp_before_impression",
        "failures",
    }
    missing_audit_keys = sorted(required_audit_keys - set(audit))
    if missing_audit_keys:
        raise RuntimeError(
            "raw_audit.json 缺少新的完整性字段："
            f"{missing_audit_keys}。请用更新后的 audit.py 重跑 02_audit_data.sh。"
        )
    if audit["is_full_scan"] is not True:
        raise RuntimeError("raw_audit.json 不是全量扫描结果，拒绝写最终审计报告。")
    if audit["failures"]:
        raise RuntimeError("raw_audit.json 记录了未通过的检查，拒绝写最终审计报告：" + "；".join(audit["failures"]))

    sha = hashlib.sha256()
    with RAW.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            sha.update(block)
    actual_sha = sha.hexdigest()
    expected_sha = str(config.get("raw_sha256", "")).strip().lower()
    if expected_sha and expected_sha != actual_sha:
        raise RuntimeError(f"raw SHA256 不一致：期望 {expected_sha}，实际 {actual_sha}")

    integrity = {
        "is_full_scan": audit["is_full_scan"],
        "rows_scanned": audit["rows_scanned"],
        "distinct_campaigns_scanned": audit.get("distinct_campaigns_scanned"),
        "timestamp_monotonic_violations": audit["timestamp_monotonic_violations"],
        "attribution_without_conversion": audit["attribution_without_conversion"],
        "conversion_timestamp_consistency_violations": audit[
            "conversion_timestamp_consistency_violations"
        ],
        "conversion_timestamp_before_impression": audit[
            "conversion_timestamp_before_impression"
        ],
        "failures": audit["failures"],
    }
    manifest = {
        "dataset": "Criteo Attribution Modeling for Bidding Dataset",
        "license": "CC BY-NC-SA 4.0",
        "official_landing_page": "https://ailab.criteo.com/criteo-attribution-modeling-bidding-dataset/",
        "original_official_link_status_2026_12_16": (
            "go.criteo.net/criteo-research-attribution-dataset.zip returns 404 (http and https); "
            "the official Criteo Hugging Face organization copy was used."
        ),
        "source_repo": "criteo/criteo-attribution-dataset",
        "source_revision_sha": config.get("source_revision"),
        "source_url": config.get("source_url"),
        "source_host": urllib.parse.urlparse(str(config.get("source_url", ""))).netloc,
        "raw_file": str(RAW),
        "raw_file_size_bytes": RAW.stat().st_size,
        "raw_file_sha256": actual_sha,
        "configured_raw_sha256": config.get("raw_sha256"),
        "audit_report": str(AUDIT),
        "integrity_checks": integrity,
    }
    out = Path("artifacts/reports/data_source_manifest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    lr = summary["models"]["lr_calibrated"]
    deepfm = summary["models"]["deepfm_uncalibrated"]

    md = f"""# Criteo 转化预测实验审计报告（2026-12-16）

## 数据与来源

- 数据集：Criteo Attribution Modeling for Bidding（CC BY-NC-SA 4.0）。
- 官方原下载链接 `go.criteo.net/criteo-research-attribution-dataset.zip` 已失效（http/https 均 404）。
- 实际来源：Criteo 官方 Hugging Face 组织仓库 `criteo/criteo-attribution-dataset`，
  revision `{manifest['source_revision_sha']}`，source host `{manifest['source_host']}`。
- 原始文件 `{manifest['raw_file']}`：{manifest['raw_file_size_bytes']} 字节，
  SHA256 `{manifest['raw_file_sha256']}`。
- 该 HF 副本比官方原始 TSV 多一行 22 列 header（`has_header: true`）。
- 完整 manifest：`artifacts/reports/data_source_manifest.json`。

## 数据完整性（来自 raw audit）

- 扫描行数：{integrity['rows_scanned']:,}
- 扫描到的 campaign 数：{integrity['distinct_campaigns_scanned']}
- timestamp 倒序：{integrity['timestamp_monotonic_violations']}
- attribution=1 但 conversion=0：{integrity['attribution_without_conversion']}
- conversion/conversion_timestamp 不一致：{integrity['conversion_timestamp_consistency_violations']}
- conversion_timestamp 早于展示时间：{integrity['conversion_timestamp_before_impression']}
- 审计失败项：{integrity['failures'] or '无'}

## 模型与协议

- 数据为 30 天历史展示日志；每个 test day 使用其前 21 天重新训练，其中最后一天作
  validation，再在 test day 上评测。
- Hash-LR 使用 HashingVectorizer + SGDClassifier(log_loss)，是 LR-like 流式基线，
  不是精确 FTRL 实现。
- DeepFM 是 Hash-Embedding 实现，输出概率未单独校准。
- 特征白名单仅含展示时刻已知字段（campaign、cat1-9、hour_of_day、day_of_week）。
- 转化标签具有 30 天观察窗口；本轮结果没有额外做标签成熟度截断。对 test day=d，
  训练/validation 标签最晚要到 d+29 才完全可见，因此这是回顾性、标签完整评估，
  不是在线式 prequential，也不能当作第 d 天可上线模型。
- `conversion=1` 表示曝光后 30 天内用户发生过转化，不要求最后一次点击；一次转化
  会让此前窗口内多条曝光成为正例，行级指标会重复计数。
- 当前数据只有约 30 天，无法构造标签成熟后的滚动训练/验证窗口。

## 冻结窗口结果（day 23–28，均值±std）

| 模型 | ROC-AUC | PR-AUC | LogLoss | Brier | ECE(20) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hash-LR（validation 校准后） | {lr['ROC-AUC']['mean']:.4f} ± {lr['ROC-AUC']['std']:.4f} | {lr['PR-AUC']['mean']:.4f} ± {lr['PR-AUC']['std']:.4f} | {lr['LogLoss']['mean']:.4f} ± {lr['LogLoss']['std']:.4f} | {lr['Brier']['mean']:.4f} ± {lr['Brier']['std']:.4f} | {lr['ECE(20)']['mean']:.4f} ± {lr['ECE(20)']['std']:.4f} |
| Hash-Embedding DeepFM（未校准） | {deepfm['ROC-AUC']['mean']:.4f} ± {deepfm['ROC-AUC']['std']:.4f} | {deepfm['PR-AUC']['mean']:.4f} ± {deepfm['PR-AUC']['std']:.4f} | {deepfm['LogLoss']['mean']:.4f} ± {deepfm['LogLoss']['std']:.4f} | {deepfm['Brier']['mean']:.4f} ± {deepfm['Brier']['std']:.4f} | {deepfm['ECE(20)']['mean']:.4f} ± {deepfm['ECE(20)']['std']:.4f} |

## 结论边界

- 以上全部为离线评估指标；不得表述为线上 ROI、GMV、因果增益或 A/B 实验结果。
- AUC / PR-AUC 可用于比较排序能力；LogLoss、Brier、ECE 受校准状态影响。
- DeepFM 相对 LR 的 AUC 提升很小，不应夸大深度模型的收益。
"""
    out_md = Path("artifacts/reports/experiment_audit_report.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")
    print("已写入", out, "与", out_md)


if __name__ == "__main__":
    main()
