# Criteo 转化预测结果证据

## 文件

- `per_day/lr/test_day=XX/metrics.json`：逐日 Hash-LR 指标（day 22–28）；
- `per_day/deepfm/test_day=XX/metrics.json`：逐日 DeepFM 指标（day 22–28）；
- `final_multi_day_metrics.json`：按 day 23–28 汇总的均值、标准差和逐日值；
- `raw_audit.json`：服务器原始审计输出（全量 16,468,027 行）。

数据源：`criteo/criteo-attribution-dataset`，revision
`904188a63cbad78bee43cd26ff5ee4ac77903986`；服务器原始文件 SHA256
`94ac7a465564349bc7ba008602211d5990a3c53cc133abc0aadef61ea2391a98`。

## 汇总方式

```bash
python scripts/aggregate_multi_day.py \
  --root docs/results/ads/per_day \
  --days 22 23 24 25 26 27 28 \
  --verification-day 22 \
  --out-json docs/results/ads/final_multi_day_metrics.json \
  --out-md docs/results/ads/final_multi_day_report.md
```

该脚本要求 7 天、两个模型的逐日结果全部存在；缺少任意一天会直接失败，不会静默地
用剩余天数生成“完整窗口均值”。

## 说明

- 当前结果只包含 LR / DeepFM 两个转化模型，不包含归因、replay 或 AEU；
- LR 的概率经过 validation Platt 校准，DeepFM 未单独校准，因此概率指标不作同条件比较；
- 转化标签为 30 天观察窗口的事后最终结果，因此这是回顾性离线回测；
- 逐日指标 JSON 与原始运行日志保留自服务器；仓库不包含原始数据、模型权重或
  row-level 预测。
