# Criteo 转化预测结果证据

## 文件

- `per_day/lr/test_day=XX/metrics.json`：逐日 Hash-LR 指标（day 22–28）；
- `per_day/deepfm/test_day=XX/metrics.json`：逐日 DeepFM 指标（day 22–28）；
- `final_multi_day_metrics.json`：按 day 23–28 汇总的描述性均值、标准差（ddof=0）和逐日值；
- `raw_audit.json`：由当前 `audit.py` 于 2026-12-18 全量扫描生成的审计输出（16,468,027 行；
  22 列 schema、二元标签、时间单调、`attribution ⊆ conversion`、`conversion_timestamp`
  一致性和转化时间检查均通过）。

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
用剩余天数生成“完整窗口均值”。它还会校验每个 metrics 的 `split.test_day`、
`split.valid_day`、`split.train_days`，以及同一 test day 两个模型的 `rows` 和
`positive_rate` 是否一致。

## 说明

- 当前结果只包含 LR / DeepFM 两个转化模型，不包含归因、replay 或 AEU；
- LR 的概率经过 validation Platt 校准，DeepFM 未单独校准，因此概率指标不作同条件比较；
- 转化标签为 30 天观察窗口的最终结果；训练/validation 标签在 test day 时尚未成熟，
  因此这是**回顾性、标签完整（label-complete）**评估，不是在线式 prequential，也不能
  当作第 d 天可上线模型的证据；
- 数据只有约 30 天，无法构造标签成熟后的滚动训练/验证窗口；
- `conversion=1` 表示曝光后 30 天内用户发生过转化，一次转化会让此前窗口内的多条曝光
  成为正例；AUC/PR-AUC 按曝光行计算，同行相关的置信区间尚未做；
- 均值 ± 标准差只是冻结日上的描述性统计（std 使用 ddof=0），不是置信区间；
- 逐日指标 JSON 与原始运行日志保留自服务器；仓库不包含原始数据、模型权重或
  row-level 预测。
