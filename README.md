# Criteo 转化预测：回顾性滚动评估（Hash-LR + DeepFM）

> 基于 Criteo 约 30 天真实展示日志的离线转化预测实验。项目只做转化建模和离线
> 评估，不做线上出价、ROI 推断或 A/B 结论。转化标签是展示后 30 天观察窗的
> 最终结果，因此这是回顾性（retrospective）、标签完整（label-complete）的评估，
> 不是在线式 prequential 估计，也不能直接当作第 d 天可上线的模型。

## 读前必读：标签与时序

- 预测目标是 `P(conversion=1 | 展示时已知特征)`。按官方定义，`conversion=1`
  表示**这次曝光之后的 30 天内，用户发生过转化**；这不要求这次曝光是 last click，
  也不等于“这次曝光带来了转化”。一次转化会让此前窗口内的多条曝光都成为正例。
- 对 test day = d，本项目用 `[d-21, d-1)` 的**最终标签**训练、`d-1` 做 validation、
  `d` 做 test。但训练/validation 标签最晚要到 `d+29` 才完全可见，因此这是
  **事后、标签完整的回顾性评估**，不是“第 d 天训练并上线”的模拟。
- 当前数据只有约 30 天展示日志。严格在线滚动协议需要把训练窗口整体后移至少 30 天；
  对本文的 test day 22–28 而言，这样的训练窗口在数据中不存在。
- 行级指标把每一次曝光作为样本；同一用户/同一转化的多条正例高度相关。报告中的
  `均值 ± 标准差` 是冻结日上的描述性统计（标准差使用 ddof=0），不是置信区间。

## 服务器实测结果（2026-12-16）

环境：RTX 4080 SUPER 32GB / PyTorch 2.8；官方 Criteo 数据
16,468,027 行、675 个 campaign（数据源与 SHA256 见下文）。

协议：每个 test day 用其前 21 天（前 20 天训练 + 最后 1 天 validation）的
**最终标签**训练/校准，再在 test day 上评测；day 22 用于确认链路，
**day 23–28 为冻结连续测试窗口**。下表为冻结日上的描述性均值 ± 标准差（ddof=0），
不是置信区间；结果口径是事后标签完整评估，不是第 d 天可上线模型。

排序指标：

| 模型 | ROC-AUC | PR-AUC |
| --- | ---: | ---: |
| Hash-LR（validation 校准后） | 0.8365±0.0016 | 0.2630±0.0062 |
| Hash-Embedding DeepFM（未校准） | 0.8451±0.0013 | 0.2793±0.0049 |

概率指标（仅作记录；LR 已校准，DeepFM 未校准，因此不作同条件比较）：

| 模型 | LogLoss | Brier | ECE(20) |
| --- | ---: | ---: | ---: |
| Hash-LR | 0.1517±0.0035 | 0.0396±0.0011 | 0.0036±0.0014 |
| Hash-Embedding DeepFM | 0.1492±0.0036 | 0.0392±0.0011 | 0.0028±0.0006 |

- 特征仅使用展示时刻已知字段：`campaign`、`cat1`–`cat9`、`hour_of_day`、
  `day_of_week`；`uid`、`conversion`、`click`、`cost`、`cpo` 等后验字段不进入模型。
- 在这个离线协议和当前配置下，DeepFM 的 ROC-AUC 比 LR 高约 0.009；只有 6 个冻结日
  且训练窗口重叠，不能据此做显著性结论，也不代表线上收益。
- 全部指标都是离线评估指标，不是线上 ROI、因果增益或 A/B 结果。

![Day 23–28 排序指标均值与标准差](docs/figures/ads_ranking_summary.png)

图：day 23–28 排序指标描述性均值 ± 标准差（ddof=0，不是置信区间；Hash-LR 与未单独校准的 DeepFM）。

![Day 23–28 逐日排序指标](docs/figures/ads_daily_ranking.png)

图：day 23–28 逐日 ROC-AUC / PR-AUC。

## 1. 项目目标

完成如下离线实验链路：

1. 下载并审计官方 Criteo 原始 TSV；
2. 流式转换为按天分区的 Parquet；
3. 按展示日滚动训练 Hash + SGD Logistic Regression 基线；
4. 在同一时间协议下训练 PyTorch DeepFM；
5. 在冻结测试窗口报告 ROC-AUC、PR-AUC、LogLoss、Brier、ECE；
6. 产出可追溯的 JSON / Markdown 报告。

不做归因建模或出价策略，也不把历史日志的回顾性评估包装成线上收益。

## 2. 数据来源与边界

- 数据集：Criteo Attribution Modeling for Bidding Dataset，CC BY-NC-SA 4.0。
- 官方原下载入口 `go.criteo.net/criteo-research-attribution-dataset.zip` 已失效；
  当前使用 Criteo 官方 Hugging Face 组织的同一原始文件：
  - 仓库：`criteo/criteo-attribution-dataset`
  - 固定 revision：`904188a63cbad78bee43cd26ff5ee4ac77903986`
  - 文件：`criteo_attribution_dataset.tsv.gz`
  - 服务器原始文件 SHA256：`94ac7a465564349bc7ba008602211d5990a3c53cc133abc0aadef61ea2391a98`
- 当前配置默认使用官方 Hugging Face 源并强制校验 `raw_sha256`；无法直连时可用
  `--url` 或 `CRITEO_SOURCE_URL` 切换同 revision 镜像。下载代码仍保留对历史 ZIP
  入口的安全解包兼容。
- HF 副本比官方原始 TSV 多一行 22 列 header，配置为 `has_header: true`。
- 当前 `audit.py` 的全量审计（2026-12-18 复核；16,468,027 行、675 个 campaign）已通过并输出到
  `docs/results/ads/raw_audit.json`：22 列 schema、二元标签、时间单调、
  `attribution ⊆ conversion`、`conversion_timestamp` 一致性，以及转化时间不早于展示时间
  均未发现违反项。
- 原始审计输出同时包含 `daily_rows`/`daily_conversions`，用于核对每日样本量与标签计数。
- 仓库不包含原始数据、Parquet、模型权重或 row-level 预测文件；聚合结果证据见
  [`docs/results/ads/`](docs/results/ads/)。

## 3. 目录

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── docs/
│   ├── results/ads/           # 服务器逐日指标与审计
│   └── figures/               # 结果图
├── configs/
│   ├── dataset.yaml
│   ├── feature_contract.yaml
│   ├── lr_baseline.yaml
│   └── deepfm.yaml
├── scripts/
│   ├── 00_preflight.sh
│   ├── 01_download_data.sh
│   ├── 02_audit_data.sh
│   ├── 03_prepare_parquet.sh
│   ├── 04_train_lr.sh
│   ├── 05_train_deepfm.sh
│   ├── 06_make_report.sh
│   ├── 07_serve_lr.sh
│   ├── aggregate_multi_day.py
│   └── write_experiment_audit.py
├── src/ads_project/
├── tests/
├── data/
├── artifacts/
└── requirements.txt
```

## 4. 服务器执行顺序

```bash
# 在仓库根目录执行
conda create -n ads python=3.10 -y
conda activate ads
pip install -r requirements.txt

bash scripts/00_preflight.sh
bash scripts/01_download_data.sh
bash scripts/02_audit_data.sh
bash scripts/03_prepare_parquet.sh
pytest -q

# 先跑链路验证日
bash scripts/04_train_lr.sh --test-day 22
bash scripts/05_train_deepfm.sh --test-day 22
bash scripts/06_make_report.sh --test-day 22

# 用较早日期确认超参数后，再连续跑测试窗口
for d in 23 24 25 26 27 28; do
  bash scripts/04_train_lr.sh --test-day "$d"
  bash scripts/05_train_deepfm.sh --test-day "$d"
  bash scripts/06_make_report.sh --test-day "$d"
done

# 汇总 day 22–28；缺少任意一天的 LR/DeepFM 结果会直接报错
python scripts/aggregate_multi_day.py
python scripts/write_experiment_audit.py

# 可选：本地 LR 打分接口（默认只监听 127.0.0.1，无鉴权）
bash scripts/07_serve_lr.sh --test-day 22
```

## 5. 时间协议与标签成熟度

对于 test day = d：

```text
train = [d - 21, d - 1)   # 20 天
valid = d - 1              # 1 天
test  = d
```

- 每个 test day 都重新训练，属于按展示日滚动的**回顾性、标签完整**评估，不是静态测试集；
- 按设计，超参数/配置应在冻结测试窗口之前确定，不能根据测试日挑最好的一天；
- `train_window_days=21` 指 test day 之前的整个窗口：20 天训练 + 最后 1 天 validation；
- 对 test day = d，训练和 validation 使用展示后 30 天的最终标签；这些标签最晚要到
  `d+29` 才完全可见，因此本结果不能当作在线式 prequential 估计，也不能当作第 d 天
  可上线模型；
- 当前数据只有约 30 天，无法为 test day 22–28 构造“标签成熟后再训练”的窗口；若要评估
  延迟反馈上线协议，需要更长的历史数据，并按预测截止时间截断或延迟标签。

## 6. 特征契约

默认 conversion 模型只允许：

- `campaign`
- `cat1`–`cat9`
- `hour_of_day`
- `day_of_week`

其中 `hour_of_day`、`day_of_week` 由当前展示时间派生。禁止输入项包括 `uid`、
`conversion`、`conversion_timestamp`、`conversion_id`、`attribution`、`click`、
`click_pos`、`click_nb`、`cost`、`cpo`、`time_since_last_click` 等展示后才可知的字段。
规则在 `configs/feature_contract.yaml` 和 `src/ads_project/contracts.py` 中强制检查。

## 7. 实现说明

- `train_lr.py`：`HashingVectorizer + SGDClassifier(loss="log_loss")`，流式训练；
  validation 上拟合 Platt 校准器。它是 LR-like 基线，不是精确 FTRL 实现。
- `train_deepfm.py`：Hash-Embedding DeepFM，按 validation LogLoss 选择 best state；
  当前测试输出概率未单独校准。
- `audit.py`：分块检查 22 列 schema、二元标签、时间单调、`attribution ⊆ conversion`、
  `conversion_timestamp` 一致性，以及转化时间不能早于展示时间。
- `features.py`：类别值统一规范化后再生成 token/bucket（整数型浮点按整数处理），避免
  pandas 分块 dtype 推断或服务端输入类型造成训练/服务特征不一致。
- `download.py`：直链下载和 ZIP 兼容路径都使用 `raw_sha256` 强制校验；只允许提取
  指定数据成员，拒绝路径穿越和符号链接。

## 8. 已知局限

- 转化标签是展示后 30 天窗口的最终结果；训练/validation 标签在 test day 时尚未成熟，
  本项目没有按预测截止时间做成熟度截断，因此只能作为**回顾性评估**，不是在线式估计；
- 数据只有约 30 天展示日志，无法构造标签成熟后的滚动训练/验证窗口；
- `conversion=1` 是“用户未来 30 天内发生过转化”，一次转化会让此前窗口内的多条曝光
  成为正例；行级 AUC/PR-AUC 会把同一用户/同一转化的相关行当独立样本，当前没有按
  `uid`/`conversion_id` 做聚类置信区间；
- 6 个冻结日的均值 ± 标准差只是描述性统计（std 使用 ddof=0），不是置信区间；
- 特征只有 campaign、类目和展示时间，`uid` 未使用，表达能力有限；
- LR 是 LR-like 基线，不是论文级 FTRL；
- DeepFM 的概率校准未单独完成，因此概率指标与 LR 不是完全同条件比较；
- 深度模型相对线性基线的 AUC 增益（约 +0.009）未做配对显著性检验；
- 训练/测试均在历史已展示样本上，不能回答线上因果或反事实问题。

## 9. 后续工作（未纳入当前结果）

- **LCB / FCB / Attribution-aware Bidding**：当前项目只做转化概率预测。要比较
  last-click（LCB）、first-click（FCB）和归因感知出价（AB），需要先根据
  `click_pos`、`click_nb`、`attribution` 构造各自监督标签，分别训练和校准模型，
  再在统一 replay 协议下加入 no-bid / bid-all 等基线，并按天做配对 bootstrap
  置信区间。
- **完整归因时间线**：当前仓库不含归因 λ 拟合、replay 或 AEU 实现。后续可按
  `conversion_id` 重建转化路径，拟合指数衰减参数，并明确区分 LCB、FCB 和
  attribution-aware 三种口径。
- **AEU 评估**：AEU 需要所有策略在同一批历史曝光和同一成本口径下比较，并报告
  no-bid、bid-all 等基线；否则只能作为描述性离线 proxy，不能写成线上 ROI。
- **标签成熟度与 DeepFM 校准**：在更长的历史数据上，按预测截止时间截断延迟转化标签
  （或只使用 `d-30` 以前的成熟标签），并用 validation 对 DeepFM 做与 LR 同口径的
  概率校准，再比较 LogLoss / Brier / ECE；当前数据时长不足以构造该协议。
- **用户级/事件级评估**：在预测输出中保留 `uid`/`conversion_id`，按用户或转化做
  cluster bootstrap 与事件级指标，避免行级指标的重复计数；当前结果未包含这些统计。
- **用户侧特征**：当前未使用 `uid`。后续可研究安全的用户 ID hash embedding 和严格
  因果的用户历史统计，但必须防止未来信息泄漏和高基数冷启动问题。

## 10. License

本仓库代码使用 [MIT License](LICENSE)；Criteo 数据遵循其 CC BY-NC-SA 4.0 许可。
