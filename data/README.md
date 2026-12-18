# 数据目录说明

仓库不含 Criteo 原始日志、处理后的 Parquet、任何模型预测或实验结果。

- data/raw/：由 scripts/01_download_data.sh 下载并原子保存的官方原始 TSV.GZ。
- data/processed/：由 scripts/03_prepare_parquet.sh 生成的按 day 分区 Parquet。

数据来源变更记录（2026-12-16）：官方页面原下载入口
`go.criteo.net/criteo-research-attribution-dataset.zip` 已失效（http/https 均 404）。
`configs/dataset.yaml` 现指向 Criteo 官方 Hugging Face 组织仓库
`criteo/criteo-attribution-dataset`（revision
`904188a63cbad78bee43cd26ff5ee4ac77903986`，2024-03-28）中的同一原始文件。
默认从官方 `huggingface.co` 源下载；如果主机无法直连，可通过 `--url` 或
`CRITEO_SOURCE_URL` 使用同 revision 的镜像。该副本比官方原始 TSV 多一行 22 列
header（已在 dataset.yaml 配置 `has_header: true`）。实际文件 SHA256 与完整性审计
结果在运行时写入 `artifacts/reports/data_source_manifest.json`。

先阅读 configs/dataset.yaml 中的 URL、revision 与许可说明。服务器运行版本的
`raw_sha256` 已写入配置并在下载时强制校验；完整性审计结果在运行时写入
`artifacts/reports/data_source_manifest.json`。不要将原始数据或包含 uid 的衍生
文件提交到代码仓库。处理脚本检测到已有 Parquet 分片会停止，以防重跑时混入旧分片。
