#!/usr/bin/env bash
# 在 Parquet 转换前检查官方 TSV 的 22 列顺序、二元标签和 timestamp 单调性。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
cd "$ROOT"

python -m ads_project.audit --config configs/dataset.yaml --output artifacts/audit/raw_audit.json "$@"
