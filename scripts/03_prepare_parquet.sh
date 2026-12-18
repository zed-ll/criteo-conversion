#!/usr/bin/env bash
# 流式转换，避免将约千万行 TSV 一次读入内存。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
cd "$ROOT"

python -m ads_project.prepare --config configs/dataset.yaml --output artifacts/prepare/prepare_report.json "$@"
