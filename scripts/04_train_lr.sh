#!/usr/bin/env bash
# 示例：bash scripts/04_train_lr.sh --test-day 22
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
cd "$ROOT"

python -m ads_project.train_lr \
  --dataset-config configs/dataset.yaml \
  --feature-contract configs/feature_contract.yaml \
  --train-config configs/lr_baseline.yaml \
  "$@"
