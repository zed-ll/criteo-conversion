#!/usr/bin/env bash
# 下载前请自行确认官方页面的许可、URL 和可选 SHA256。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
cd "$ROOT"

python -m ads_project.download --config configs/dataset.yaml "$@"
