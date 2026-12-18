#!/usr/bin/env bash
# 本地/内网演示：bash scripts/07_serve_lr.sh --test-day 22
# 生产环境必须另行完成鉴权、监控、限流、模型版本和隐私评审。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
cd "$ROOT"

TEST_DAY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --test-day)
      TEST_DAY="${2:?--test-day 缺少值}"
      shift 2
      ;;
    *)
      echo "不支持的参数: $1。" >&2
      exit 2
      ;;
  esac
done
if [[ -z "$TEST_DAY" ]]; then
  echo "用法: bash scripts/07_serve_lr.sh --test-day 22" >&2
  exit 2
fi
DAY_ID=$(printf '%02d' "$TEST_DAY")
export ADS_LR_BUNDLE="${ADS_LR_BUNDLE:-artifacts/lr/test_day=$DAY_ID/lr_bundle.joblib}"
export ADS_FEATURE_CONTRACT="${ADS_FEATURE_CONTRACT:-configs/feature_contract.yaml}"
# 默认只监听本机；若要暴露到远程，请显式设置 HOST，并自行加鉴权和限流。
HOST="${HOST:-127.0.0.1}"
uvicorn ads_project.service:app --host "$HOST" --port "${PORT:-8000}"
