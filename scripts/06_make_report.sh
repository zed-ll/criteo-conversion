#!/usr/bin/env bash
# 汇总现有真实 JSON 产物；即使某阶段缺失也会明确标成“未生成”，不会编造数值。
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
  echo "用法: bash scripts/06_make_report.sh --test-day 22" >&2
  exit 2
fi
python -m ads_project.report --test-day "$TEST_DAY"
