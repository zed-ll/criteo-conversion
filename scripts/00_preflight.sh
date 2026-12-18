#!/usr/bin/env bash
# 在花 GPU 费用前运行：检查解释器、磁盘和 CUDA，不下载数据、不开始训练。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"
cd "$ROOT"

mkdir -p data/raw data/processed artifacts
echo "项目根目录: $ROOT"
python --version
python -c "import numpy, pandas, pyarrow, sklearn, torch, yaml; print('依赖导入正常'); print('torch=', torch.__version__, 'cuda=', torch.cuda.is_available())"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "提示：未找到 nvidia-smi；若本次只跑审计/LR 可继续，DeepFM 会很慢。"
fi

echo "磁盘余量："
df -h "$ROOT"
echo "预检查完成。请确认数据盘至少约 300GB 后再下载官方原始数据。"
