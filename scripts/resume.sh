#!/bin/bash
set -euo pipefail
if [ "$#" -lt 1 ]; then
  echo "Usage: bash resume.sh /absolute/checkpoint/pretrained_model [CLI overrides]" >&2
  exit 2
fi
LINGBOT_CHECKPOINT=$(readlink -f "$1")
shift
test -f "$LINGBOT_CHECKPOINT/train_config.json"
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT"
mkdir -p logs
LINGBOT_RUN_STAMP=$(date +%Y%m%d_%H%M%S)
torchrun --standalone --nproc_per_node=2 scripts/train_entry.py \
  --config_path="$LINGBOT_CHECKPOINT/train_config.json" --resume=true "$@" \
  2>&1 | tee "logs/resume_${LINGBOT_RUN_STAMP}.log"
