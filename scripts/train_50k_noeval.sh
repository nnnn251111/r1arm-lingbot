#!/bin/bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT"
mkdir -p logs
LINGBOT_RUN_STAMP=$(date +%Y%m%d_%H%M%S)
set -o pipefail
torchrun --standalone --nproc_per_node=2 scripts/train_entry.py \
  --config_path=configs/train_50k_noeval.json "$@" \
  2>&1 | tee "logs/train_50k_noeval_${LINGBOT_RUN_STAMP}.log"
