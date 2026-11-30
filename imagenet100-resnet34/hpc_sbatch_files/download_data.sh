#!/bin/bash
set -euo pipefail

module purge 2>/dev/null || true
module load Python 2>/dev/null || true
source activate jnd_env 2>/dev/null || true

DATA_DIR="/scratch/ws/misavinov-my_space/imagenet100"
mkdir -p "$DATA_DIR"

export HF_XET_HIGH_PERFORMANCE=1

echo "Скачиваем bestornot04/imagenet-100 в $DATA_DIR..."
hf download bestornot04/imagenet-100 \
    --repo-type dataset \
    --local-dir "$DATA_DIR" \
    --max-workers 1

echo "Готово. Файлы в $DATA_DIR:"
ls -lh "$DATA_DIR"
