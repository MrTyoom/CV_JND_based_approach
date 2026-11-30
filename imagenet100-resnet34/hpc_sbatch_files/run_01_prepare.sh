#!/bin/bash
#SBATCH --job-name=im100_prep
#SBATCH --output=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet34/logs/prep_data-%j.log
#SBATCH --error=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet34/logs/prep_data-%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --partition=rocky

module purge
module load Python
source activate jnd_env

set -euo pipefail

REPO_DIR="/home/misavinov/scratch/ws/my_space/foveated-jnd"
DATA_DIR="/scratch/ws/misavinov-my_space/imagenet100"
OUT_DIR="/scratch/ws/misavinov-my_space/imagenet100_xzk_1to1"

mkdir -p "$REPO_DIR/imagenet100-resnet34/logs"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

echo "Начинаем предобработку ImageNet-100 (RGB -> XZK HDF5, 1:1 пиксель 16\" FullHD)..."
python imagenet100-resnet34/preprocess.py \
    --data-dir "$DATA_DIR" \
    --out-dir "$OUT_DIR" \
    --splits train validation test \
    --loss-mode square \
    --l-min 0.1 \
    --l-max 300.0 \
    --diagonal-inch 2.3008
echo "Предобработка завершена."
