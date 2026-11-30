#!/bin/bash
#SBATCH --job-name=im100_train
#SBATCH --output=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet34/logs/train_models-%A_task%a.log
#SBATCH --error=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet34/logs/train_models-%A_task%a.err
#SBATCH --array=1-4
#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=6
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --partition=rocky

module purge
module load Python
source activate jnd_env

set -euo pipefail

REPO_DIR="/home/misavinov/scratch/ws/my_space/foveated-jnd"
DATA_DIR="/scratch/ws/misavinov-my_space/imagenet100"
H5_DIR="/scratch/ws/misavinov-my_space/imagenet100_xzk_1to1"
CKPT_DIR="/home/misavinov/weights/imagenet100-resnet34-1to1"

mkdir -p "$REPO_DIR/imagenet100-resnet34/logs" "$CKPT_DIR"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

CONFIGS=(
    "--mode rgb"
    "--mode xzk"
    "--mode xzk --no-norm"
    "--mode kkk"
    "--mode kkk --no-norm"
)

CURRENT_ARGS=${CONFIGS[$SLURM_ARRAY_TASK_ID]}
NUM_WORKERS=${SLURM_CPUS_PER_TASK:-4}

echo "Task $SLURM_ARRAY_TASK_ID | Запуск обучения: $CURRENT_ARGS"
python imagenet100-resnet34/train.py \
    $CURRENT_ARGS \
    --data-dir "$DATA_DIR" \
    --h5-dir "$H5_DIR" \
    --out-dir "$CKPT_DIR" \
    --epochs 100 \
    --batch-size 128 \
    --lr 1e-3 \
    --num-workers "$NUM_WORKERS"
echo "Task $SLURM_ARRAY_TASK_ID завершена."
