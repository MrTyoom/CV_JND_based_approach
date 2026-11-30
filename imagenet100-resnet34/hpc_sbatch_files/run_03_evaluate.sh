#!/bin/bash
#SBATCH --job-name=im100_eval
#SBATCH --output=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet34/logs/eval_models-%A_task%a.log
#SBATCH --error=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet34/logs/eval_models-%A_task%a.err
#SBATCH --array=0-3
#SBATCH --time=06:00:00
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
H5_DIR="/scratch/ws/misavinov-my_space/imagenet100_xzk_1to1"
RGB_CKPT="/home/misavinov/weights/imagenet100-resnet34/rgb/best.pt"
CKPT_DIR="/home/misavinov/weights/imagenet100-resnet34-1to1"
EVAL_DIR="$REPO_DIR/imagenet100-resnet34/eval_results_1to1"

mkdir -p "$REPO_DIR/imagenet100-resnet34/logs" "$EVAL_DIR"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

RUN_NAMES=('xzk_norm' 'xzk_raw' 'kkk_norm' 'kkk_raw')
MODES=('xzk' 'xzk' 'kkk' 'kkk')

RUN_NAME=${RUN_NAMES[$SLURM_ARRAY_TASK_ID]}
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}

echo "Task $SLURM_ARRAY_TASK_ID | Оценка модели: $RUN_NAME (mode=$MODE)"
python imagenet100-resnet34/val.py \
    --data-dir "$DATA_DIR" \
    --h5-dir "$H5_DIR" \
    --rgb-ckpt "$RGB_CKPT" \
    --xzk-ckpt "$CKPT_DIR/$RUN_NAME/best.pt" \
    --xzk-mode "$MODE" \
    --out-dir "$EVAL_DIR/$RUN_NAME" \
    --batch-size 64 \
    --num-workers "${SLURM_CPUS_PER_TASK:-8}" \
    --eps 1 2 4 8 \
    --pgd-steps 10
echo "Task $SLURM_ARRAY_TASK_ID завершена."
