#!/bin/bash
#SBATCH --job-name=r50_espl
#SBATCH --output=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50/logs/eval_split-%A_task%a.log
#SBATCH --error=/home/misavinov/scratch/ws/my_space/foveated-jnd/imagenet100-resnet50/logs/eval_split-%A_task%a.err
#SBATCH --array=0-15%4
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=8
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --partition=rocky,gpu-ef-quick

module purge
module load Python
source activate jnd_env

set -euo pipefail

REPO_DIR="/home/misavinov/scratch/ws/my_space/foveated-jnd"
DATA_DIR="/scratch/ws/misavinov-my_space/imagenet100"
H5_BASE="/scratch/ws/misavinov-my_space/imagenet100_xzk_16in_1to1"
CKPT_ROOT="/home/misavinov/weights/imagenet100-resnet50"
RES_ROOT="${REPO_DIR}/imagenet100-resnet50/results"

DETECTORS=("unisal" "unisal" "inspyrenet" "inspyrenet")
MODES=("xzk" "kkk" "xzk" "kkk")
EPSILONS=(1 2 4 8)

MODEL_IDX=$((SLURM_ARRAY_TASK_ID / 4))
EPS_IDX=$((SLURM_ARRAY_TASK_ID % 4))

DETECTOR="${DETECTORS[$MODEL_IDX]}"
MODE="${MODES[$MODEL_IDX]}"
EPS="${EPSILONS[$EPS_IDX]}"
TAG="${DETECTOR}_${MODE}"

H5_DIR="${H5_BASE}_${DETECTOR}"
SHARD_DIR="${RES_ROOT}/${TAG}/eps_${EPS}"

mkdir -p "$REPO_DIR/imagenet100-resnet50/logs" "$SHARD_DIR"
cd "$REPO_DIR"
export PYTHONPATH="$REPO_DIR"

EXTRA_ARGS=""
if [ "$EPS" -ne 1 ]; then
    EXTRA_ARGS="--skip-clean"
fi

echo "Evaluating ResNet-50 shard: ${TAG} | eps=${EPS}/255 (task ${SLURM_ARRAY_TASK_ID}/15)"

python imagenet100-resnet50/val.py \
    --detector "$DETECTOR" \
    --inspyrenet-mode fast \
    --mask-threshold 0.5 \
    --min-component-pixels 50 \
    --data-dir "$DATA_DIR" \
    --h5-dir "$H5_DIR" \
    --rgb-ckpt "$CKPT_ROOT/rgb/best.pt" \
    --xzk-ckpt "$CKPT_ROOT/$DETECTOR/$MODE/best.pt" \
    --xzk-mode "$MODE" \
    --out-dir "$SHARD_DIR" \
    --batch-size 64 \
    --num-workers 8 \
    --eps "$EPS" \
    --pgd-steps 10 \
    --no-summary \
    $EXTRA_ARGS

python imagenet100-resnet50/merge_eval_results.py --results-root "$RES_ROOT"
