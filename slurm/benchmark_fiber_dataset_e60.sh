#!/bin/bash
# Full-micrograph SAM 2 detections on the composites fibre-detection benchmark
# (Yuksel et al. 2026, data/Benchmark_fiber-dataset), then the evaluation against the
# expert reference and the 11 participants. ~12 h on an M1 Pro (MPS), far less on one GPU.
# Results (csv, masks, eval) go to results/benchmark_fiber_dataset/
#
# Submit from the repo root with: sbatch slurm/benchmark_fiber_dataset_e60.sh
# Overrides via environment, e.g.: PRED_IOU=0.8 TAG=e60_iou080 sbatch slurm/benchmark_fiber_dataset_e60.sh

##################################################################
## SLURM Definitions
##################################################################
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --partition=capella
#SBATCH --mem-per-cpu=12G
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH -J "SAM2-fibre-benchmark"
#SBATCH --output=out/SAM2-fibre-benchmark-%j.out
#SBATCH --mail-user=christian.duereth@tu-dresden.de
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_90
#SBATCH -A p_haftfaeden
##################################################################

set -euo pipefail

PROJECT_DIR="$HOME/projects/alpha-capella/segment-anything-2"
cd "$PROJECT_DIR"
mkdir -p out results/benchmark_fiber_dataset

ml release/25.06 GCC/13.3.0 Python/3.12.3 OpenMPI/5.0.3 CUDA/13.0.0
source .venv/bin/activate

echo "Host: $(hostname)"
echo "Python: $(command -v python)"
# stop right away if Slurm started the job without a GPU (detect would fall back to CPU)
nvidia-smi

CHECKPOINT="sam2_logs/configs/sam2.1_training/sam2.1_hiera_t_fibre_ds_512_pad256_train-val_diag_e60.yaml/checkpoints/checkpoint_060.pt"
CONFIG="configs/sam2.1/sam2.1_hiera_t.yaml"   # model size of the fine-tune (Hiera-T), not the training config
PRED_IOU="${PRED_IOU:-0.7}"                    # 0.88 (in-domain sweep) misses fibres in this domain
TAG="${TAG:-e60}"

[[ -f "$CHECKPOINT" ]] || { echo "checkpoint not found: $CHECKPOINT"; exit 1; }
echo "Checkpoint: $CHECKPOINT  pred_iou_thresh: $PRED_IOU  tag: $TAG"

# Run as job steps so the processes are bound to all allocated CPUs
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    python scripts/benchmark_fiber_dataset.py detect --image all --roi full \
    --checkpoint="$CHECKPOINT" --config="$CONFIG" --pred_iou_thresh="$PRED_IOU" --tag="$TAG" \
    --save_masks

srun --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    python scripts/benchmark_fiber_dataset.py evaluate --checkpoint="$CHECKPOINT" --tag="$TAG"

exit 0
