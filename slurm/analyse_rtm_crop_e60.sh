#!/bin/bash

#Submit this script with: sbatch slurm/analyse_rtm_crop_e60.sh
# Fibre detection with the e60 fine-tune on the cropped RTM_2-x micrographs
# (data/RTM_2-{1,2,3}_Mikroskopie_{40,50,60}%_crop, made by notebooks/RTM/crop_tiles.py).
# 114 tiles of 5160 x 3000 px, ~24 patches each. Run a single dataset with
#   sbatch slurm/analyse_rtm_crop_e60.sh "RTM_2-1_Mikroskopie_40%_crop"

##################################################################
## SLURM Defintions
##################################################################
#SBATCH --time=10:00:00                                 # walltime
#SBATCH --nodes=1                                       # number of nodes
#SBATCH --ntasks=1                                      # limit to one node
#SBATCH --cpus-per-task=6                               # number of processor cores (i.e. threads)
#SBATCH --partition=capella
#SBATCH --mem-per-cpu=12G                               # memory per CPU core
#SBATCH --gres=gpu:1                                    # number of gpus
#SBATCH -J "SAM2-analyse-RTM"                           # job name
#SBATCH --output=out/SAM2-analyse-RTM-%j.out
#SBATCH --mail-user=christian.duereth@tu-dresden.de     # email address
#SBATCH --mail-type=BEGIN,END,FAIL,REQUEUE,TIME_LIMIT,TIME_LIMIT_90
#SBATCH -A p_haftfaeden
##################################################################
##################################################################


# load the modules
ml release/25.06 GCC/13.3.0 Python/3.12.3 OpenMPI/5.0.3 CUDA/13.0.0

nvidia-smi


# Activate virtual enviroment
source .venv/bin/activate


CHECKPOINT="sam2_logs/configs/sam2.1_training/sam2.1_hiera_t_fibre_ds_512_pad256_train-val_diag_e60.yaml/checkpoints/checkpoint_060.pt"
CONFIG="configs/sam2.1/sam2.1_hiera_t.yaml"   # model size of the fine-tune (Hiera-T), not the training config

if [ $# -gt 0 ]; then
    DATASETS=("$@")
else
    DATASETS=(
        "RTM_2-1_Mikroskopie_40%_crop"
        "RTM_2-2_Mikroskopie_50%_crop"
        "RTM_2-3_Mikroskopie_60%_crop"
    )
fi

# Fibres here are ~120 px wide (area ~11000 px^2), twice the ~58 px of the 50x training data.
# 1024 px patches are resized to SAM's 1024 input 1:1, i.e. the same fibre scale the fine-tune
# saw (512 px patches upscaled x2). Overlap, min region and max area are scaled accordingly.
ARGS=(
    --checkpoint="$CHECKPOINT"
    --config="$CONFIG"
    --save_fig
    --patch_size=512
    --overlap=256
    --min_mask_region_area=600
    --max_area=30000
    --min_circularity=0.7
    --min_axis_ratio=0.55
    --min_bright_fraction=0.5
)

for DS in "${DATASETS[@]}"; do
    if [ ! -d "data/$DS" ]; then
        echo "Missing data/$DS, skipping."
        continue
    fi
    # analyse.py reads one folder level only -> one call per leaf folder holding crops
    while IFS= read -r DIR; do
        OUT="results/RTM/${DIR#data/}"
        echo "Processing $DIR -> $OUT ..."
        python scripts/analyse.py --input="$DIR" --output="$OUT" "${ARGS[@]}"
    done < <(find "data/$DS" -name '*_crop.tiff' -exec dirname {} \; | sort -u)
done

exit 0
