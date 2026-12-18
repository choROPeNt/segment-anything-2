#!/bin/bash

#Submit this script with: sbatch slurm/finish_segmentation_rtm_e60.sh
# Finish the RTM segmentation (scripts/finish_segmentation.py): merge the cleaned <stem>.tiff.labeling, join
# fibres split by scratches, box + point prompts on the unlabelled bright regions (local threshold +
# watershed, no automatic mask generator; border fibres via mirror padding; fibres cut short are
# extended), join again. Run single datasets with
#   sbatch slurm/finish_segmentation_rtm_e60.sh "RTM_2-1_Mikroskopie_40%_crop"

##################################################################
## SLURM Defintions
##################################################################
#SBATCH --time=02:00:00                                 # walltime
#SBATCH --nodes=1                                       # number of nodes
#SBATCH --ntasks=1                                      # limit to one node
#SBATCH --cpus-per-task=6                               # number of processor cores (i.e. threads)
#SBATCH --partition=capella
#SBATCH --mem-per-cpu=12G                               # memory per CPU core
#SBATCH --gres=gpu:1                                    # number of gpus
#SBATCH -J "SAM2-finish-RTM"                         # job name
#SBATCH --output=out/SAM2-finish-RTM-%j.out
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
    )
fi

for DS in "${DATASETS[@]}"; do
    echo "Finishing results/$DS ..."
    python scripts/finish_segmentation.py "results/$DS" \
        --checkpoint="$CHECKPOINT" \
        --config="$CONFIG" \
        --rounds=2 \
        --save_fig
done

exit 0
