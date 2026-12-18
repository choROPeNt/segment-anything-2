#!/usr/bin/env bash
# Finish the RTM segmentation locally on the Mac (MPS): scripts/finish_segmentation.py on every result .h5
# of the given datasets, then re-export the finished labels for a final check in Labkit.
#
#   bash scripts/run_finish_local.sh                                    # 40 % and 50 %
#   bash scripts/run_finish_local.sh "RTM_2-1_Mikroskopie_40%_crop"     # one dataset (under results/)
#   bash scripts/run_finish_local.sh "results/RTM_2-1_Mikroskopie_40%_crop/RTM_2-1_01_/RTM_2-1_01_04"   # any folder / h5
#   DRY_RUN=1 bash scripts/run_finish_local.sh                          # only the .finish.png figures
#   EXPORT=0  bash scripts/run_finish_local.sh                          # skip the Labkit re-export
#
# ~30 s per image on an M1/M2 (about 40 min for 40 % + 50 %). The Mac is kept awake (caffeinate); the
# log goes to out/finish_local_<date>.log. Cleaned <stem>.tiff.labeling files next to the h5 are merged
# first and are the base; the labels before are kept in the h5 as labels_before_finish.

set -euo pipefail

cd "$(dirname "$0")/.."                     # repo root
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1        # ops missing on MPS fall back to the CPU

if [ $# -gt 0 ]; then
    DATASETS=("$@")
else
    DATASETS=(
        "RTM_2-1_Mikroskopie_40%_crop"
        "RTM_2-2_Mikroskopie_50%_crop"
    )
fi

CHECKPOINT="sam2_logs/configs/sam2.1_training/sam2.1_hiera_t_fibre_ds_512_pad256_train-val_diag_e60.yaml/checkpoints/checkpoint_060.pt"
CONFIG="configs/sam2.1/sam2.1_hiera_t.yaml"

EXTRA=()
[ "${DRY_RUN:-0}" = "1" ] && EXTRA+=(--dry_run)

mkdir -p out
LOG="out/finish_local_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $LOG"

for DS in "${DATASETS[@]}"; do
    DS="${DS%/}"                                # drop a trailing slash
    if [ -e "$DS" ]; then                       # an existing folder / h5 file: use as given
        TARGET="$DS"
    elif [ -e "results/$DS" ]; then             # a dataset name under results/
        TARGET="results/$DS"
    else
        echo "Missing $DS (also not under results/), skipping." | tee -a "$LOG"
        continue
    fi
    echo "=== Finishing $TARGET ===" | tee -a "$LOG"
    caffeinate -i python scripts/finish_segmentation.py "$TARGET" \
        --checkpoint="$CHECKPOINT" \
        --config="$CONFIG" \
        --rounds=2 \
        --save_fig \
        "${EXTRA[@]+"${EXTRA[@]}"}" 2>&1 \
        | grep --line-buffered -v -E "UserWarning|warnings.warn|preliminary|numerically different|pytorch/issues|^$|post-processing|postprocess_masks|sum_labels" \
        | tee -a "$LOG"

    if [ "${DRY_RUN:-0}" != "1" ] && [ "${EXPORT:-1}" = "1" ]; then
        echo "=== Labkit export $TARGET ===" | tee -a "$LOG"
        python scripts/h5_to_labkit.py "$TARGET" --overwrite 2>&1 | grep -v "^Exported" | tee -a "$LOG"
    fi
done

echo "Done. Figures: results/<dataset>/**/<name>.finish.png  (blue unchanged, red new, orange extended, magenta joined)" | tee -a "$LOG"
