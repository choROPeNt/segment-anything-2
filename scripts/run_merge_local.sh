#!/usr/bin/env bash
# Merge corrected Labkit labelings back into the result .h5 files and redraw <stem>.finish.png from the
# updated labels (current labels vs labels_before_finish), locally on the Mac.
#
#   bash scripts/run_merge_local.sh "results/RTM_2-1_Mikroskopie_40%_crop/RTM_2-1_01_/RTM_2-1_01_02"
#   bash scripts/run_merge_local.sh "RTM_2-1_Mikroskopie_40%_crop"          # relative to results/
#   FORCE=1 bash scripts/run_merge_local.sh <folder>                         # merge also unchanged labelings
#
# Per h5 the labeling <stem>.tiff.labeling is read (an older <stem>.labeling if that is missing or newer);
# labels / instances / previews are rewritten, the SAM labels stay as labels_sam. Files whose labeling
# equals the stored labels are skipped (the figure is redrawn anyway).

set -euo pipefail

cd "$(dirname "$0")/.."                     # repo root
source .venv/bin/activate

if [ $# -eq 0 ]; then
    echo "usage: bash scripts/run_merge_local.sh <folder or h5> [...]"
    exit 1
fi

EXTRA=()
[ "${FORCE:-0}" = "1" ] && EXTRA+=(--force)

for DS in "$@"; do
    DS="${DS%/}"
    if [ -e "$DS" ]; then
        TARGET="$DS"
    elif [ -e "results/$DS" ]; then
        TARGET="results/$DS"
    else
        echo "Missing $DS (also not under results/), skipping."
        continue
    fi
    echo "=== Merging labelings into $TARGET ==="
    python scripts/labkit_to_h5.py "$TARGET" "${EXTRA[@]+"${EXTRA[@]}"}"
    echo "=== Redrawing finish figures $TARGET ==="
    python scripts/finish_figure.py "$TARGET"
done
