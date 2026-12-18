"""
Merge corrected Labkit labelings back into segmentation result .h5 files (reverse of h5_to_labkit.py).

    python scripts/labkit_to_h5.py "results/RTM_2-1_Mikroskopie_40%_crop"       # every *.h5 below the folder
    python scripts/labkit_to_h5.py results/.../01.checkpoint_060.h5 --labeling fixed.labeling

For each <stem>.h5 the corrected <stem>.tiff.labeling next to it is read (older <stem>.labeling
if missing); files whose labeling equals the
current labels are skipped (unless --force). labels and instances are replaced, the SAM 2 labels are
kept once as labels_sam.
"""

import argparse
import time
from pathlib import Path

from sam2.addons import labkit_to_h5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help=".h5 files or folders (searched recursively)")
    ap.add_argument("--labeling", type=Path, default=None,
                    help="corrected .labeling for a single h5 (default: <h5 stem>.tiff.labeling next to it)")
    ap.add_argument("--labels-key", default="labels")
    ap.add_argument("--force", action="store_true", help="merge also unchanged labelings")
    args = ap.parse_args()

    files = sorted({f for p in args.paths for f in ([p] if p.is_file() else p.rglob("*.h5"))})
    if args.labeling is not None and len(files) != 1:
        ap.error("--labeling needs exactly one h5 file")
    print(f"{len(files)} h5 file(s)")
    for k, f in enumerate(files, 1):
        t0 = time.time()
        state = labkit_to_h5(f, args.labeling, args.labels_key, args.force)
        print(f"[{k}/{len(files)}] {f}: {state}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
