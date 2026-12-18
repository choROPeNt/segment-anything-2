"""
(Re)draw <stem>.finish.png of result .h5 files from what is stored in them: the current labels against
labels_before_finish (fallback: labels_sam), e.g. after merging a corrected Labkit labeling back in.

    python scripts/finish_figure.py "results/RTM_2-1_Mikroskopie_40%_crop/RTM_2-1_01_/RTM_2-1_01_02"

Colours: unchanged blue, new red, extended orange, joined magenta outline (see save_finish_figure).
"""

import argparse
from pathlib import Path

import h5py

from sam2.addons import save_finish_figure


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help=".h5 files or folders (searched recursively)")
    ap.add_argument("--before", nargs="+", default=["labels_before_finish", "labels_sam"],
                    help="dataset(s) to compare against, first one present is used")
    args = ap.parse_args()

    files = sorted({f for p in args.paths for f in ([p] if p.is_file() else p.rglob("*.h5"))})
    print(f"{len(files)} h5 file(s)")
    for k, f in enumerate(files, 1):
        with h5py.File(f, "r") as hf:
            key = next((b for b in args.before if b in hf), "labels")
            image, before, after = hf["image"][()], hf[key][()], hf["labels"][()]
        out = f.with_suffix(".finish.png")
        save_finish_figure(out, image, before, after)
        print(f"[{k}/{len(files)}] {f.name}: labels vs {key} -> {out.name}")


if __name__ == "__main__":
    main()
