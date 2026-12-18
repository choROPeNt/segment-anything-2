"""
Join fibres split into parts (e.g. along a scratch) in result .h5 files (sam2.addons.merge_split_fibres).

    python scripts/merge_split.py "results/RTM_2-1_Mikroskopie_40%_crop" --save_fig            # every *.h5 below
    python scripts/merge_split.py results/.../x.checkpoint_060.h5 --save_fig --dry_run           # figure only

Touching parts (at most --gap background px apart) are merged if their union is convex and round and
not larger than a fibre; two neighbouring fibres pressed together stay separate. A corrected
<stem>.tiff.labeling next to the h5 is merged first (as scripts/labkit_to_h5.py). labels / instances are
rewritten, the labels before are kept once as labels_before_split_merge. --save_fig writes
<stem>.split.png with a crop of every merged fibre (before | after).
"""

import argparse
import time
from pathlib import Path

import h5py
import numpy as np

from sam2.addons import labkit_to_h5, merge_split_fibres
from sam2.addons.h5tools import rewrite_labels


def save_figure(path, image, before, after, merges, size=160, cols=6):
    import cv2

    img = image if image.ndim == 3 else np.stack([image] * 3, -1)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    tiles = []
    for keep, parts, _ in merges:
        ys, xs = np.nonzero(after == keep)
        y0, x0 = max(ys.min() - 30, 0), max(xs.min() - 30, 0)
        y1, x1 = ys.max() + 30, xs.max() + 30
        pair = []
        for lab in (before, after):
            t = img[y0:y1, x0:x1].copy()
            L = lab[y0:y1, x0:x1]
            for v in np.unique(L):
                if v == 0:
                    continue
                e = cv2.morphologyEx((L == v).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3))) > 0
                t[e] = (0, 0, 255) if v in (keep, *parts) else (255, 160, 0)
            pair.append(cv2.resize(t, (size, size)))
        tiles.append(np.hstack(pair + [np.zeros((size, 6, 3), np.uint8)]))
    if not tiles:
        return
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help=".h5 files or folders (searched recursively)")
    ap.add_argument("--gap", type=int, default=2, help="background px allowed between the parts (scratch width)")
    ap.add_argument("--min_contact", type=float, default=0.25, help="contact / equivalent diameter of the union")
    ap.add_argument("--min_solidity", type=float, default=0.93, help="union area / convex hull")
    ap.add_argument("--min_circularity", type=float, default=0.75)
    ap.add_argument("--min_axis_ratio", type=float, default=0.75)
    ap.add_argument("--max_area", type=float, default=None,
                    help="max union area in px (default: 1.3 x the 90th percentile of the instance areas)")
    ap.add_argument("--save_fig", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="do not change the h5 (figure only)")
    ap.add_argument("--no_labkit_merge", action="store_true", help="do not merge <stem>.tiff.labeling first")
    args = ap.parse_args()

    files = sorted({f for p in args.paths for f in ([p] if p.is_file() else p.rglob("*.h5"))})
    print(f"{len(files)} h5 file(s)")
    total = 0
    for k, f in enumerate(files, 1):
        t0 = time.time()
        if not args.no_labkit_merge and not args.dry_run:
            state = labkit_to_h5(f)
            if state == "merged":
                print(f"[{k}/{len(files)}] {f.name}: labeling merged")
        with h5py.File(f, "r") as hf:
            labels = hf["labels"][()]
            image = hf["image"][()] if args.save_fig else None
        new, merges = merge_split_fibres(labels, gap=args.gap, min_contact=args.min_contact,
                                         min_solidity=args.min_solidity, min_circularity=args.min_circularity,
                                         min_axis_ratio=args.min_axis_ratio, max_area=args.max_area,
                                         border_min_solidity=args.min_solidity)
        total += len(merges)
        print(f"[{k}/{len(files)}] {f.name}: {len(merges)} fibres joined  ({time.time() - t0:.0f} s)")
        if args.save_fig and merges:
            save_figure(f.with_suffix(".split.png"), image, labels, new, merges)
        if merges and not args.dry_run:
            rewrite_labels(f, new, backup_key="labels_before_split_merge",
                           attrs={"split_merge_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "split_merge_joined": len(merges),
                                  "split_merge_params": str({k_: v for k_, v in vars(args).items() if k_ != "paths"})})
    print(f"{total} fibres joined in {len(files)} file(s)")


if __name__ == "__main__":
    main()
