"""
Prompt fill on result .h5 files: segment bright regions still unlabelled, with point prompts derived from
the well segmented fibres (sam2.addons.prompt_fill).

    python scripts/prompt_fill.py "results/RTM_2-1_Mikroskopie_40%_crop" --save_fig          # every *.h5 below
    python scripts/prompt_fill.py results/.../x.checkpoint_060.h5 --save_fig --dry_run         # figure only

Per file: a corrected <stem>.tiff.labeling next to the h5 is merged first, then --rounds prompt-fill rounds
(each on what is still unlabelled), optionally the split-fibre merge. labels / instances are rewritten,
the labels before are kept once as labels_before_prompt_fill. --save_fig writes <stem>.prompt.png:
existing fibres blue, added red, prompts as yellow dots.
"""

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from analyse import DEFAULT_CHECKPOINT, load_sam2, otsu_threshold, select_device
from sam2.addons import labkit_to_h5, merge_split_fibres
from sam2.addons.h5tools import rewrite_labels
from sam2.addons.prompt_fill import fibre_stats, prompt_fill
from sam2.sam2_image_predictor import SAM2ImagePredictor


def save_figure(path, image, labels, added, points, factor=4):
    import cv2

    img = image if image.ndim == 3 else np.stack([image] * 3, -1)
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), None, fx=1 / factor, fy=1 / factor,
                       interpolation=cv2.INTER_AREA)
    lab = labels[::factor, ::factor][: small.shape[0], : small.shape[1]]
    new = np.isin(lab, added)
    old = (lab > 0) & ~new
    small[old] = (0.6 * small[old] + 0.4 * np.array([255, 160, 0])).astype(np.uint8)
    small[new] = (0.4 * small[new] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    for x, y in points:
        cv2.circle(small, (int(x / factor), int(y / factor)), 2, (0, 255, 255), -1)
    cv2.imwrite(str(path), small)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help=".h5 files or folders (searched recursively)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--window", type=int, default=512, help="SAM window around each region (mirror-padded)")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--bright_threshold", type=float, default=None,
                    help="default: the h5's bright_threshold, else Otsu of the image")
    ap.add_argument("--min_region", type=float, default=0.15, help="min residual region / median fibre area")
    ap.add_argument("--min_area", type=float, default=0.55,
                    help="min mask / median fibre area (interior; 0.55 rejects half fibres)")
    ap.add_argument("--max_area", type=float, default=1.6, help="max mask / median fibre area")
    ap.add_argument("--border_min_area", type=int, default=300, help="min mask area at the image border (px)")
    ap.add_argument("--min_score", type=float, default=0.5, help="min SAM predicted IoU")
    ap.add_argument("--min_bright_fraction", type=float, default=0.5)
    ap.add_argument("--min_solidity", type=float, default=0.9)
    ap.add_argument("--min_circularity", type=float, default=0.7)
    ap.add_argument("--min_axis_ratio", type=float, default=0.6)
    ap.add_argument("--max_overlap", type=float, default=0.2)
    ap.add_argument("--close_px", type=int, default=3, help="bridge cracks: close notches / fill holes of regions and masks (px)")
    ap.add_argument("--merge_split", action="store_true", help="join split fibres afterwards")
    ap.add_argument("--save_fig", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="do not change the h5 (figure only)")
    ap.add_argument("--no_labkit_merge", action="store_true", help="do not merge <stem>.tiff.labeling first")
    args = ap.parse_args()

    files = sorted({f for p in args.paths for f in ([p] if p.is_file() else p.rglob("*.h5"))})
    print(f"{len(files)} h5 file(s)")
    device = select_device()
    predictor = SAM2ImagePredictor(load_sam2(args.config, args.checkpoint, device))
    keys = ("min_region", "min_area", "max_area", "border_min_area", "min_score", "min_bright_fraction",
            "min_solidity", "min_circularity", "min_axis_ratio", "max_overlap", "close_px")

    for k, f in enumerate(files, 1):
        t0 = time.time()
        if not args.no_labkit_merge and not args.dry_run and labkit_to_h5(f) == "merged":
            print(f"[{k}/{len(files)}] {f.name}: labeling merged")
        with h5py.File(f, "r") as hf:
            image = hf["image"][()]
            labels = hf["labels"][()]
            thr = args.bright_threshold if args.bright_threshold is not None else hf.attrs.get("bright_threshold")
        if thr is None:
            thr = otsu_threshold(image.mean(axis=-1) if image.ndim == 3 else image)
        stats = fibre_stats(labels)

        new, added, points = labels, [], []
        ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
        with torch.inference_mode(), ctx:
            for r in range(args.rounds):
                new, add, info = prompt_fill(image, new, predictor, thr, stats, window=args.window,
                                             **{kk: getattr(args, kk) for kk in keys})
                added += add
                points += info["prompt_points"]
                print(f"[{k}/{len(files)}] {f.name} round {r + 1}: {info['candidates']} candidates in {info['windows']} windows, "
                      f"{info['prompts']} prompts, {len(add)} added, rejected {info['rejected']}")
                if not add:
                    break
        joined = 0
        if args.merge_split:
            new, merges = merge_split_fibres(new)
            joined = len(merges)
        print(f"[{k}/{len(files)}] {f.name}: fibre area {stats['area']:.0f} px (d {stats['diameter']:.0f}), "
              f"{len(added)} fibres added, {joined} split fibres joined  ({time.time() - t0:.0f} s)")

        if args.save_fig:
            save_figure(f.with_suffix(".prompt.png"), image, new, added, points)
        if (added or joined) and not args.dry_run:
            rewrite_labels(f, new, backup_key="labels_before_prompt_fill",
                           attrs={"prompt_fill_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "prompt_fill_added": len(added),
                                  "prompt_fill_params": str({kk: v for kk, v in vars(args).items() if kk != "paths"})})


if __name__ == "__main__":
    main()
