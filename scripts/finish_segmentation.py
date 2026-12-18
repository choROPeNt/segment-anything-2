"""
Finish the segmentation of result .h5 files: everything after the automatic pass and the manual cleaning.

    python scripts/finish_segmentation.py "results/RTM_2-1_Mikroskopie_40%_crop" --save_fig        # every *.h5 below
    python scripts/finish_segmentation.py results/.../x.checkpoint_060.h5 --save_fig --dry_run       # figure only

Per file, on the existing (cleaned) labels:
  1. labkit  merge the corrected <stem>.tiff.labeling next to the h5 (it is the base, never overwritten)
  2. join    old fibres cut into parts by a scratch: geometric (sam2.addons.merge_split_fibres), then
             SAM 2 with a box over both pieces for pairs whose gap / dents fail the geometric check;
             the shape limits are learned from the fibres of the file (sam2.addons.sam_join)
  3. prompt  no automatic mask generator: a local threshold learned from the labels and a watershed split
             the unlabelled bright pixels into fibre candidates, each gets one box + point prompt (SAM 2
             on 512 px windows with candidates only, mirror-padded at the border, so border fibres are
             included); a mask lying on an existing fibre cut short (scratch) extends it; --rounds times
             (sam2.addons.prompt_fill)
  4. join    again (geometric + SAM) over old and new pieces
Only unlabelled pixels are ever written; existing fibres are only extended or joined. labels / instances
are rewritten once, the labels before (after step 1) are kept as labels_before_finish. --save_fig writes
<stem>.finish.png: unchanged blue, new fibres red, extended parts orange, joined fibres magenta outline.
"""

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from analyse import DEFAULT_CHECKPOINT, load_sam2, select_device
from sam2.addons import labkit_to_h5, merge_split_fibres, save_finish_figure
from sam2.addons.h5tools import rewrite_labels
from sam2.addons.prompt_fill import fibre_shape_limits, fibre_stats, prompt_fill, sam_join
from sam2.sam2_image_predictor import SAM2ImagePredictor


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help=".h5 files or folders (searched recursively)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--bright_threshold", type=float, default=None,
                    help="fixed global threshold; default: local map learned from the labels (the h5's "
                         "bright_threshold where a block has too few samples)")
    ap.add_argument("--threshold_block", type=int, default=256, help="block size of the local threshold map (px)")
    ap.add_argument("--skip", nargs="*", default=[], choices=["join", "prompt"], help="steps to leave out")
    g = ap.add_argument_group("join (split fibres, scratches)")
    g.add_argument("--gap", type=int, default=2, help="background px allowed between parts (scratch width)")
    g.add_argument("--join_min_solidity", type=float, default=0.93)
    g.add_argument("--join_min_circularity", type=float, default=0.75)
    g.add_argument("--join_min_axis_ratio", type=float, default=0.75)
    g.add_argument("--no_sam_join", action="store_true", help="geometric join only")
    g.add_argument("--shape_percentile", type=float, default=1.0,
                   help="SAM join: union must reach this percentile of the file's fibres in circularity / "
                        "axis ratio / solidity")
    g = ap.add_argument_group("prompt (unlabelled bright regions)")
    g.add_argument("--rounds", type=int, default=2)
    g.add_argument("--window", type=int, default=512)
    g.add_argument("--min_score", type=float, default=0.5, help="min SAM predicted IoU")
    g.add_argument("--min_region", type=float, default=0.15, help="min residual region / median fibre area")
    g.add_argument("--min_area", type=float, default=0.55, help="min new fibre / median fibre area (interior)")
    g.add_argument("--border_min_area", type=int, default=300, help="min area of a fibre cut by the border (px)")
    g.add_argument("--max_area", type=float, default=1.6, help="max fibre / median fibre area")
    g.add_argument("--min_bright_fraction", type=float, default=0.5)
    g.add_argument("--min_solidity", type=float, default=0.9)
    g.add_argument("--min_circularity", type=float, default=0.7)
    g.add_argument("--min_axis_ratio", type=float, default=0.6)
    g.add_argument("--max_overlap", type=float, default=0.2, help="new fibre: max part already labelled")
    g.add_argument("--close_px", type=int, default=3, help="bridge cracks: close notches / fill holes (px)")
    g.add_argument("--no_extend", action="store_true", help="do not extend existing fibres cut short")
    ap.add_argument("--save_fig", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="do not change the h5 (figure only)")
    ap.add_argument("--no_labkit_merge", action="store_true", help="do not merge <stem>.tiff.labeling first")
    args = ap.parse_args()

    files = sorted({f for p in args.paths for f in ([p] if p.is_file() else p.rglob("*.h5"))})
    print(f"{len(files)} h5 file(s)")
    device = select_device()
    sam2 = load_sam2(args.config, args.checkpoint, device)
    predictor = SAM2ImagePredictor(sam2)

    def join(lab, image, stats):
        """Geometric join, then SAM join of the pairs it missed. Returns (labels, kept ids, n geometric, n SAM)."""
        lab, m = merge_split_fibres(lab, gap=args.gap, min_solidity=args.join_min_solidity,
                                    min_circularity=args.join_min_circularity,
                                    min_axis_ratio=args.join_min_axis_ratio, border_min_solidity=args.join_min_solidity)
        kept = [km for km, _, _ in m]
        n_sam = 0
        if not args.no_sam_join:
            lab, j = sam_join(image, lab, predictor, stats, fibre_shape_limits(lab, stats, args.shape_percentile),
                              gap=args.gap + 1)
            kept += [k_ for k_, _ in j]
            n_sam = len(j)
        return lab, kept, len(m), n_sam

    for k, f in enumerate(files, 1):
        t0 = time.time()
        tag = f"[{k}/{len(files)}] {f.name}"
        if not args.no_labkit_merge and not args.dry_run:
            print(f"{tag}: labeling {labkit_to_h5(f)}")
        with h5py.File(f, "r") as hf:
            image = hf["image"][()]
            before = hf["labels"][()]
            fallback = hf.attrs.get("bright_threshold")
        stats = fibre_stats(before)
        lab, joined, log = before, [], {}

        ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
        with torch.inference_mode(), ctx:
            if "join" not in args.skip:
                lab, kept, ng, ns = join(lab, image, stats)
                joined += kept
                log["joined_old"], log["sam_joined_old"] = ng, ns
            if "prompt" not in args.skip:
                log["prompt_added"], log["extended"] = 0, 0
                for r in range(args.rounds):
                    # fixed global value as a map, else the local map (fallback: the h5's global value)
                    thr = (np.full(image.shape[:2], args.bright_threshold, np.float32)
                           if args.bright_threshold is not None else None if fallback is None else float(fallback))
                    lab, add, info = prompt_fill(
                        image, lab, predictor, thr, stats, window=args.window, min_region=args.min_region,
                        min_area=args.min_area, max_area=args.max_area, border_min_area=args.border_min_area,
                        min_score=args.min_score, min_bright_fraction=args.min_bright_fraction,
                        min_solidity=args.min_solidity, min_circularity=args.min_circularity,
                        min_axis_ratio=args.min_axis_ratio, max_overlap=args.max_overlap, close_px=args.close_px,
                        extend=not args.no_extend, threshold_block=args.threshold_block)
                    log["prompt_added"] += len(add)
                    log.setdefault("prompts", []).append(info["prompts"])
                    log.setdefault("windows", []).append(info["windows"])
                    log["extended"] += len(info["extended"])
                    if not add and not info["extended"]:
                        break
            if "join" not in args.skip:
                lab, kept, ng, ns = join(lab, image, stats)
                joined += kept
                log["joined_new"], log["sam_joined_new"] = ng, ns

        changed = int((lab != before).sum())
        print(f"{tag}: fibre area {stats['area']:.0f} px, {log}, {changed} px changed  ({time.time() - t0:.0f} s)")
        if args.save_fig:
            save_finish_figure(f.with_suffix(".finish.png"), image, before, lab, joined)
        if changed and not args.dry_run:
            rewrite_labels(f, lab, backup_key="labels_before_finish",
                           attrs={"finish_at": time.strftime("%Y-%m-%d %H:%M:%S"), "finish_log": str(log),
                                  "finish_params": str({kk: v for kk, v in vars(args).items() if kk != "paths"})})


if __name__ == "__main__":
    main()
