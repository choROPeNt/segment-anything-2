"""
Edge pass on result .h5 files: add the fibres cut by the image border (see sam2.addons.edge_fill).

    python scripts/edge_fill.py "results/RTM_2-1_Mikroskopie_40%_crop" --save_fig       # every *.h5 below
    python scripts/edge_fill.py results/.../x.checkpoint_060.h5 --save_fig --dry_run     # only the figure

Per file:
  1. a corrected <stem>.tiff.labeling next to the h5 is merged first (as scripts/labkit_to_h5.py), so the
     cleaned labels are the base,
  2. 512 px patches centred on the border, mirror-padded, run through SAM 2,
  3. masks clipped to the image, kept if they touch the border, are convex and bright,
  4. added where at most --max_overlap of them is already labelled, only into unlabelled pixels.

labels / instances are rewritten, the labels before the pass are kept once as labels_before_edge.
--save_fig writes <stem>.edge.png (added fibres in red). Re-export for Labkit afterwards with
    python scripts/h5_to_labkit.py <folder> --overwrite
"""

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from analyse import DEFAULT_CHECKPOINT, load_sam2, make_mask_generator, otsu_threshold, select_device
from sam2.addons import edge_candidates, filter_edge_candidates, generate_upscaled, labkit_to_h5, merge_edge_candidates
from sam2.addons.h5tools import rewrite_labels


def save_figure(path, image, labels, added, factor=4):
    import cv2

    img = image if image.ndim == 3 else np.stack([image] * 3, -1)
    small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), None, fx=1 / factor, fy=1 / factor,
                       interpolation=cv2.INTER_AREA)
    lab = labels[::factor, ::factor][: small.shape[0], : small.shape[1]]
    old = (lab > 0) & ~np.isin(lab, added)
    new = np.isin(lab, added)
    small[old] = (0.6 * small[old] + 0.4 * np.array([255, 160, 0])).astype(np.uint8)   # existing: blue-ish
    small[new] = (0.4 * small[new] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)     # added: red
    cv2.imwrite(str(path), small)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help=".h5 files or folders (searched recursively)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--config", default="configs/sam2.1/sam2.1_hiera_t.yaml")
    ap.add_argument("--patch_size", type=int, default=512, help="edge patch size, centred on the border")
    ap.add_argument("--overlap", type=int, default=256, help="overlap of neighbouring edge patches")
    ap.add_argument("--upscale_to", type=int, default=0, help="upscale patches for SAM 2 (as analyse.py)")
    ap.add_argument("--points_per_side", type=int, default=32)
    ap.add_argument("--pred_iou_thresh", type=float, default=0.88)
    ap.add_argument("--stability_score_thresh", type=float, default=0.8)
    ap.add_argument("--box_nms_thresh", type=float, default=0.2)
    ap.add_argument("--min_mask_region_area", type=int, default=150)
    ap.add_argument("--min_area", type=int, default=300, help="min in-image area of an edge fibre (px)")
    ap.add_argument("--max_area", type=float, default=30000, help="max area incl. mirror part (px)")
    ap.add_argument("--min_solidity", type=float, default=0.9, help="area / convex hull of the in-image part")
    ap.add_argument("--min_bright_fraction", type=float, default=0.3,
                    help="min fraction of pixels above the brightness threshold (edge fibres are often dimmer)")
    ap.add_argument("--bright_threshold", type=float, default=None,
                    help="default: the h5's bright_threshold, else Otsu of the image")
    ap.add_argument("--border_margin", type=int, default=3, help="px from the image border that count as touching")
    ap.add_argument("--max_overlap", type=float, default=0.2, help="drop candidates labelled to more than this")
    ap.add_argument("--save_fig", action="store_true")
    ap.add_argument("--dry_run", action="store_true", help="do not change the h5 (figure only)")
    ap.add_argument("--no_labkit_merge", action="store_true", help="do not merge <stem>.tiff.labeling first")
    args = ap.parse_args()

    files = sorted({f for p in args.paths for f in ([p] if p.is_file() else p.rglob("*.h5"))})
    print(f"{len(files)} h5 file(s)")

    device = select_device()
    sam2 = load_sam2(args.config, args.checkpoint, device)
    gen = make_mask_generator(sam2, points_per_side=args.points_per_side, pred_iou_thresh=args.pred_iou_thresh,
                              stability_score_thresh=args.stability_score_thresh,
                              box_nms_thresh=args.box_nms_thresh, min_mask_region_area=args.min_mask_region_area)

    def generate(p):
        if p.ndim == 2:
            p = np.stack([p] * 3, -1)
        p = np.ascontiguousarray(p)
        ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.no_grad()
        with torch.inference_mode(), ctx:
            dets = generate_upscaled(gen, p, args.upscale_to)
        gen.predictor.reset_predictor()
        return dets

    for k, f in enumerate(files, 1):
        t0 = time.time()
        if not args.no_labkit_merge and not args.dry_run:
            print(f"[{k}/{len(files)}] {f.name}: labeling {labkit_to_h5(f)}")
        with h5py.File(f, "r") as hf:
            image = hf["image"][()]
            labels = hf["labels"][()]
            thr = args.bright_threshold if args.bright_threshold is not None else hf.attrs.get("bright_threshold")
        if thr is None:
            thr = otsu_threshold(image.mean(axis=-1) if image.ndim == 3 else image)

        cands = edge_candidates(image, generate, args.patch_size, args.overlap)
        kept = filter_edge_candidates(cands, image, thr, min_area=args.min_area, max_area=args.max_area,
                                      min_solidity=args.min_solidity, min_bright_fraction=args.min_bright_fraction,
                                      border_margin=args.border_margin)
        new_labels, added = merge_edge_candidates(labels, kept, args.max_overlap, args.min_area)
        print(f"[{k}/{len(files)}] {f.name}: {len(cands)} masks in edge patches, {len(kept)} edge fibres "
              f"after filters, {len(added)} added  ({time.time() - t0:.0f} s)")

        if args.save_fig:
            save_figure(f.with_suffix(".edge.png"), image, new_labels, added)
        if added and not args.dry_run:
            rewrite_labels(f, new_labels, backup_key="labels_before_edge",
                           attrs={"edge_fill_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "edge_fill_added": len(added),
                                  "edge_fill_params": str({k_: v for k_, v in vars(args).items() if k_ != "paths"})})


if __name__ == "__main__":
    main()
