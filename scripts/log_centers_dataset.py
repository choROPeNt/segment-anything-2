"""
LoG fibre-centre detection and local V_f for every micrograph of a folder (default: data/dataset_veit).

    python scripts/log_centers_dataset.py                                  # data/dataset_veit -> results/dataset_veit/fibre_centers
    python scripts/log_centers_dataset.py data/dataset_veit --params results/dataset_veit/fibre_centers/Tape_1_params.csv

Per image (sam2.addons.fibre_centers, detector as in notebooks/CF-PA6_paper/log_fibre_centers_vf.ipynb):
  * fibre diameter d: from the SAM 2 instances if a result h5 exists (--sam), else from isolated round Otsu
    blobs (median area), else --d_px
  * specimen window: grey value above the dark embedding/background (largest component, holes filled);
    laminates that fill the frame get the whole frame
  * LoG centres with the filter parameters tuned on Tape 1 (--params), refined to sub-pixel on the fibre, plus
    gap filling of fibres the LoG misses in packed regions (source = log | fill),
    (centroid in the Voronoi cell; x_log, y_log = LoG maximum; pixel (0, 0) centre = 0, 0), then the circle fit
    (fit_circles: x, y = circle centre, x_pre, y_pre = Voronoi centre, r_fit = fitted radius, NaN where rejected;
    off with --no-circles), V_f map (Gaussian window 3 d) and cells (side 5 d) from disks of the fitted
    diameters (median where rejected), nearest-neighbour distances; precision / recall against SAM where available
Output in --out:  <name>_log_centers.csv, <name>_centers_overlay.png (full resolution), <name>_vf_cells.csv, <name>_overview.png, <name>_zoom.png,
                  summary.csv, summary.png
"""

import argparse
import ast
from pathlib import Path

import cv2
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.spatial import cKDTree
from skimage.measure import regionprops

from sam2.addons import (detect_centers, in_box, local_vf_map, match_centers, read_instance_centroids,
                         render_center_disks, specimen_mask, vf_cells)
from sam2.addons import gray_image as to_gray

PLASMA = plt.get_cmap("plasma")(np.linspace(0, 1, 10))
C1, C2, C3, GRAY = PLASMA[1], PLASMA[4], PLASMA[7], "#808A93"
FILTER_KEYS = ("min_response", "kappa", "resin_frac", "bright_margin", "min_hess_ratio", "surface")


def blob_diameter(gray, min_blobs=50):
    """Median equivalent diameter of isolated round bright blobs (Otsu), None if too few."""
    g = cv2.medianBlur(gray, 3)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, lab = cv2.connectedComponents((g > t).astype(np.uint8))
    a = np.array([r.area for r in regionprops(lab) if r.area > 20 and r.solidity > 0.95
                  and 4 * np.pi * r.area / max(r.perimeter, 1) ** 2 > 0.85])
    return (2 * np.sqrt(np.median(a) / np.pi), len(a)) if len(a) >= min_blobs else (None, len(a))


def find_sam(name, sam_dirs):
    for d in sam_dirs:
        for p in sorted(Path(d).rglob(f"{name}*.h5")):
            return p
    return None


def nn_distance(xy):
    if len(xy) < 2:
        return np.array([])
    dist, _ = cKDTree(xy).query(xy, k=2)
    return dist[:, 1]


def overlay_image(path, gray, centers, mask=None, d=23.0):
    """Full-resolution image with every centre drawn (orange dot with a dark rim; specimen outline in purple)."""
    v = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if mask is not None and not mask.all():
        cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(v, cnt, -1, tuple(int(255 * c) for c in C1[2::-1]), 2)
    r = max(2, int(round(0.15 * d)))
    col = tuple(int(255 * c) for c in C3[2::-1])          # BGR
    for x, y in centers[["x", "y"]].to_numpy():
        c = (int(round(x)), int(round(y)))
        cv2.circle(v, c, r + 1, (40, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(v, c, r, col, -1, cv2.LINE_AA)
    cv2.imwrite(str(path), v)


def overview_figure(path, name, gray, mask, centers, vf, um, d, sam_info):
    H, W = gray.shape
    wide = W / H > 2
    fig, axs = plt.subplots(2 if wide else 1, 1 if wide else 2, figsize=(18, 6.5) if wide else (16, 8))
    axs[0].imshow(gray, cmap="gray")
    ms = max(0.4, 600 / max(H, W) * d / 23 * 1.2)
    axs[0].plot(centers.x, centers.y, ".", color=C3, ms=ms)
    if not mask.all():
        axs[0].contour(mask, [0.5], colors=[C1], linewidths=0.6)
    t = f"{name}: {len(centers)} centres, d = {d:.1f} px = {d * um:.2f} µm"
    if sam_info:
        t += f",  vs SAM: P {sam_info['precision']:.3f} / R {sam_info['recall']:.3f}"
    axs[0].set_title(t)
    im = axs[1].imshow(vf, cmap="plasma", vmin=0, vmax=0.9)
    axs[1].set_title(f"local $V_f$ (Gaussian window σ = 3 d = {3 * d * um:.0f} µm),  global {np.nanmean(vf):.3f}")
    plt.colorbar(im, ax=axs[1], fraction=0.02 if wide else 0.045)
    for a in axs:
        a.set_axis_off()
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def zoom_figure(path, name, gray, mask, cand, d, size=None):
    """Three crops: densest, most resin-rich, and at the surface (or a random one) with kept / rejected."""
    size = int(size or 10 * d)
    H, W = gray.shape
    kept = cand[cand.keep]
    xy = kept[["x", "y"]].to_numpy()
    edge = distance_transform_edt(mask)
    best = {}
    for y0 in range(0, max(H - size, 1), size // 2):
        for x0 in range(0, max(W - size, 1), size // 2):
            m = mask[y0:y0 + size, x0:x0 + size]
            if m.mean() < 0.6:
                continue
            n = in_box(xy, (x0, y0, x0 + size, y0 + size)).sum()
            surf = m.mean() < 0.97
            for key, score in (("dense", n), ("resin-rich", -n if n >= 5 else -1e9),
                               ("surface", -abs(n - 30) if surf else -1e9)):
                if key not in best or score > best[key][0]:
                    best[key] = (score, x0, y0)
    if best.get("surface", (-1e9,))[0] <= -1e9:
        best.pop("surface", None)
    fig, axs = plt.subplots(1, len(best), figsize=(5.5 * len(best), 5.8))
    axs = np.atleast_1d(axs)
    for a, (key, (_, x0, y0)) in zip(axs, best.items()):
        box = (x0, y0, x0 + size, y0 + size)
        a.imshow(gray[y0:y0 + size, x0:x0 + size], cmap="gray")
        sub = cand[in_box(cand[["x", "y"]].to_numpy(), box)]
        k = sub[sub.keep]
        a.plot(k.x - x0, k.y - y0, "+", color=C3, ms=8, mew=1.5, label="centre")
        for col, mk, lab in (("pass_context", "x", "rejected: context"), ("pass_bright", "s", "rejected: brightness"),
                             ("pass_shape", "D", "rejected: shape")):
            r = sub[~sub[col]]
            a.plot(r.x - x0, r.y - y0, mk, mfc="none", mec=C2 if mk == "x" else C1, color=C2, ms=7, mew=1.3,
                   label=lab)
        a.set_title(f"{key} ({len(k)} centres)")
        a.set_axis_off()
    axs[0].legend(loc="lower left", fontsize=7)
    fig.suptitle(name)
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def summary_figure(path, summary, cells_all, nn_all, um):
    names = list(summary.name)
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
    x = np.arange(len(names))
    axs[0].bar(x - 0.2, summary.vf_global, 0.4, color=C1, label="LoG disks")
    if summary.vf_sam.notna().any():
        axs[0].bar(x + 0.2, summary.vf_sam, 0.4, color=C3, label="SAM masks")
    axs[0].set_xticks(x, names, rotation=30, ha="right")
    axs[0].set_ylabel("global $V_f$  →")
    axs[0].legend(fontsize=8)
    axs[0].set_ylim(0, 0.8)

    data = [cells_all[n].vf.to_numpy() for n in names]
    vp = axs[1].violinplot(data, positions=x, showmedians=True)
    for b in vp["bodies"]:
        b.set_facecolor(C2)
        b.set_alpha(0.5)
    axs[1].set_xticks(x, names, rotation=30, ha="right")
    axs[1].set_ylabel("$V_f$ per cell (Δ = 5 d)  →")
    axs[1].set_ylim(0, 1)

    for k, n in enumerate(names):
        nn = nn_all[n] * um
        axs[2].hist(nn, np.linspace(4, 20, 65), histtype="step", density=True, lw=1.4,
                    color=plt.get_cmap("plasma")(k / max(len(names), 2) * 0.85), label=n)
    axs[2].axvline(summary.d_um.median(), color=GRAY, ls="--", lw=1)
    axs[2].set_xlabel("nearest-neighbour centre distance (µm)  →")
    axs[2].legend(fontsize=8)
    axs[2].set_title("dashed: fibre diameter")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default="data/dataset_veit", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/dataset_veit/fibre_centers"))
    ap.add_argument("--params", type=Path, default=Path("results/dataset_veit/fibre_centers/Tape_1_params.csv"),
                    help="filter parameters tuned in the notebook (defaults of fibre_centers if missing)")
    ap.add_argument("--sam", nargs="*", default=["results/dataset_veit/results_02", "results/dataset_veit/e60_p256",
                                                  "results/dataset_veit/results"])
    ap.add_argument("--um_per_px", type=float, default=0.293018, help="20x objective")
    ap.add_argument("--d_px", type=float, default=23.3, help="fallback fibre diameter (px)")
    ap.add_argument("--no-circles", dest="circles", action="store_false",
                    help="skip the circle fit (centres = Voronoi refinement, disks of diameter d)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    kw, log_scale, nms = {}, 0.7, 0.4
    if args.params.exists():
        p = pd.read_csv(args.params, index_col=0).iloc[:, 0]
        kw = {k: float(p[k]) for k in FILTER_KEYS if k in p}
        log_scale, nms = float(p.get("log_scale", 0.7)), float(p.get("nms", 0.4))
    print("detector:", {"log_scale": log_scale, "nms": nms, **kw})

    rows, cells_all, nn_all = [], {}, {}
    for f in sorted(args.folder.glob("*.tif*")):
        name = f.stem
        gray = to_gray(tifffile.imread(f))
        H, W = gray.shape
        sam_h5 = find_sam(name, args.sam)
        sam_xy = None
        if sam_h5 is not None:
            s = read_instance_centroids(sam_h5)
            if tuple(s["image_shape"]) == (H, W):
                full = s["areas"] >= 0.3 * np.median(s["areas"])
                sam_xy = s["centroids"][full]
                d, d_src = 2 * np.sqrt(np.median(s["areas"][full]) / np.pi), "SAM"
        if sam_xy is None:
            d, n_blob = blob_diameter(gray)
            d, d_src = (d, f"blobs ({n_blob})") if d else (args.d_px, "fallback")
        mask = specimen_mask(gray, d)

        det = detect_centers(gray, mask, d, scale=log_scale, nms=nms, circles=args.circles, **kw)
        centers, cand = det["centers"], det["candidates"]
        xy = centers[["x", "y"]].to_numpy()
        d_fib = 2 * centers.r_fit.to_numpy() if args.circles else d          # per-fibre diameter (NaN -> median)
        vf = local_vf_map(xy, d_fib, mask, 3 * d)
        disks = render_center_disks(xy, d_fib, mask.shape, mask)
        cells = vf_cells(xy, d_fib, mask, 5 * d, min_cover=0.5)
        nn = nn_distance(xy)
        row = {"name": name, "height": H, "width": W, "d_px": d, "d_um": d * args.um_per_px, "d_source": d_src,
               "specimen_frac": mask.mean(), "area_mm2": mask.sum() * (args.um_per_px / 1000) ** 2,
               "n_candidates": len(cand), "n_centers": len(centers),
               "rej_context": int((~cand.pass_context).sum()), "rej_bright": int((~cand.pass_bright).sum()),
               "rej_shape": int((~cand.pass_shape).sum()),
               "n_filled": int((centers.source == "fill").sum()) if "source" in centers else 0,
               "density_per_mm2": len(centers) / (mask.sum() * (args.um_per_px / 1000) ** 2),
               "vf_global": disks[mask].mean(), "vf_cell_mean": cells.vf.mean(), "vf_cell_sd": cells.vf.std(),
               "vf_cell_p05": cells.vf.quantile(0.05), "vf_cell_p95": cells.vf.quantile(0.95), "n_cells": len(cells),
               "nn_median_um": np.median(nn) * args.um_per_px,
               "nn_below_d_frac": float((nn < 0.9 * d).mean()), "sam_h5": str(sam_h5) if sam_xy is not None else ""}
        if args.circles:
            r_ok = centers.r_fit.dropna()
            row.update(circle_ok=float(centers.circle_ok.mean()), d_fit_um=2 * r_ok.median() * args.um_per_px,
                       d_fit_sd_um=2 * r_ok.std() * args.um_per_px,
                       vf_global_nominal=render_center_disks(xy, d, mask.shape, mask)[mask].mean())
        sam_info = None
        if sam_xy is not None:
            sam_info = match_centers(sam_xy, xy + 0.5, 0.5 * d)     # SAM centroids: pixel centre at index + 0.5
            with h5py.File(sam_h5, "r") as hf:
                fib = (hf["labels"][()] > 0) & mask
            row.update(n_sam=len(sam_xy), precision=sam_info["precision"], recall=sam_info["recall"],
                       f1=sam_info["f1"], pos_err_um=np.median(sam_info["p_error"]) * args.um_per_px,
                       vf_sam=fib[mask].mean())
        rows.append(row)
        cells_all[name], nn_all[name] = cells, nn

        cols = ["x", "y", "r_fit", "circle_ok", "arc", "source", "x_pre", "y_pre", "x_log", "y_log", "response", "bright",
                "fibre_frac", "edge_dist", "hess_ratio"]
        out = centers[[c for c in cols if c in centers]].copy()
        if "r_fit" in out:
            out["d_fit_um"] = 2 * out.r_fit * args.um_per_px
        out["x_um"], out["y_um"] = out.x * args.um_per_px, out.y * args.um_per_px
        out.round(3).to_csv(args.out / f"{name}_log_centers.csv", index=False)
        cells.assign(x_um=cells.cx * args.um_per_px, y_um=cells.cy * args.um_per_px).round(4) \
            .to_csv(args.out / f"{name}_vf_cells.csv", index=False)
        overview_figure(args.out / f"{name}_overview.png", name, gray, mask, centers, vf, args.um_per_px, d, sam_info)
        zoom_figure(args.out / f"{name}_zoom.png", name, gray, mask, cand, d)
        overlay_image(args.out / f"{name}_centers_overlay.png", gray, centers, mask, d)
        print(f"{name}: {H}x{W}, d {d:.1f} px ({d_src}), {len(centers)} centres, V_f {row['vf_global']:.3f}"
              + (f" (nominal d {row['vf_global_nominal']:.3f}), circle ok {row['circle_ok']:.1%}, "
                 f"d_fit {row['d_fit_um']:.2f} ± {row['d_fit_sd_um']:.2f} µm" if args.circles else "")
              + (f", vs SAM P {row['precision']:.3f} R {row['recall']:.3f}, V_f SAM {row['vf_sam']:.3f}"
                 if sam_info else ""))

    summary = pd.DataFrame(rows)
    for c in ("vf_sam", "precision", "recall", "vf_global_nominal", "d_fit_um"):
        if c not in summary:
            summary[c] = np.nan
    summary.round(4).to_csv(args.out / "summary.csv", index=False)
    summary_figure(args.out / "summary.png", summary, cells_all, nn_all, args.um_per_px)
    print(summary[["name", "d_um", "d_fit_um", "n_centers", "density_per_mm2", "vf_global", "vf_global_nominal", "vf_cell_sd", "vf_sam",
                   "precision", "recall"]].round(3).to_string(index=False))
    print("written to", args.out)


if __name__ == "__main__":
    main()
