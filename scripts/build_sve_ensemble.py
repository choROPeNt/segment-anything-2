"""
SVE ensemble of the CF/PA6 micrographs for FFTjax (scripts/paper/spr_simulate.py there).

Per micrograph: the LoG fibre centres and circle-fit radii (scripts/log_centers_dataset.py) are drawn as
disk instances on non-overlapping square windows that lie completely inside the specimen, at a pixel size
of their own (default 480 px for 84.1 um = 0.175 um/px, the grid of FFTjax's spr_simulate.yaml). Fibres
without an accepted circle fit get the image's median diameter. Touching disks are split by the
radius-weighted nearest centre, so every fibre stays its own instance (FFTjax pulls them apart to
fiber_gap_um).

    python scripts/build_sve_ensemble.py                                   # the three laminates
    python scripts/build_sve_ensemble.py --images Laminat_P0_1 Tape_1 --n-px 240

Writes to --out (default results/dataset_veit/sve_fftjax/):
    ensemble.npz        labels (N, w, w) uint16 (1..k per window), windows (N, w, w) uint8 (fibre),
                        sample, image, phi, n_fibers, x0_um, y0_um (window corner in the micrograph),
                        settings (json) -- what spr_simulate.py reads (labels, phi, sample, image)
    ensemble.csv        one row per SVE
    spr_simulate_laminates.yaml   FFTjax config: spr_simulate.yaml with this ensemble and window_um
    <image>_windows.png  micrograph with the SVE windows, sve_examples.png, sve_phi.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.patches import Rectangle

from sam2.addons import gray_image, inside_windows, relabel_window, render_disk_labels, specimen_mask

LAMINATES = ["Laminat_P0_1", "Laminat_P3_5", "Laminat_Ref_2"]
LABEL = {"Laminat_P0_1": "Laminate P0", "Laminat_P3_5": "Laminate P3", "Laminat_Ref_2": "Laminate Ref",
         "Tape_1": "Tape 1", "Tape_2": "Tape 2"}
FFTJAX_CONFIG = Path.home() / "Projects/FFTjax/configs/simulation/spr_simulate.yaml"


def fibre_table(path: Path, um_per_px: float):
    """Centres (x, y) and radii in µm; radius NaN (no accepted circle fit) -> median."""
    c = pd.read_csv(path)
    xy = (c[["x", "y"]].to_numpy(float) + 0.5) * um_per_px
    r = c["r_fit"].to_numpy(float) if "r_fit" in c else np.full(len(c), np.nan)
    ok = np.isfinite(xy).all(1)
    xy, r = xy[ok], r[ok]
    r = np.where(np.isfinite(r) & (r > 0), r, np.nanmedian(r)) * um_per_px
    return xy, r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="+", default=LAMINATES)
    ap.add_argument("--data", type=Path, default=Path("data/dataset_veit"))
    ap.add_argument("--centers", type=Path, default=Path("results/dataset_veit/fibre_centers"))
    ap.add_argument("--out", type=Path, default=Path("results/dataset_veit/sve_fftjax"))
    ap.add_argument("--um-per-px", type=float, default=0.293018, help="micrograph pixel size (20x)")
    ap.add_argument("--edge-um", type=float, default=84.1, help="SVE edge (FFTjax spr_simulate: 84.1 um)")
    ap.add_argument("--n-px", type=int, default=480, help="SVE grid (FFTjax spr_simulate: 480)")
    ap.add_argument("--stride-um", type=float, default=None, help="window step (default: the edge)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    px_um = args.edge_um / args.n_px
    summ = pd.read_csv(args.centers / "summary.csv").set_index("name")

    ens = {k: [] for k in ("labels", "sample", "image", "phi", "n_fibers", "x0_um", "y0_um")}
    for name in args.images:
        gray = gray_image(tifffile.imread(args.data / f"{name}.tif"))
        d_px = float(summ.loc[name, "d_px"])
        mask = specimen_mask(gray, d_px)
        xy, r = fibre_table(args.centers / f"{name}_log_centers.csv", args.um_per_px)
        corners = inside_windows(mask, args.um_per_px, args.edge_um, args.stride_um)
        for x0, y0 in corners:
            lab = relabel_window(render_disk_labels(xy, r, (x0, y0), args.n_px, px_um))
            ens["labels"].append(lab)
            ens["sample"].append(LABEL.get(name, name)); ens["image"].append(name)
            ens["phi"].append(float((lab > 0).mean())); ens["n_fibers"].append(int(lab.max()))
            ens["x0_um"].append(x0); ens["y0_um"].append(y0)
        phis = np.array(ens["phi"][-len(corners):]) if corners else np.array([np.nan])
        print(f"{name:14s} d = {d_px * args.um_per_px:.2f} um ({d_px * args.um_per_px / px_um:.1f} px/d in the SVE), "
              f"{len(corners):4d} SVEs, phi {np.nanmean(phis):.3f} ± {np.nanstd(phis):.3f}", flush=True)

        fig, ax = plt.subplots(figsize=(8, 8 * gray.shape[0] / gray.shape[1]))
        ax.imshow(gray, cmap="gray")
        for x0, y0 in corners:
            ax.add_patch(Rectangle((x0 / args.um_per_px - 0.5, y0 / args.um_per_px - 0.5),
                                   args.edge_um / args.um_per_px, args.edge_um / args.um_per_px,
                                   fill=False, ec="#fb9f3a", lw=0.8))
        ax.set_title(f"{LABEL.get(name, name)}: {len(corners)} SVEs of {args.edge_um:g} µm")
        ax.axis("off")
        fig.savefig(args.out / f"{name}_windows.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    labels = np.stack(ens["labels"])
    out = {"labels": labels, "windows": (labels > 0).astype(np.uint8),
           "sample": np.array(ens["sample"]), "image": np.array(ens["image"]),
           "phi": np.array(ens["phi"]), "n_fibers": np.array(ens["n_fibers"]),
           "x0_um": np.array(ens["x0_um"]), "y0_um": np.array(ens["y0_um"]),
           "settings": json.dumps({"images": args.images, "edge_um": args.edge_um, "n_px": args.n_px,
                                   "px_um": px_um, "stride_um": args.stride_um or args.edge_um,
                                   "source": "LoG centres + circle-fit radii, disks"})}
    np.savez_compressed(args.out / "ensemble.npz", **out)
    pd.DataFrame({k: out[k] for k in ("sample", "image", "phi", "n_fibers", "x0_um", "y0_um")}).rename_axis(
        "index").to_csv(args.out / "ensemble.csv")
    print(f"{len(labels)} SVEs of {args.n_px}² px ({px_um:.4f} um/px) -> {args.out / 'ensemble.npz'}")

    # FFTjax config: same chain, this ensemble and window; materials still the template's
    if FFTJAX_CONFIG.exists():
        txt = FFTJAX_CONFIG.read_text()
        lines, prev = [], ""
        for line in txt.splitlines():
            prev = line if not line.startswith(" ") else prev
            if line.startswith("ensemble:"):
                line = f"ensemble: {(args.out / 'ensemble.npz').resolve()}   # CF/PA6 laminates, LoG centres"
            elif line.strip().startswith("enabled:") and "cure" in prev:
                line = "  enabled: false            # PA6 is a thermoplastic: no cure step"
            elif line.strip().startswith("window_um:"):
                line = f"  window_um: {args.edge_um:g}           # SVE edge ({args.n_px} px at {px_um:.4f} um/px)"
            lines.append(line)
        head = ("# CF/PA6 laminate SVEs from segment-anything-2/scripts/build_sve_ensemble.py.\n"
                "# NOTE: materials and cure card are still the template's (RTM6 / AS4 carbon): set the PA6 matrix\n"
                "# and the carbon fibre of the tapes before using the results. Cure is switched off (PA6 thermoplastic).\n")
        (args.out / "spr_simulate_laminates.yaml").write_text(head + "\n".join(lines) + "\n")

    # examples and phi histogram
    names = list(dict.fromkeys(out["image"]))
    fig, axs = plt.subplots(len(names), 4, figsize=(12, 3 * len(names)), squeeze=False)
    rng = np.random.default_rng(0)
    for row, name in zip(axs, names):
        idx = np.nonzero(out["image"] == name)[0]
        pick = idx[np.argsort(out["phi"][idx])[np.linspace(0, len(idx) - 1, 4).astype(int)]]
        for ax, k in zip(row, pick):
            lab = out["labels"][k].astype(float)
            perm = np.r_[0, rng.permutation(int(lab.max())) + 1]
            ax.imshow(np.where(lab > 0, perm[lab.astype(int)] % 9 + 1, 0), cmap="plasma", vmin=0, vmax=10,
                      interpolation="nearest")
            ax.set_title(f"{LABEL.get(name, name)} #{k}: φ = {out['phi'][k]:.2f}", fontsize=10)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out / "sve_examples.png", dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name, col in zip(names, plt.get_cmap("plasma")(np.linspace(0.1, 0.7, len(names)))):
        ax.hist(out["phi"][out["image"] == name], bins=np.linspace(0, 1, 41), histtype="step", lw=2, color=col,
                label=f"{LABEL.get(name, name)} ({(out['image'] == name).sum()})")
    ax.set_xlabel("φ per SVE  →"); ax.set_ylabel("SVEs  →"); ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.out / "sve_phi.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
