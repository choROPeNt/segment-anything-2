"""
Ellipse fit and ply segmentation of the CF/PA6 micrographs: fibre inclination per ply.

A fibre cut at angle psi to the section normal is an ellipse, a/b = 1/cos(psi), minor axis = fibre
diameter, major axis along the fibre's projection. In the +-15° laminates cut across 0° every ply should
show psi ≈ 15°; the major-axis direction chi tells the ply families apart when the fibres are also tilted
out of plane (one family to each side, a hypothesis to be checked against the layup).

Per micrograph: ellipses at the LoG / circle-fit centres (scripts/log_centers_dataset.py), ply interfaces
as resin-rich seams (sam2.addons.ply_boundaries), manual corrections from <image>_interface_fixes.csv if
present, optionally moved locally to where the fibre orientation changes family (--refine,
sam2.addons.refine_interfaces, experimental). chi is measured relative to the local ply direction
(sam2.addons.local_ply_angle: a ply rotated within the section rotates both families' ellipses alike, so
waviness and inclination drop out of the family signal; --no-ply-angle for chi in image axes). Mean shape
tensor per ply. The tapes have no plies: they are the control (psi there = measurement floor).

    python scripts/ply_orientation.py
    python scripts/ply_orientation.py --images Laminat_P0_1 --min-thickness-d 10

Interface fixes (--fixes-dir, default --out): <image>_interface_fixes.csv with columns interface, x_um, y_um
(µm in the figure's axes; interfaces numbered top to bottom from 0 as labelled in <image>_plies.png):
    points for an existing interface    replace it between the first and last point
    points for a new index (>= count)   add an interface through them (flat to the edges; y <= 0 or >= the
                                        image height there = leaves the image)
    a row with x_um empty               deletes that interface

Writes to --out (default results/dataset_veit/ply_orientation/):
    <image>_ellipses.csv   per fibre: x, y, ply, a, b, theta (deg, image axes), ok, ...
    <image>_plies.csv      per ply: n, ratio, psi, chi (deg, y up, relative to the ply), chi_image (image axes),
                           bootstrap SDs, dchi, family, thickness (median vertical distance between its
                           interfaces) and its IQR, edge (cut by the image top or bottom)
    <image>_interfaces.npy (k, W) interface y per image column
    <image>_plies.png      micrograph with interfaces, plies coloured by family, psi / chi per ply
    summary.csv            per image: psi, chi, d from minor axis, lambda and lambda / cos(psi), mean interface
                           angle, +-theta frame fit (pm_theta_frame: theta, yaw, pitch, chi0, per-family psi / chi)
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from matplotlib.patches import Ellipse

from sam2.addons import (apply_interface_fixes, assign_plies, fit_ellipses, gray_image, intensity_levels,
                         interface_angle, local_ply_angle, mean_inclination, ply_boundaries, ply_orientation,
                         ply_thickness, pm_theta_frame, refine_interfaces, shape_tensor, specimen_mask)

IMAGES = ["Laminat_P0_1", "Laminat_P3_5", "Laminat_Ref_2", "Tape_1", "Tape_2"]
LABEL = {"Laminat_P0_1": "Laminate P0", "Laminat_P3_5": "Laminate P3", "Laminat_Ref_2": "Laminate Ref",
         "Tape_1": "Tape 1", "Tape_2": "Tape 2"}
FAMILY_COLOR = {1: "#f0f921", -1: "#0d0887", 0: "#9c179e"}           # plasma ends; 0 = undecided


def levels_of(gray, mask):
    """Resin / fibre grey levels with the detector's Otsu threshold (median 3 filter)."""
    med = cv2.medianBlur(gray, 3)
    thr, _ = cv2.threshold(med[mask].astype(np.uint8)[None], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return intensity_levels(gray, mask, thr)


def plot(gray, name, ell, bounds, plies, out, um_per_px, fixes=None):
    H, W = gray.shape
    s = 1400 / max(H, W)
    small = cv2.resize(gray, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 7 * H / W + 0.6), gridspec_kw={"width_ratios": [3, 1]})
    ax.imshow(small, cmap="gray", extent=(0, W * um_per_px, H * um_per_px, 0))
    ok = ell.ok.to_numpy()
    fam = dict(zip(plies.ply, plies.family))
    for k in plies.ply:
        sel = ok & (ell.ply.to_numpy() == k)
        ax.scatter(ell.x[sel] * um_per_px, ell.y[sel] * um_per_px, s=0.4, lw=0,
                   c=FAMILY_COLOR[fam[k]], alpha=0.5, rasterized=True)
    xs = np.arange(W) * um_per_px
    for i, yb in enumerate(bounds):
        ins = (yb >= 0) & (yb < H)
        ax.plot(xs, np.where(ins, yb, np.nan) * um_per_px, c="#fb9f3a", lw=1.2)
        if ins.any():                                         # interface number, for the fixes CSV
            j = int(np.argmax(ins)) + int(0.01 * W)
            j = min(j, W - 1)
            ax.text(xs[j], yb[j] * um_per_px, str(i), fontsize=7, color="k", ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="#fb9f3a", ec="none"))
    if fixes is not None and len(fixes):
        f = fixes.dropna(subset=["x_um"])
        ax.scatter(f.x_um, f.y_um, marker="x", s=18, c="#bd3786", lw=1.2, zorder=5)
    ax.set_xticks(np.arange(0, W * um_per_px, 100), minor=True)
    ax.set_yticks(np.arange(0, H * um_per_px, 100), minor=True)
    ax.grid(which="minor", c="w", lw=0.3, alpha=0.5)
    ax.set_xlim(0, W * um_per_px); ax.set_ylim(H * um_per_px, 0)
    ax.set_xlabel("x / µm"); ax.set_ylabel("y / µm")
    ax.set_title(f"{LABEL.get(name, name)}: {len(bounds)} interfaces, {len(plies)} plies")

    # per ply: mean ellipse (ellipticity exaggerated), psi and chi (chi: y up, as drawn)
    n = len(plies)
    bx.set_xlim(-0.8, 3.2); bx.set_ylim(-n + 0.4, 0.6); bx.set_aspect("equal"); bx.axis("off")
    for i, (_, p) in enumerate(plies.sort_values("ply").iterrows()):
        if not np.isfinite(p.ratio):
            continue
        ex = 1 + 15 * (p.ratio - 1)
        bx.add_patch(Ellipse((0, -i), 0.8 * ex ** 0.5, 0.8 / ex ** 0.5, angle=p.chi,
                             fc=FAMILY_COLOR[int(p.family)], ec="k", lw=0.6))
        bx.text(0.7, -i, f"ply {int(p.ply)}: ψ {p.psi:4.1f}°, χ {p.chi:+5.1f}°\nn {int(p.n)}", va="center",
                fontsize=7)
    bx.set_title("mean ellipse per ply, top to bottom\n(ellipticity 15x; χ relative to the ply;\n"
                 "colour = family)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"{name}_plies.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="+", default=IMAGES)
    ap.add_argument("--data", type=Path, default=Path("data/dataset_veit"))
    ap.add_argument("--centers", type=Path, default=Path("results/dataset_veit/fibre_centers"))
    ap.add_argument("--out", type=Path, default=Path("results/dataset_veit/ply_orientation"))
    ap.add_argument("--um-per-px", type=float, default=0.293018, help="micrograph pixel size (20x)")
    ap.add_argument("--min-thickness-d", type=float, default=7.0, help="minimum ply thickness in d")
    ap.add_argument("--resin-frac", type=float, default=0.6,
                    help="interface: mean fibre fraction along it below this fraction of the median")
    ap.add_argument("--refine", action="store_true",
                    help="experimental: move interfaces locally to the change of fibre family "
                         "(refine_interfaces; weak signal at 20x, off by default)")
    ap.add_argument("--fixes-dir", type=Path, default=None,
                    help="folder with <image>_interface_fixes.csv (default: --out)")
    ap.add_argument("--no-ply-angle", action="store_true",
                    help="chi in image axes instead of relative to the local ply direction")
    ap.add_argument("--no-plies", nargs="*", default=["Tape_1", "Tape_2"], help="images without plies")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fixes_dir = args.fixes_dir or args.out
    summ = pd.read_csv(args.centers / "summary.csv").set_index("name")

    rows = []
    for name in args.images:
        gray = gray_image(tifffile.imread(args.data / f"{name}.tif"))
        d = float(summ.loc[name, "d_px"])
        mask = specimen_mask(gray, d)
        c = pd.read_csv(args.centers / f"{name}_log_centers.csv")
        c = c[np.isfinite(c[["x", "y"]].to_numpy()).all(axis=1)].reset_index(drop=True)
        xy = c[["x", "y"]].to_numpy(float)
        r = c["r_fit"].to_numpy(float)
        r = np.where(np.isfinite(r), r, np.nanmedian(r))

        ell = fit_ellipses(gray, xy, d, levels_of(gray, mask))
        if name in args.no_plies:
            bounds = np.zeros((0, gray.shape[1]))
        else:
            pb = ply_boundaries(xy, r, gray.shape, d, mask, min_thickness_d=args.min_thickness_d,
                                resin_frac=args.resin_frac)
            bounds = pb["y"]
        fixes = None
        fx_path = fixes_dir / f"{name}_interface_fixes.csv"
        if len(bounds) and fx_path.exists():
            fixes = pd.read_csv(fx_path)
            fx = pd.DataFrame({"interface": fixes.interface, "x": fixes.x_um / args.um_per_px,
                               "y": fixes.y_um / args.um_per_px})
            bounds = apply_interface_fixes(bounds, fx, gray.shape[0])
            print(f"{name}: {fixes.interface.nunique()} interface(s) fixed from {fx_path.name}")
        ell.insert(0, "y", xy[:, 1]); ell.insert(0, "x", xy[:, 0])
        ell.insert(2, "ply", assign_plies(xy, bounds))
        if len(bounds) and args.refine:                     # move interfaces to the change of family
            plies = ply_orientation(ell.ply, ell.a, ell.b, ell.theta)
            chi_ref = float((plies.chi - plies.dchi).iloc[0])
            bounds = refine_interfaces(bounds, xy, ell.ply, ell.a, ell.b, ell.theta,
                                       dict(zip(plies.ply, plies.family)), chi_ref, d, phi=pb["phi"],
                                       cell=pb["cell"])
            ell["ply"] = assign_plies(xy, bounds)
        ang = np.zeros(len(xy)) if args.no_ply_angle else local_ply_angle(xy, bounds, d)
        ell.insert(3, "ply_angle", ang)
        theta_ply = ell.theta + ang                         # chi relative to the ply = chi - angle
        plies = ply_orientation(ell.ply, ell.a, ell.b, theta_ply)
        raw = ply_orientation(ell.ply, ell.a, ell.b, ell.theta).set_index("ply")
        plies.insert(5, "chi_image", plies.ply.map(raw.chi))
        th = ply_thickness(bounds, gray.shape[0])
        plies["thickness_um"] = plies.ply.map(lambda k: th.get(k, {}).get("thickness_px", np.nan)) * args.um_per_px
        plies["thickness_iqr_um"] = plies.ply.map(lambda k: th.get(k, {}).get("thickness_iqr_px", np.nan)) \
            * args.um_per_px
        plies["edge"] = plies.ply.map(lambda k: th.get(k, {}).get("edge", True))

        ell.to_csv(args.out / f"{name}_ellipses.csv", index=False)
        plies.to_csv(args.out / f"{name}_plies.csv", index=False)
        np.save(args.out / f"{name}_interfaces.npy", bounds)
        plot(gray, name, ell, bounds, plies, args.out, args.um_per_px, fixes)

        m = mean_inclination(shape_tensor(ell.a, ell.b, ell.theta))
        lam = float(summ.loc[name, "density_per_mm2"])
        good = plies[plies.family != 0]
        frame = pm_theta_frame(ell.ply, ell.a, ell.b, theta_ply, dict(zip(plies.ply, plies.family)))
        rows.append({"name": name, "ellipse_ok": float(ell.ok.mean()), "n_plies": len(plies),
                     "psi": m["psi"], "chi": m["chi"], "ratio": m["ratio"],
                     "psi_ply_median": float(good.psi.median()) if len(good) else np.nan,
                     "n_plus": int((good.family > 0).sum()), "n_minus": int((good.family < 0).sum()),
                     "d_minor_um": 2 * float(ell.b.median()) * args.um_per_px,
                     "d_major_um": 2 * float(ell.a.median()) * args.um_per_px,
                     "d_circle_um": float(summ.loc[name, "d_fit_um"]),
                     "lambda_per_mm2": lam, "lambda_perp_per_mm2": lam / np.cos(np.radians(m["psi"])),
                     "interface_angle": interface_angle(bounds), **frame})
        print(f"{name:14s} ellipses ok {ell.ok.mean():.2f}  psi {m['psi']:5.1f}°  chi {m['chi']:+6.1f}°  "
              f"{len(plies):2d} plies", flush=True)
        with pd.option_context("display.width", 160, "display.precision", 2):
            print(plies[["ply", "n", "psi", "psi_sd", "chi", "chi_sd", "chi_image", "family", "thickness_um",
                         "edge"]]
                  .to_string(index=False))

    pd.DataFrame(rows).to_csv(args.out / "summary.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
