"""
Merge the final RTM segmentations from results/<dataset> into the image folders data/<dataset>, so each
data/<dataset> is one self-contained dataset (image + cleaned instance segmentation).

    python scripts/build_rtm_dataset.py                                   # 40 %, 50 %, 60 %
    python scripts/build_rtm_dataset.py "RTM_2-1_Mikroskopie_40%_crop"   # one dataset

Per image  data/<dataset>/<group>/<sub>/<stem>.tiff  (unchanged) it writes next to it:
    <stem>.tiff.labeling   Labkit labeling of the final labels (opens with the image in Labkit)
    <stem>.labels.tiff     uint16 instance label map, 0 = resin / background, 1..n fibres (zlib)
                           (cleaned: detached specks of an id < 2 % / 50 px dropped, a second real piece
                           of an id, i.e. two fibres sharing one id, gets its own id)
    <stem>.fibres.csv      one row per fibre: id, area, centroid, bbox, equivalent diameter, circularity,
                           axis ratio, solidity, touches_border (all in px)
and per dataset  data/<dataset>/index.csv  (one row per image: n fibres, fibre area fraction, median
diameter, QC counts (small = interior fibres < 0.3 median area), provenance of the labels).

The labels are taken from the h5 in results/ ("labels" = the cleaned Labkit labeling merged back, see
scripts/labkit_to_h5.py). Before writing, every image is checked: the h5 image must equal the data image,
and the .tiff.labeling next to the h5 must not be newer than its merge (else run scripts/run_merge_local.sh
first). results/ is not changed.
"""

import argparse
import contextlib
import io
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tifffile
from skimage.measure import regionprops_table

from sam2.addons import separate_label_pieces
from sam2.addons.labelkit_io import export_labels_to_labelkit
from sam2.addons.specimen_store import read_labkit_labels

DATASETS = ["RTM_2-1_Mikroskopie_40%_crop", "RTM_2-2_Mikroskopie_50%_crop", "RTM_2-3_Mikroskopie_60%_crop"]


def relabel(lab):
    """Consecutive ids 1..n in raster order of first appearance (stable for re-runs)."""
    ids, first = np.unique(lab.ravel(), return_index=True)
    order = ids[np.argsort(first)]
    order = order[order != 0]
    lut = np.zeros(int(lab.max()) + 1, np.uint32)
    lut[order] = np.arange(1, len(order) + 1)
    return lut[lab]


def fibre_table(lab):
    t = pd.DataFrame(regionprops_table(lab, properties=(
        "label", "area", "centroid", "bbox", "equivalent_diameter_area", "perimeter",
        "axis_major_length", "axis_minor_length", "solidity", "num_pixels")))
    H, W = lab.shape
    t = t.rename(columns={"label": "id", "centroid-0": "y", "centroid-1": "x", "bbox-0": "y0", "bbox-1": "x0",
                          "bbox-2": "y1", "bbox-3": "x1", "equivalent_diameter_area": "d_eq"})
    t["circularity"] = (4 * np.pi * t.area / np.maximum(t.perimeter, 1) ** 2).clip(upper=1)
    t["axis_ratio"] = t.axis_minor_length / np.maximum(t.axis_major_length, 1e-9)
    t["touches_border"] = (t.y0 == 0) | (t.x0 == 0) | (t.y1 == H) | (t.x1 == W)
    return t[["id", "area", "x", "y", "x0", "y0", "x1", "y1", "d_eq", "circularity", "axis_ratio", "solidity",
              "touches_border"]]


def split_labels(lab):
    """Number of ids made of more than one connected piece."""
    from scipy.ndimage import find_objects, label
    n = 0
    for i, sl in enumerate(find_objects(lab), 1):
        if sl is not None and label(lab[sl] == i)[1] > 1:
            n += 1
    return n


def build(ds, overwrite_labeling=True, dry_run=False):
    src, dst = Path("results") / ds, Path("data") / ds
    rows, problems = [], []
    h5s = sorted(src.rglob("*.h5"))
    print(f"=== {ds}: {len(h5s)} h5")
    for k, f in enumerate(h5s, 1):
        t0 = time.time()
        rel = f.parent.relative_to(src)
        stem = f.name.split(".checkpoint")[0]
        img_p = dst / rel / f"{stem}.tiff"
        res_tif = f.with_suffix(".tiff")
        res_lab = res_tif.with_name(res_tif.name + ".labeling")
        with h5py.File(f, "r") as hf:
            a = dict(hf.attrs)
            lab = hf["labels"][()]
            im = hf["image"][()]
        # --- checks
        if not img_p.exists():
            problems.append(f"{stem}: image missing in data/"); continue
        if not np.array_equal(tifffile.imread(img_p), im):
            problems.append(f"{stem}: h5 image differs from {img_p}"); continue
        merged = a.get("labkit_merged_at")
        if res_lab.exists():
            lab_t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(res_lab.stat().st_mtime))
            if merged is None or lab_t > merged:
                # never merged or edited after the merge: only fine if it equals the h5 labels
                if not np.array_equal(read_labkit_labels(res_lab) > 0, lab > 0):
                    problems.append(f"{stem}: {res_lab.name} has edits not merged into the h5 "
                                    f"(run scripts/run_merge_local.sh)"); continue
        # clean: specks of an id are dropped, a second real piece (two fibres with one id) gets its own id
        lab, clean = separate_label_pieces(relabel(lab), min_piece=0.02, min_px=50)
        lab = relabel(lab).astype(np.uint16)
        fib = fibre_table(lab)
        med_area = fib.area.median()
        interior = ~fib.touches_border
        row = {"group": rel.parts[0].rstrip("_"), "sub": rel.parts[-1], "image": str(img_p.relative_to(dst)),
               "height": lab.shape[0], "width": lab.shape[1], "n_fibres": len(fib),
               "n_interior": int((~fib.touches_border).sum()), "fibre_area_fraction": float((lab > 0).mean()),
               "median_area_px": med_area, "median_d_eq_px": fib.d_eq.median(),
               "qc_small (<0.3 median)": int((interior & (fib.area < 0.3 * med_area)).sum()),
               "qc_large (>2 median)": int((fib.area > 2 * med_area).sum()),
               "qc_split_ids": split_labels(lab), "cleaned_specks": clean["dropped_pieces"],
               "cleaned_specks_px": clean["dropped_px"], "cleaned_new_ids": clean["new_ids"],
               "labkit_merged_at": merged, "finish_at": a.get("finish_at"), "source_h5": str(f)}
        rows.append(row)
        if not dry_run:
            tifffile.imwrite(img_p.with_name(f"{stem}.labels.tiff"), lab, compression="zlib")
            fib.round(4).to_csv(img_p.with_name(f"{stem}.fibres.csv"), index=False)
            out_lab = img_p.with_name(img_p.name + ".labeling")
            if overwrite_labeling or not out_lab.exists():
                H, W = lab.shape
                meta = {"interval": {"min": [0, 0], "max": [W - 1, H - 1], "n": 2},
                        "pixelSizes": [{"size": 1.0}, {"size": 1.0}]}
                with contextlib.redirect_stdout(io.StringIO()):
                    export_labels_to_labelkit(lab, range(1, int(lab.max()) + 1), out_lab, meta)
        print(f"[{k}/{len(h5s)}] {rel}/{stem}: {len(fib)} fibres, fraction {row['fibre_area_fraction']:.3f}, "
              f"specks dropped {clean['dropped_pieces']}, ids split {clean['new_ids']}, "
              f"QC small/large/split {row['qc_small (<0.3 median)']}/{row['qc_large (>2 median)']}/{row['qc_split_ids']}"
              f"  ({time.time() - t0:.0f} s)")
    idx = pd.DataFrame(rows)
    if not dry_run and len(idx):
        idx.to_csv(dst / "index.csv", index=False)
    for p in problems:
        print("PROBLEM", p)
    return idx, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="*", default=DATASETS)
    ap.add_argument("--keep_labeling", action="store_true", help="do not overwrite an existing <stem>.tiff.labeling in data/")
    ap.add_argument("--dry_run", action="store_true", help="checks and statistics only, write nothing")
    args = ap.parse_args()
    summary = []
    for ds in args.datasets:
        ds = Path(ds.rstrip("/")).name
        idx, problems = build(ds, not args.keep_labeling, args.dry_run)
        if len(idx):
            summary.append({"dataset": ds, "images": len(idx), "fibres": int(idx.n_fibres.sum()),
                            "fibre_area_fraction": round(idx.fibre_area_fraction.mean(), 3),
                            "median_d_eq_px": round(idx.median_d_eq_px.median(), 1),
                            "qc_small": int(idx["qc_small (<0.3 median)"].sum()),
                            "qc_large": int(idx["qc_large (>2 median)"].sum()),
                            "qc_split": int(idx.qc_split_ids.sum()), "specks_dropped": int(idx.cleaned_specks.sum()),
                            "ids_split": int(idx.cleaned_new_ids.sum()), "problems": len(problems)})
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
