"""
Build the self-contained PX35 micrograph dataset: original image (lossless) + one final segmentation.

    python scripts/build_px35_dataset.py --dry_run      # checks + plan, writes nothing
    python scripts/build_px35_dataset.py                # build into --out
    python scripts/build_px35_dataset.py --only RTM_2-2_07_04_1-ok

Sources (nothing of them is changed):
    --originals  PX35/<set>/<group>/<sub>/<stem>.bmp           originals (+ <sub>_panorama.bmp)
    --data       data/<set>_crop/<group>/<sub>/<stem>_crop.*   crop, final labels (scripts/build_rtm_dataset.py)
    --results    results/<set>_crop/.../<stem>_crop.checkpoint_060.h5   only for labels newer than data/

Target, one folder per micrograph (the old group level is dropped, the sub folder is the position):
    <out>/README.md, index.csv
    <out>/<set>/<sub>/<sub>_panorama.tif
    <out>/<set>/<sub>/<stem>/<stem>.tif               original, zlib + predictor (pixel-identical to the bmp)
                             <stem>.json              crop box, source sha256, provenance, statistics
                             seg/<stem>.labels.tif    final instance map of the crop (uint16, 0 = resin)
                             seg/<stem>.fibres.csv    one row per fibre (px, crop coordinates)
                             seg/<stem>.overlay.png   QC: fibre outlines on the crop, half resolution
The crop is  original[y0:y0+h, x0:x0+w]  with the box from the json / index.csv; it is verified against the
crop tiff in data/. Final labels = data/<stem>_crop.labels.tiff (Labkit corrections + finish + cleaning);
if the h5 or its .tiff.labeling in results/ is newer, they are rebuilt from the h5 like build_rtm_dataset.py.
After writing, every tif is read back and compared (image == bmp, labels == source).
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from skimage.segmentation import find_boundaries

from build_rtm_dataset import fibre_table, relabel, split_labels
from sam2.addons import separate_label_pieces, tiff_resolution_tags
from sam2.addons.specimen_store import read_labkit_labels

ROOT = Path("/Volumes/phd_drive/Promotion/03_experiments/00_microscale_micrographs")
SETS = {"RTM_2-1_Mikroskopie_40%": "RTM_2-1_40", "RTM_2-2_Mikroskopie_50%": "RTM_2-2_50",
        "RTM_2-3_Mikroskopie_60%": "RTM_2-3_60"}
CKPT = ".checkpoint_060"
UM_PER_PX = 0.0583594          # ILK calibration 100x row; matches CF diameter (118 px -> 6.9 um)
UM_PER_PX_SOURCE = "ILK microscope calibration, 0.0583594 um/px; consistent with CF diameter ~6.9 um"
UPSCALE = {"RTM_2-2_07_04_1-ok": 3}   # captured at ~3x coarser pixels (fibre 40.6 px vs 118 px)


def mtime(p):
    return p.stat().st_mtime if p.exists() else 0.0


def find_crop(orig, crop):
    """(x0, y0) of crop inside orig; exact match required."""
    h, w = crop.shape[:2]
    for off in (300, 100):
        if orig.shape[0] >= off + h and orig.shape[1] >= off + w and np.array_equal(orig[off:off + h, off:off + w], crop):
            return off, off
    r = cv2.matchTemplate(orig[..., 0], crop[:256, :256, 0].copy(), cv2.TM_SQDIFF)
    _, _, (x0, y0), _ = cv2.minMaxLoc(r)
    return (x0, y0) if np.array_equal(orig[y0:y0 + h, x0:x0 + w], crop) else None


def labels_from_h5(h5, crop):
    """Final labels from the h5 (as build_rtm_dataset.py): checks image + unmerged Labkit edits, cleans."""
    with h5py.File(h5, "r") as f:
        a = dict(f.attrs)
        lab, im = f["labels"][()], f["image"][()]
    if not np.array_equal(im, crop):
        raise ValueError(f"{h5.name}: h5 image differs from the crop")
    labeling = h5.with_suffix(".tiff").with_name(h5.with_suffix(".tiff").name + ".labeling")
    merged = a.get("labkit_merged_at")
    if labeling.exists():
        t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime(labeling)))
        if (merged is None or t > merged) and not np.array_equal(read_labkit_labels(labeling) > 0, lab > 0):
            raise ValueError(f"{labeling.name} has edits not merged into the h5 (run scripts/run_merge_local.sh)")
    lab, clean = separate_label_pieces(relabel(lab), min_piece=0.02, min_px=50)
    return relabel(lab).astype(np.uint16), a, clean


def h5_provenance(h5):
    if not h5.exists():
        return {}
    with h5py.File(h5, "r") as f:
        a = dict(f.attrs)
    keep = ("labkit_merged_at", "finish_at", "finish_params", "finish_log", "bright_threshold")
    out = {}
    for k in keep:
        if k in a:
            v = a[k]
            v = v.decode() if isinstance(v, bytes) else v
            v = v.item() if isinstance(v, np.generic) else v
            if isinstance(v, str) and v[:1] in "{[":
                try:
                    v = json.loads(v)
                except ValueError:
                    pass
            out[k] = v
    out["sam_params"] = {k: (a[k].item() if isinstance(a[k], np.generic) else a[k])
                         for k in a if k.startswith("amg_") or k in ("merge_iou", "min_axis_ratio", "min_bright_fraction")}
    return out


def overlay(crop, lab):
    o = crop.copy()
    o[find_boundaries(lab, mode="inner")] = (255, 40, 40)
    return cv2.resize(o, (o.shape[1] // 2, o.shape[0] // 2), interpolation=cv2.INTER_AREA)


def save_overlay(path, rgb, um_per_px):
    """PNG with its pixel size in the pHYs chunk (Pillow takes dots per inch)."""
    dpi = 25400.0 / um_per_px
    Image.fromarray(rgb).save(path, dpi=(dpi, dpi))


def file_resolutions(stem, native=None):
    """Pixel size of every image file of a micrograph (json "files")."""
    tags = "TIFF XResolution/YResolution = pixels per cm, ResolutionUnit = 3 (cm)"
    f = {f"{stem}.tif": {"um_per_px": UM_PER_PX, "stored": tags},
         f"seg/{stem}.labels.tif": {"um_per_px": UM_PER_PX, "stored": tags},
         f"seg/{stem}.overlay.png": {"um_per_px": 2 * UM_PER_PX, "stored": "PNG pHYs (half resolution)"}}
    if native is not None:
        f[f"{stem}.native.tif"] = {"um_per_px": native["um_per_px"], "stored": tags}
    return f


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def process(bmp, set_in, set_out, args, data_idx):
    rel = bmp.relative_to(args.originals / set_in)            # <group>/<sub>/<stem>.bmp
    group, sub, stem = rel.parts[0], rel.parts[1], bmp.stem
    d_dir = args.data / f"{set_in}_crop" / group / sub
    r_dir = args.results / f"{set_in}_crop" / group / sub
    crop_p, lab_p = d_dir / f"{stem}_crop.tiff", d_dir / f"{stem}_crop.labels.tiff"
    h5 = r_dir / f"{stem}_crop{CKPT}.h5"
    h5_lab = r_dir / f"{stem}_crop{CKPT}.tiff.labeling"
    dst = args.out / set_out / sub / stem
    notes = []

    orig = np.asarray(Image.open(bmp).convert("RGB"))
    if not crop_p.exists():
        raise FileNotFoundError(f"no crop in data/: {crop_p}")
    crop = tifffile.imread(crop_p)
    off = find_crop(orig, crop)
    if off is None:
        raise ValueError("crop not found in the original")
    x0, y0 = off
    h, w = crop.shape[:2]
    if orig.shape[0] < 3300:   # standard: ~3616 x 5783 (stitched, +-50 px); smaller = other capture
        notes.append(f"small original {orig.shape[1]}x{orig.shape[0]} (pixel size may differ, check)")

    stale = lab_p.exists() and max(mtime(h5), mtime(h5_lab)) > mtime(lab_p)
    if stale and h5.exists():
        with h5py.File(h5, "r") as f:
            up = f.attrs.get("upscale_factor")
        if up is not None:   # h5 rescaled later (np.repeat) for training: same content, data/ labels stay final
            stale = False
            notes.append(f"h5 in results/ is a x{up} nearest upscale (original-resolution copy: .h5.orig)")
    src = "data"
    if not lab_p.exists() or stale:
        if not h5.exists():
            raise FileNotFoundError("labels missing in data/ and no h5")
        lab, _, clean = labels_from_h5(h5, crop)
        src = "h5 (newer than data/)" if stale else "h5"
        notes.append(f"labels rebuilt from h5, specks dropped {clean['dropped_pieces']}, ids split {clean['new_ids']}")
    else:
        lab = tifffile.imread(lab_p)
    if lab.shape != (h, w):
        raise ValueError(f"labels {lab.shape} != crop {(h, w)}")
    native, factor = None, UPSCALE.get(stem)
    if factor:   # bring to the dataset resolution; the native image is kept as <stem>.native.tif
        native = {"image": orig, "crop": {"x0": x0, "y0": y0, "width": w, "height": h},
                  "um_per_px": UM_PER_PX * factor}
        orig = cv2.resize(orig, (orig.shape[1] * factor, orig.shape[0] * factor), interpolation=cv2.INTER_CUBIC)
        lab = np.repeat(np.repeat(lab, factor, 0), factor, 1)
        x0, y0, w, h = x0 * factor, y0 * factor, w * factor, h * factor
        crop = orig[y0:y0 + h, x0:x0 + w]
        notes.append(f"upscaled x{factor} to {UM_PER_PX} um/px (image bicubic, labels nearest); "
                     f"native image {stem}.native.tif")

    fib = fibre_table(lab)
    med = fib.area.median()
    interior = ~fib.touches_border
    old = data_idx.get((set_in, stem), {})
    stats = {"n_fibres": len(fib), "n_interior": int(interior.sum()), "fibre_area_fraction": float((lab > 0).mean()),
             "median_area_px": float(med), "median_d_eq_px": float(fib.d_eq.median()),
             "qc_small": int((interior & (fib.area < 0.3 * med)).sum()), "qc_large": int((fib.area > 2 * med).sum()),
             "qc_split_ids": split_labels(lab)}
    row = {"set": set_out, "position": sub, "micrograph": stem, "path": f"{set_out}/{sub}/{stem}",
           "orig_height": orig.shape[0], "orig_width": orig.shape[1], "crop_x0": x0, "crop_y0": y0,
           "crop_height": h, "crop_width": w, "um_per_px": UM_PER_PX, "upscale": factor or 1,
           "labels_source": src, **stats,
           "cleaned_specks": old.get("cleaned_specks"), "cleaned_new_ids": old.get("cleaned_new_ids"),
           "labkit_merged_at": old.get("labkit_merged_at"), "finish_at": old.get("finish_at"),
           "notes": "; ".join(notes)}

    if args.dry_run:
        return row, dst, notes

    (dst / "seg").mkdir(parents=True, exist_ok=True)
    tif = dst / f"{stem}.tif"
    res = tiff_resolution_tags(UM_PER_PX)
    tifffile.imwrite(tif, orig, compression="zlib", predictor=True, photometric="rgb", **res)
    if native is not None:
        tifffile.imwrite(dst / f"{stem}.native.tif", native["image"], compression="zlib", predictor=True,
                         photometric="rgb", **tiff_resolution_tags(native["um_per_px"]))
    tifffile.imwrite(dst / "seg" / f"{stem}.labels.tif", lab, compression="zlib", **res)
    fib.round(4).to_csv(dst / "seg" / f"{stem}.fibres.csv", index=False)
    save_overlay(dst / "seg" / f"{stem}.overlay.png", overlay(crop, lab), 2 * UM_PER_PX)
    meta = {"micrograph": stem, "set": set_out, "position": sub,
            "image": tif.name, "image_shape": list(orig.shape),
            "crop": {"x0": x0, "y0": y0, "width": w, "height": h,
                     "rule": "crop = image[y0:y0+height, x0:x0+width]; labels are in crop coordinates"},
            "um_per_px": UM_PER_PX, "um_per_px_source": UM_PER_PX_SOURCE,
            "files": file_resolutions(stem, native),
            "upscale": None if native is None else {
                "factor": factor, "method": "image cv2 INTER_CUBIC, labels nearest (np.repeat)",
                "native_image": f"{stem}.native.tif", "native_crop": native["crop"],
                "native_um_per_px": native["um_per_px"]},
            "source": {"bmp": str(bmp.relative_to(args.originals.parent)), "bmp_sha256": sha256(bmp),
                       "crop_tiff": str(crop_p).removeprefix("../"), "labels": src,
                       "h5": str(h5).removeprefix("../") if h5.exists() else None},
            "labels": {"file": f"seg/{stem}.labels.tif", "dtype": "uint16", "background": 0,
                       "content": "final instance segmentation after Labkit corrections, finish pass and cleaning"},
            "provenance": h5_provenance(h5), "statistics": stats, "notes": notes}
    (dst / f"{stem}.json").write_text(json.dumps(meta, indent=2, default=str))
    # read back
    if not np.array_equal(tifffile.imread(tif), orig):
        raise RuntimeError("written image differs")
    if native is not None and not np.array_equal(tifffile.imread(dst / f"{stem}.native.tif"), native["image"]):
        raise RuntimeError("written native image differs from the bmp")
    if not np.array_equal(tifffile.imread(dst / "seg" / f"{stem}.labels.tif"), lab):
        raise RuntimeError("written labels differ")
    return row, dst, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--originals", type=Path, default=ROOT / "PX35")
    ap.add_argument("--out", type=Path, default=ROOT / "PX35_dataset")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--only", nargs="*", default=None, help="micrograph stems to process")
    ap.add_argument("--dry_run", action="store_true", help="checks and plan only, write nothing")
    args = ap.parse_args()

    data_idx = {}
    for s in SETS:
        p = args.data / f"{s}_crop" / "index.csv"
        if p.exists():
            for r in pd.read_csv(p).to_dict("records"):
                data_idx[(s, Path(r["image"]).name.replace("_crop.tiff", ""))] = r

    rows, problems, n_pan = [], [], 0
    for set_in, set_out in SETS.items():
        base = args.originals / set_in
        bmps = sorted(p for p in base.rglob("*.bmp") if not p.name.startswith("."))
        pans = [p for p in bmps if "_panorama" in p.name]
        imgs = [p for p in bmps if p not in pans and (args.only is None or p.stem in args.only)]
        print(f"=== {set_in} -> {set_out}: {len(imgs)} micrographs, {len(pans)} panoramas")
        for k, bmp in enumerate(imgs, 1):
            t0 = time.time()
            try:
                row, dst, notes = process(bmp, set_in, set_out, args, data_idx)
                rows.append(row)
                print(f"[{k}/{len(imgs)}] {row['path']}: crop @({row['crop_x0']},{row['crop_y0']}) "
                      f"{row['crop_width']}x{row['crop_height']}, {row['n_fibres']} fibres, labels {row['labels_source']}"
                      + (f"  NOTE {'; '.join(notes)}" if notes else "") + f"  ({time.time() - t0:.0f} s)")
            except Exception as e:
                problems.append(f"{bmp.relative_to(args.originals)}: {e}")
                print(f"[{k}/{len(imgs)}] PROBLEM {problems[-1]}")
        if args.only is None:
            for p in pans:
                sub = p.relative_to(base).parts[1]
                tag = p.name.split("_panorama", 1)[1].split(".bmp")[0].replace(".vsi", "")   # "", "_messen"
                dst = args.out / set_out / sub / f"{sub}_panorama{tag}.tif"
                if not args.dry_run:
                    a = np.asarray(Image.open(p).convert("RGB"))
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    tifffile.imwrite(dst, a, compression="zlib", predictor=True, photometric="rgb")
                    if not np.array_equal(tifffile.imread(dst), a):
                        problems.append(f"{p.name}: written panorama differs")
                n_pan += 1

    idx = pd.DataFrame(rows)
    if len(idx):
        print("\n" + idx.groupby("set").agg(micrographs=("micrograph", "size"), fibres=("n_fibres", "sum"),
                                            fibre_area_fraction=("fibre_area_fraction", "mean"),
                                            from_h5=("labels_source", lambda s: int((s != "data").sum()))).to_string())
    print(f"panoramas: {n_pan}")
    for p in problems:
        print("PROBLEM", p)
    if args.dry_run:
        print(f"\nDRY RUN: nothing written. Target: {args.out}")
        return
    if args.only is None and len(idx):
        idx.to_csv(args.out / "index.csv", index=False)
        (args.out / "README.md").write_text(README)
    elif len(idx) and (args.out / "index.csv").exists():   # --only: replace those rows in the index
        old = pd.read_csv(args.out / "index.csv")
        pos = {m: i for i, m in enumerate(old.micrograph)}
        new = pd.concat([old[~old.micrograph.isin(idx.micrograph)], idx])
        new = new.iloc[np.argsort([pos.get(m, len(pos)) for m in new.micrograph], kind="stable")]
        new.to_csv(args.out / "index.csv", index=False)
    print(f"written to {args.out}")


README = """# PX35 micrographs: RTM carbon-fibre laminates, 40 / 50 / 60 % fibre volume fraction

One folder per micrograph, with the final segmentation only (Labkit-corrected, finished, cleaned):

    <set>/<position>/<position>_panorama.tif
    <set>/<position>/<micrograph>/<micrograph>.tif             original image (lossless, = the source .bmp)
                                  <micrograph>.json            crop box, source checksum, provenance, statistics
                                  seg/<micrograph>.labels.tif  final instance segmentation (uint16, 0 = resin)
                                  seg/<micrograph>.fibres.csv  one row per fibre
                                  seg/<micrograph>.overlay.png QC overlay (half resolution)
                                  (<micrograph>.native.tif     only if upscaled: the image at capture resolution)

Labels and fibre table are in crop coordinates: crop = image[y0:y0+height, x0:x0+width]
(crop box in the json and index.csv; usually x0 = y0 = 300, 5160 x 3000 px).
The segmentation is SAM 2 + manual Labkit correction + automatic finish pass + cleaning
(segment-anything-2 fork, scripts/build_rtm_dataset.py, scripts/build_px35_dataset.py).
index.csv: one row per micrograph with crop box, fibre count, fibre area fraction, QC counts.
## Resolution

Pixel size: 0.0583594 um/px for all micrographs (ILK calibration, consistent with the CF diameter ~6.9 um).
It is stored in three places that agree:

- in every TIFF: XResolution / YResolution = 171,350 pixels per cm, ResolutionUnit = 3 (centimetre);
  read by Bio-Formats / Fiji, napari, QuPath, tifffile (sam2.addons.read_tiff_resolution)
- in <micrograph>.json: "um_per_px" plus "files" with the pixel size of each image file
- in index.csv: column um_per_px

| file                         | um/px      | stored as                      |
|------------------------------|------------|--------------------------------|
| <micrograph>.tif             | 0.0583594  | TIFF resolution tags           |
| seg/<micrograph>.labels.tif  | 0.0583594  | TIFF resolution tags           |
| seg/<micrograph>.overlay.png | 0.1167188  | PNG pHYs (half resolution)     |
| <micrograph>.native.tif      | 0.1750782  | TIFF resolution tags (only RTM_2-2_07_04_1-ok) |
| <position>_panorama*.tif     | unknown    | not set (overview, other magnification) |

Change it for all files at once with sam2.addons.set_pixel_size (json, index.csv and TIFF tags).
RTM_2-2_07_04_1-ok was captured at ~3x coarser pixels: <stem>.tif and the labels are upscaled x3 to the
dataset resolution, the native image is kept as <stem>.native.tif (see "upscale" in its json).
"""

if __name__ == "__main__":
    main()
