"""
Reader for micrograph datasets laid out one folder per micrograph (e.g. PX35_dataset,
built by scripts/build_px35_dataset.py):

    <root>/index.csv
    <root>/<set>/<position>/<stem>/<stem>.tif             original image (lossless)
                                   <stem>.json            crop box, um_per_px, provenance, statistics
                                   seg/<stem>.labels.tif  final instance labels of the crop (0 = background)
                                   seg/<stem>.fibres.csv  one row per fibre (px, crop coordinates)

    from sam2.addons import micrograph_index, load_micrograph
    idx = micrograph_index("data/PX35")
    m = load_micrograph("data/PX35", "RTM_2-1_01_02_1-ok")      # or a folder path / an index row
    m["image"], m["labels"], m["fibres"], m["um_per_px"]
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile


def micrograph_index(root):
    """index.csv of the dataset as a DataFrame, with an absolute `folder` column."""
    root = Path(root)
    idx = pd.read_csv(root / "index.csv")
    idx["folder"] = [str(root / p) for p in idx["path"]]
    return idx


def _folder(root, which):
    root = Path(root)
    if isinstance(which, (pd.Series, dict)):
        return root / which["path"]
    p = Path(which)
    if p.is_dir() and (p / f"{p.name}.json").exists():
        return p
    hits = [f.parent for f in root.glob(f"*/*/{which}/{which}.json")]
    if len(hits) != 1:
        raise FileNotFoundError(f"micrograph {which!r}: {len(hits)} matches below {root}")
    return hits[0]


def load_micrograph(root, which, crop=True, labels=True, fibres=True):
    """Load one micrograph.

    which: stem (e.g. "RTM_2-1_01_02_1-ok"), micrograph folder, or a row of micrograph_index.
    crop:  True returns the analysed crop (labels / fibres are in crop coordinates); False the full image,
           labels then padded to the full image (0 outside the crop), fibre x/y shifted accordingly.
    Returns dict: image, labels, fibres, um_per_px (None if not calibrated), crop (x0, y0, width, height),
    meta (the full json), folder.
    """
    d = _folder(root, which)
    stem = d.name
    meta = json.loads((d / f"{stem}.json").read_text())
    c = meta["crop"]
    x0, y0, w, h = c["x0"], c["y0"], c["width"], c["height"]
    img = tifffile.imread(d / meta.get("image", f"{stem}.tif"))
    out = {"meta": meta, "folder": d, "um_per_px": meta.get("um_per_px"), "crop": (x0, y0, w, h)}
    out["image"] = img[y0:y0 + h, x0:x0 + w] if crop else img
    if labels:
        lab = tifffile.imread(d / "seg" / f"{stem}.labels.tif")
        if not crop:
            full = np.zeros(img.shape[:2], lab.dtype)
            full[y0:y0 + h, x0:x0 + w] = lab
            lab = full
        out["labels"] = lab
    if fibres:
        f = pd.read_csv(d / "seg" / f"{stem}.fibres.csv")
        if not crop:
            f[["x", "x0", "x1"]] += x0
            f[["y", "y0", "y1"]] += y0
        out["fibres"] = f
    return out


def tiff_resolution_tags(um_per_px):
    """tifffile imwrite kwargs for a pixel size: standard TIFF tags, pixels per centimetre."""
    ppcm = Fraction(1e4 / um_per_px).limit_denominator(1000)
    r = (ppcm.numerator, ppcm.denominator)
    return {"resolution": (r, r), "resolutionunit": "CENTIMETER"}


def write_tiff_resolution(path, um_per_px):
    """Set XResolution / YResolution (pixels per cm) and ResolutionUnit = cm of an existing TIFF in place
    (pixel data untouched). Read back with read_tiff_resolution."""
    ppcm = Fraction(1e4 / um_per_px).limit_denominator(1000)
    with tifffile.TiffFile(path, mode="r+b") as f:
        for page in f.pages:
            t = page.tags
            t["XResolution"].overwrite((ppcm.numerator, ppcm.denominator))
            t["YResolution"].overwrite((ppcm.numerator, ppcm.denominator))
            t["ResolutionUnit"].overwrite(3)
    got = read_tiff_resolution(path)
    if got is None or abs(got - um_per_px) > 1e-6 * um_per_px:
        raise RuntimeError(f"{path}: resolution not written ({got})")


def read_tiff_resolution(path):
    """um/px from the TIFF resolution tags (cm or inch unit), None if not set."""
    with tifffile.TiffFile(path) as f:
        t = f.pages[0].tags
        if "XResolution" not in t or "ResolutionUnit" not in t:
            return None
        n, d = t["XResolution"].value
        unit = {2: 25400.0, 3: 1e4}.get(int(t["ResolutionUnit"].value))
        return None if unit is None or n == 0 else unit * d / n


def set_pixel_size(root, um_per_px, which=None, source=None, tiffs=True):
    """Write um_per_px (and its source, e.g. "50x ILK calibration") into the jsons and index.csv, and with
    tiffs=True into the resolution tags of <stem>.tif and seg/<stem>.labels.tif.

    which: None = all micrographs, else an iterable of stems. A <stem>.native.tif (upscaled micrograph) keeps
    its own resolution (json "upscale").
    """
    root = Path(root)
    idx = pd.read_csv(root / "index.csv")
    sel = idx["micrograph"].isin(list(which)) if which is not None else pd.Series(True, index=idx.index)
    for row in idx[sel].itertuples():
        p = root / row.path / f"{row.micrograph}.json"
        meta = json.loads(p.read_text())
        meta["um_per_px"] = float(um_per_px)
        meta["um_per_px_source"] = source
        if tiffs:
            for t in (p.parent / meta.get("image", f"{row.micrograph}.tif"),
                      p.parent / "seg" / f"{row.micrograph}.labels.tif"):
                write_tiff_resolution(t, um_per_px)
        p.write_text(json.dumps(meta, indent=2, default=str))
    idx.loc[sel, "um_per_px"] = float(um_per_px)
    idx.to_csv(root / "index.csv", index=False)
    return int(sel.sum())
