"""Crop the RTM_2-x microscopy tiles to a common sharp region.

Removes the scalebar (bottom right) and the blurry stitching margins/corners.
One fixed box is used for every tile of all three datasets, so all crops share
the same field of view and pixel size (5160 x 3000 px).

The box was chosen from block-wise edge-sharpness maps of all 113 full-size
tiles (smallest tile: 5760 x 3600) plus visual checks at the box corners.

Output: `data/<dataset>_crop/<same subfolders>/<stem>_crop.tiff`.
"""
from pathlib import Path

import cv2

DATA = Path(__file__).resolve().parents[2] / "data"
DATASETS = ["RTM_2-1_Mikroskopie_40%", "RTM_2-2_Mikroskopie_50%", "RTM_2-3_Mikroskopie_60%"]

# (y0, y1, x0, x1) in pixels for the full-size tiles (~5780 x 3620)
CROP = (300, 3300, 300, 5460)
REF_WIDTH = 5784  # tiles stored at 1/3 resolution get the box scaled accordingly


def crop_box(shape):
    h, w = shape[:2]
    if w >= 5700:
        return CROP
    s = w / REF_WIDTH
    print(f"  reduced-resolution tile ({w}x{h}), scaling crop box by {s:.3f}")
    return tuple(round(v * s) for v in CROP)


def main():
    for ds in DATASETS:
        src, dst = DATA / ds, DATA / f"{ds}_crop"
        files = sorted(src.rglob("*-ok.bmp"))
        print(f"{ds}: {len(files)} tiles")
        for f in files:
            img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            y0, y1, x0, x1 = crop_box(img.shape)
            out = dst / f.parent.relative_to(src) / f"{f.stem}_crop.tiff"
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), img[y0:y1, x0:x1])


if __name__ == "__main__":
    main()
