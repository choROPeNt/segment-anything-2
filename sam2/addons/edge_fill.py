"""
Edge pass: find objects cut by the image border, which the regular tiling misses or its roundness filter
drops (a cut fibre is not round).

Patches of size P are centred on the image border (corners included); the part outside the image is
filled by mirroring the image at the border, so a cut fibre and its mirror image form one closed blob
that SAM 2 segments like a complete fibre. Each mask is clipped back to the image and kept if it
touches the border, is convex (solidity) and bright. Existing labels win: a candidate overlapping them
is dropped, and only unlabelled pixels are written.

    cands = edge_candidates(image, generate, patch=512, overlap=256)
    cands = filter_edge_candidates(cands, image, bright_threshold, min_area=300)
    labels, added = merge_edge_candidates(labels, cands, max_overlap=0.2)
"""

import numpy as np


def edge_patch_centers(H, W, patch, overlap):
    """(cy, cx) of patches centred on the border of an H x W image, corners included, step patch - overlap."""
    step = patch - overlap
    xs = np.unique(np.r_[np.arange(0, W, step), W])
    ys = np.unique(np.r_[np.arange(step, H, step), H])
    cs = [(0, int(x)) for x in xs] + [(H, int(x)) for x in xs]
    cs += [(int(y), 0) for y in ys if y < H] + [(int(y), W) for y in ys if y < H]
    return sorted(set(cs))


def edge_candidates(image, generate, patch=512, overlap=256, margin=2):
    """
    Run *generate* (patch -> SAM 2 mask-generator detections) on mirror-padded patches centred on the
    image border.

    Detections touching a patch side are dropped (cut by the patch, not by the image); the rest is
    clipped to the image. Returns dicts with ``bbox`` [x, y, w, h] (image coordinates),
    ``segmentation_crop`` (in-image part), ``area``, ``area_full`` (incl. mirror part),
    ``predicted_iou`` and ``center`` (patch centre).
    """
    H, W = image.shape[:2]
    half = patch // 2
    pad = ((half, half), (half, half)) + ((0, 0),) * (image.ndim - 2)
    padded = np.pad(image, pad, mode="symmetric")          # mirror incl. the border pixel
    out = []
    for cy, cx in edge_patch_centers(H, W, patch, overlap):
        y0, x0 = cy, cx                                   # top-left in padded coords (centre - half + half)
        p = padded[y0:y0 + patch, x0:x0 + patch]
        for d in generate(p):
            bx, by, bw, bh = d["bbox"]
            if bx < margin or by < margin or bx + bw > patch - margin or by + bh > patch - margin:
                continue
            m = np.asarray(d["segmentation"], dtype=bool)
            # patch -> image coords: image = padded - half
            gy0, gx0 = y0 - half, x0 - half
            iy0, iy1 = max(gy0, 0), min(gy0 + patch, H)
            ix0, ix1 = max(gx0, 0), min(gx0 + patch, W)
            sub = m[iy0 - gy0:iy1 - gy0, ix0 - gx0:ix1 - gx0]
            ys, xs = np.nonzero(sub)
            if ys.size == 0:
                continue
            seg = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            out.append({
                "bbox": [ix0 + int(xs.min()), iy0 + int(ys.min()), seg.shape[1], seg.shape[0]],
                "segmentation_crop": seg,
                "area": int(seg.sum()),
                "area_full": int(m.sum()),
                "predicted_iou": float(d.get("predicted_iou", 0.0)),
                "center": (cy, cx),
            })
    return out


def solidity(seg):
    """Area / convex-hull area of a binary mask (1 = convex)."""
    import cv2

    pts = cv2.findNonZero(np.pad(seg, 1).astype(np.uint8))
    if pts is None:
        return 0.0
    hull = cv2.convexHull(pts)
    ha = cv2.contourArea(hull)
    return float(seg.sum()) / ha if ha > 0 else 0.0


def filter_edge_candidates(cands, image, bright_threshold, min_area=300, max_area=None,
                           min_solidity=0.9, min_bright_fraction=0.5, border_margin=3):
    """
    Keep candidates that touch the image border (within *border_margin* px), have an in-image area of
    at least *min_area* (and a full, mirrored area below *max_area*), are convex (solidity) and bright
    (fraction of pixels above *bright_threshold*). Adds ``solidity`` / ``bright_fraction``.
    """
    H, W = image.shape[:2]
    gray = (image.mean(axis=-1) if image.ndim == 3 else image).astype(np.float32)
    kept = []
    for c in cands:
        x, y, w, h = c["bbox"]
        if not (x < border_margin or y < border_margin or x + w > W - border_margin or y + h > H - border_margin):
            continue
        if c["area"] < min_area or (max_area is not None and c["area_full"] >= max_area):
            continue
        sol = solidity(c["segmentation_crop"])
        if sol < min_solidity:
            continue
        vals = gray[y:y + h, x:x + w][c["segmentation_crop"]]
        bright = float((vals > bright_threshold).mean())
        if bright < min_bright_fraction:
            continue
        kept.append({**c, "solidity": sol, "bright_fraction": bright})
    return kept


def merge_edge_candidates(label_map, cands, max_overlap=0.2, min_area=300):
    """
    Add candidates to a copy of *label_map*, best predicted IoU first. A candidate is dropped if more
    than *max_overlap* of it is already labelled (existing or added before); otherwise it gets a new
    id after the largest one and only its unlabelled pixels are written (kept if >= *min_area*).
    Returns (label_map, added ids).
    """
    lab = label_map.copy()
    nxt = int(lab.max()) + 1
    added = []
    for c in sorted(cands, key=lambda c: -c["predicted_iou"]):
        x, y, w, h = c["bbox"]
        seg = c["segmentation_crop"]
        sub = lab[y:y + h, x:x + w]
        taken = sub[seg] > 0
        if taken.mean() > max_overlap:
            continue
        write = seg & (sub == 0)
        if write.sum() < min_area:
            continue
        sub[write] = nxt
        added.append(nxt)
        nxt += 1
    return lab, added
