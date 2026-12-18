"""
Merge fibres that were split into several instances, e.g. along a scratch across the fibre (a hard
edge SAM 2 takes as an object boundary).

Two instances are merged if they touch (or are at most *gap* px apart) along a long contact and their
union looks like one fibre: convex (solidity), round (circularity, axis ratio) and not larger than a
fibre. Two neighbouring fibres pressed together fail: their union is a "peanut" (axis ratio ~0.5,
solidity ~0.88) and their contact is short. The gap between merged parts (the scratch) is filled.

    labels, merges = merge_split_fibres(labels)
"""

import numpy as np
from scipy import ndimage as ndi

from .labelmap_tools import shape_metrics


def _solidity(seg):
    import cv2

    pts = cv2.findNonZero(np.pad(seg, 1).astype(np.uint8))
    if pts is None:
        return 0.0
    ha = cv2.contourArea(cv2.convexHull(pts))
    return float(seg.sum()) / ha if ha > 0 else 0.0


def contact_lengths(label_map, gap=2):
    """
    {(a, b): n} for label pairs a < b: number of pixels of either label facing a pixel of the other one
    along a row or column with at most *gap* background pixels in between (≈ contact length in px).
    """
    lab = label_map
    H, W = lab.shape
    pix = {}
    for k in range(1, gap + 2):                      # k - 1 background pixels between the two labels
        for axis in (1, 0):
            a = lab[:, :-k] if axis == 1 else lab[:-k, :]
            b = lab[:, k:] if axis == 1 else lab[k:, :]
            m = (a > 0) & (b > 0) & (a != b)
            for j in range(1, k):                    # the pixels in between must be background
                m &= (lab[:, j:W - k + j] if axis == 1 else lab[j:H - k + j, :]) == 0
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            la, lb = a[m], b[m]
            lo, hi = np.minimum(la, lb), np.maximum(la, lb)
            for p, q, ya, xa, yb, xb in zip(lo, hi, ys, xs, ys + (k if axis == 0 else 0), xs + (k if axis == 1 else 0)):
                s_ = pix.setdefault((int(p), int(q)), set())
                s_.add(int(ya) * W + int(xa))
                s_.add(int(yb) * W + int(xb))
    return {k: len(v) // 2 for k, v in pix.items()}     # pixels of both sides -> ~contact length


def _groups(contacts, max_group):
    """Connected label groups of size 2..max_group in the contact graph (pairs, and paths/triangles of 3)."""
    nb = {}
    for a, b in contacts:
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    groups = {tuple(sorted(p)) for p in contacts}
    if max_group >= 3:
        for c, ns in nb.items():
            ns = sorted(ns)
            for i in range(len(ns)):
                for j in range(i + 1, len(ns)):
                    groups.add(tuple(sorted((c, ns[i], ns[j]))))
    return groups


def merge_split_fibres(label_map, gap=2, min_contact=0.25, min_solidity=0.93, min_circularity=0.75,
                       min_axis_ratio=0.75, max_area=None, border_min_solidity=0.93, max_group=3, max_rounds=3):
    """
    Merge instances that are parts of one fibre.

    Groups of touching instances (pairs and, with *max_group* = 3, three parts in a row or triangle) are
    merged if
      * every part touches another part of the group (at most *gap* background px apart) along at
        least *min_contact* times the equivalent diameter of the union,
      * the union (gap closed) has solidity >= *min_solidity*, circularity >= *min_circularity* and
        axis ratio >= *min_axis_ratio* — for a union touching the image border only solidity >=
        *border_min_solidity* (a cut fibre is not round),
      * the union area is at most *max_area* (default: 1.3 x the 90th percentile of the
        instance areas, i.e. one large fibre; the median would be pulled down by the fragments).
    Best unions (highest solidity) first, each label once per round, repeated up to *max_rounds* times.
    The merged fibre keeps the smallest id; the gap between the parts is filled.

    Returns (label_map, merges) with merges a list of (kept id, merged ids, union metrics).
    """
    lab = label_map.copy()
    H, W = lab.shape
    if max_area is None:
        ids, areas = np.unique(lab[lab > 0], return_counts=True)
        max_area = 1.3 * float(np.percentile(areas, 90)) if areas.size else np.inf
    struct = ndi.generate_binary_structure(2, 1)
    merges = []
    for _ in range(max_rounds):
        objs = ndi.find_objects(lab)
        contacts = contact_lengths(lab, gap)
        cands = []
        for grp in _groups(contacts, max_group):
            sls = [objs[g - 1] for g in grp]
            if any(sl is None for sl in sls):
                continue
            y0, y1 = min(sl[0].start for sl in sls), max(sl[0].stop for sl in sls)
            x0, x1 = min(sl[1].start for sl in sls), max(sl[1].stop for sl in sls)
            y0p, x0p, y1p, x1p = max(y0 - gap, 0), max(x0 - gap, 0), min(y1 + gap, H), min(x1 + gap, W)
            sub = lab[y0p:y1p, x0p:x1p]
            union = np.isin(sub, grp)
            if union.sum() > max_area:
                continue
            closed = ndi.binary_closing(np.pad(union, gap + 1), struct, iterations=gap + 1)[gap + 1:-gap - 1, gap + 1:-gap - 1]
            closed &= (sub == 0) | union                  # fill only the gap, never other labels
            d_eq = 2.0 * np.sqrt(closed.sum() / np.pi)
            strong = [p for p in contacts if p[0] in grp and p[1] in grp and contacts[p] >= min_contact * d_eq]
            if len({g for p in strong for g in p}) < len(grp):     # every part needs a strong contact
                continue
            sol = _solidity(closed)
            border = y0 == 0 or x0 == 0 or y1 == H or x1 == W
            if border:
                ok = sol >= border_min_solidity
                circ = ar = None
            else:
                circ, ar = shape_metrics(closed)
                ok = sol >= min_solidity and circ >= min_circularity and ar >= min_axis_ratio
            if ok:
                cands.append((sol, len(grp), grp, (y0p, x0p, y1p, x1p), closed,
                              {"contact": max(contacts[p] for p in strong), "solidity": sol, "circularity": circ,
                               "axis_ratio": ar, "area": int(closed.sum()), "border": border}))
        if not cands:
            break
        used = set()
        for sol, n, grp, (y0p, x0p, y1p, x1p), closed, info in sorted(cands, key=lambda c: (-c[1], -c[0])):
            if used.intersection(grp):
                continue
            keep = min(grp)
            sub = lab[y0p:y1p, x0p:x1p]
            sub[np.isin(sub, grp)] = keep
            sub[closed & (sub == 0)] = keep
            used.update(grp)
            merges.append((keep, tuple(g for g in grp if g != keep), info))
    return lab, merges
