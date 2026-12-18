"""
Statistical volume elements (SVEs) from fibre centres, for voxel solvers such as FFTjax.

The fibres are drawn as disks from their centres and diameters (e.g. the LoG centres and circle fits of
:mod:`sam2.addons.fibre_centers`) on a grid of any pixel size, so the SVE resolution does not depend on
the micrograph's. Touching or overlapping disks are split by the radius-weighted nearest centre
(power-like partition: a pixel goes to the centre with the smallest ``|p - c| / r``), so every fibre stays
its own instance. Coordinates follow the centre CSVs: pixel *i* of the micrograph has its centre at *i*,
i.e. physical position ``(i + 0.5) * um_per_px``.
"""

from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree


def render_disk_labels(xy_um: np.ndarray, r_um: np.ndarray, origin_um: Sequence[float], n_px: int,
                       px_um: float, k: int = 6) -> np.ndarray:
    """
    Fibre instance labels (n_px, n_px) uint16 of a square window: 0 matrix, i + 1 = fibre *i* of the input.

    *xy_um* (N, 2) centres and *r_um* (N,) radii in µm (same frame as *origin_um* = (x0, y0), the window's
    top-left corner); *px_um* the pixel size of the window. A pixel (centre inside a disk) belongs to the
    centre with the smallest ``|p - c| / r`` among its *k* nearest centres.
    """
    xy_um = np.asarray(xy_um, float).reshape(-1, 2)
    r_um = np.asarray(r_um, float).reshape(-1)
    x0, y0 = origin_um
    edge = n_px * px_um
    r_max = float(r_um.max()) if len(r_um) else 0.0
    near = np.nonzero((xy_um[:, 0] > x0 - r_max) & (xy_um[:, 0] < x0 + edge + r_max)
                      & (xy_um[:, 1] > y0 - r_max) & (xy_um[:, 1] < y0 + edge + r_max))[0]
    out = np.zeros((n_px, n_px), np.uint16)
    if len(near) == 0:
        return out
    c = (np.arange(n_px) + 0.5) * px_um
    px, py = np.meshgrid(x0 + c, y0 + c)
    P = np.column_stack([px.ravel(), py.ravel()])
    kk = min(k, len(near))
    dist, idx = cKDTree(xy_um[near]).query(P, k=kk, distance_upper_bound=r_max)
    dist, idx = dist.reshape(len(P), kk), idx.reshape(len(P), kk)
    valid = idx < len(near)
    rr = np.where(valid, r_um[near][np.minimum(idx, len(near) - 1)], 1.0)
    q = np.where(valid, dist / rr, np.inf)                                  # radius-normalised distance
    best = np.argmin(q, axis=1)
    qb = q[np.arange(len(P)), best]
    ib = np.minimum(idx[np.arange(len(P)), best], len(near) - 1)          # no centre in reach: qb = inf
    lab = np.where(qb <= 1.0, near[ib] + 1, 0)
    return lab.reshape(n_px, n_px).astype(np.uint16)


def relabel_window(labels: np.ndarray) -> np.ndarray:
    """Consecutive instance ids 1..k per window (0 kept), uint16."""
    ids, inv = np.unique(labels, return_inverse=True)
    out = inv.reshape(labels.shape).astype(np.uint16)
    return out if ids[0] == 0 else out + 1


def inside_windows(mask: np.ndarray, um_per_px: float, edge_um: float, stride_um: Optional[float] = None,
                   min_cover: float = 1.0, exclude: Optional[np.ndarray] = None) -> List[Tuple[float, float]]:
    """
    Top-left corners (x0, y0) in µm of square windows of *edge_um* on a regular grid (step *stride_um*,
    default the edge: non-overlapping) whose footprint in the micrograph *mask* (True = specimen) is covered
    by at least *min_cover*; with *exclude* (same shape, True = avoid, e.g. stitching seams) no window
    touches an excluded pixel. The grid is centred on the mask's bounding box.
    """
    H, W = mask.shape
    stride_um = edge_um if stride_um is None else stride_um
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    bx0, bx1 = xs.min() * um_per_px, (xs.max() + 1) * um_per_px
    by0, by1 = ys.min() * um_per_px, (ys.max() + 1) * um_per_px
    nx = int(np.floor((bx1 - bx0 - edge_um) / stride_um)) + 1
    ny = int(np.floor((by1 - by0 - edge_um) / stride_um)) + 1
    if nx < 1 or ny < 1:
        return []
    ox = bx0 + 0.5 * (bx1 - bx0 - (edge_um + (nx - 1) * stride_um))
    oy = by0 + 0.5 * (by1 - by0 - (edge_um + (ny - 1) * stride_um))
    ii = np.cumsum(np.pad(mask, ((1, 0), (1, 0))).astype(np.int64), 0).cumsum(1)          # integral image
    ex = None if exclude is None else np.cumsum(np.pad(exclude, ((1, 0), (1, 0))).astype(np.int64), 0).cumsum(1)
    out = []
    for j in range(ny):
        for i in range(nx):
            x0, y0 = ox + i * stride_um, oy + j * stride_um
            c0, c1 = int(np.floor(x0 / um_per_px)), int(np.ceil((x0 + edge_um) / um_per_px))
            r0, r1 = int(np.floor(y0 / um_per_px)), int(np.ceil((y0 + edge_um) / um_per_px))
            c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, W), min(r1, H)
            area = (r1 - r0) * (c1 - c0)
            if area <= 0:
                continue
            s = ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]
            if s < min_cover * area:
                continue
            if ex is not None and ex[r1, c1] - ex[r0, c1] - ex[r1, c0] + ex[r0, c0] > 0:
                continue
            out.append((float(x0), float(y0)))
    return out
