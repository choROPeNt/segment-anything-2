"""
Fibre-centre detection with a Laplacian of Gaussian (LoG) and local fibre volume fraction from the centres.

Pipeline (CF/PA6 paper, local V_f from cross-sections):

1. ``normalize_local``   3x3 median filter, then local contrast normalisation inside the specimen window
                         (normalised convolution, so the dark embedding / background does not leak in) to
                         compensate brightness variations between stitched tiles
2. ``log_response``      scale-normalised LoG at a *reduced* scale ``sigma = scale * d / (2 sqrt 2)`` so that
                         touching fibres in dense regions give separate maxima
3. ``nms_peaks``         non-maximum suppression with a disk of radius ``nms * d``
4. ``filter_centers``    false detections removed by
                         a) a context-dependent threshold: the response must reach ``kappa`` x the median
                            response of the neighbouring candidates (dense packing lowers every response)
                            and an absolute floor
                         b) a brightness criterion in resin-rich zones (low local fibre fraction): the
                            centre must be clearly brighter than the resin
                         c) a Hessian shape test near the specimen surface: the bright fringe along the edge
                            is ridge-like (one weak eigenvalue), a fibre is blob-like
4b. ``refine_centers``   sub-pixel centre = centroid of the fibre pixels in the centre's Voronoi cell
                         (radius 0.6 d), removes the plateau / neighbour bias of the LoG maximum
4c. ``fill_missing``     gap filling: fibre area no disk covers, distance-transform peaks -> added centres
                         (packed saturated fibres give no LoG maximum)
4d. ``fit_circles``      optional: edge points on rays from each centre, robust circle fit with a radius prior
                         -> centres of partly visible / unevenly lit fibres and a diameter per fibre
5. ``match_centers`` / ``tune_detector``   precision / recall against reference centres (manual or SAM)
6. ``local_vf_map``      disks of the nominal diameter at the centres -> V_f map averaged over a window

Helpers: ``gray_image`` (8-bit grey of a micrograph), ``specimen_mask`` (tape / laminate window from the
resin grey values), ``synthetic_fibre_image`` (test image with known centres and radii).
"""

from itertools import product
from typing import Dict, Optional, Sequence

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def _disk(radius: float) -> np.ndarray:
    r = int(np.ceil(radius))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return xx ** 2 + yy ** 2 <= radius ** 2


def _masked_gauss(x: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian mean of *x* over the pixels of *mask* only (normalised convolution)."""
    m = mask.astype(np.float32)
    num = ndi.gaussian_filter(x * m, sigma)
    den = ndi.gaussian_filter(m, sigma)
    return num / np.maximum(den, 1e-6)


def normalize_local(image: np.ndarray, mask: Optional[np.ndarray] = None, d_px: float = 23.0,
                    median: int = 3, sigma_d: float = 4.0) -> np.ndarray:
    """
    3x3 median filter, then (I - local mean) / local std with a Gaussian window of ``sigma_d * d_px``,
    computed only over *mask* (the specimen). Outside the mask the result is 0.
    """
    im = np.asarray(image)
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY)
    im = cv2.medianBlur(im.astype(np.uint8) if im.dtype != np.uint8 else im, median).astype(np.float32)
    if mask is None:
        mask = np.ones(im.shape, bool)
    s = sigma_d * d_px
    mu = _masked_gauss(im, mask, s)
    var = _masked_gauss(im ** 2, mask, s) - mu ** 2
    out = (im - mu) / np.sqrt(np.maximum(var, 1e-3))
    out[~mask] = 0
    return out


def log_sigma(d_px: float, scale: float = 0.7) -> float:
    """Reduced LoG scale ``scale * d / (2 sqrt 2)`` (scale 1 = the LoG optimum for a disk of diameter d)."""
    return scale * d_px / (2 * np.sqrt(2))


def log_response(norm: np.ndarray, sigma: float) -> np.ndarray:
    """Scale-normalised LoG, sign flipped so that bright blobs give positive maxima."""
    return -sigma ** 2 * ndi.gaussian_laplace(norm.astype(np.float32), sigma)


def nms_peaks(response: np.ndarray, radius: float, mask: Optional[np.ndarray] = None,
              min_response: float = 0.0) -> pd.DataFrame:
    """Local maxima of *response* within a disk of *radius* (NMS) -> DataFrame ``x, y, response``."""
    mx = ndi.maximum_filter(response, footprint=_disk(radius), mode="nearest")
    pk = (response == mx) & (response > min_response)
    if mask is not None:
        pk &= mask
    y, x = np.nonzero(pk)
    df = pd.DataFrame({"x": x.astype(float), "y": y.astype(float), "response": response[y, x]})
    # plateaus give several equal maxima within the radius: keep one
    if len(df):
        tree = cKDTree(df[["x", "y"]].to_numpy())
        keep = np.ones(len(df), bool)
        for i in np.argsort(-df["response"].to_numpy()):
            if keep[i]:
                nb = tree.query_ball_point(df.iloc[i][["x", "y"]].to_numpy(), radius)
                keep[[j for j in nb if j != i]] = False
        df = df[keep].reset_index(drop=True)
    return df


def candidate_features(peaks: pd.DataFrame, image: np.ndarray, norm: np.ndarray, mask: np.ndarray,
                       d_px: float, sigma: float, context: float = 3.0, fraction_win: float = 3.0,
                       fibre_threshold: Optional[float] = None) -> pd.DataFrame:
    """
    Per candidate: ``context_resp`` (median response of the candidates within ``context * d``),
    ``bright`` (mean median-filtered grey value in a disk of 0.25 d), ``fibre_frac`` (local fraction of
    fibre pixels, Otsu inside the mask, box ``fraction_win * d``), ``edge_dist`` (distance to the specimen
    surface, px) and the Hessian eigenvalues at scale sigma (``l1 <= l2``, both < 0 for a bright blob).
    """
    df = peaks.copy()
    if not len(df):
        return df
    xy = df[["x", "y"]].to_numpy()
    yi, xi = xy[:, 1].astype(int), xy[:, 0].astype(int)

    tree = cKDTree(xy)
    resp = df["response"].to_numpy()
    df["context_resp"] = [np.median(resp[[j for j in nb if j != i]]) if len(nb) > 1 else np.nan
                          for i, nb in enumerate(tree.query_ball_point(xy, context * d_px))]

    im = np.asarray(image)
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY)
    med = cv2.medianBlur(im.astype(np.uint8), 3).astype(np.float32)
    k = _disk(0.25 * d_px).astype(np.float32)
    df["bright"] = cv2.filter2D(med, -1, k / k.sum())[yi, xi]

    if fibre_threshold is None:
        fibre_threshold, _ = cv2.threshold(med[mask].astype(np.uint8)[None], 0, 255,
                                           cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fib = ((med > fibre_threshold) & mask).astype(np.float32)
    w = int(fraction_win * d_px) | 1
    num = cv2.boxFilter(fib, -1, (w, w), normalize=False)
    den = cv2.boxFilter(mask.astype(np.float32), -1, (w, w), normalize=False)
    df["fibre_frac"] = (num / np.maximum(den, 1))[yi, xi]
    df.attrs["fibre_threshold"] = float(fibre_threshold)

    df["edge_dist"] = ndi.distance_transform_edt(mask)[yi, xi]

    g = ndi.gaussian_filter(norm.astype(np.float32), sigma)
    gy, gx = np.gradient(g)
    hyy, hyx = np.gradient(gy)
    hxy, hxx = np.gradient(gx)
    a, b, c = hxx[yi, xi], 0.5 * (hxy + hyx)[yi, xi], hyy[yi, xi]
    root = np.sqrt(((a - c) / 2) ** 2 + b ** 2)
    df["l1"], df["l2"] = (a + c) / 2 - root, (a + c) / 2 + root          # l1 <= l2
    df["hess_ratio"] = np.where(df["l1"] < 0, np.clip(-df["l2"] / -df["l1"], -1, 1), -1)
    return df


DEFAULT_FILTER = dict(min_response=0.15, kappa=0.4, resin_frac=0.35, bright_margin=0.5,
                      surface=1.0, min_hess_ratio=0.35)


def filter_centers(cand: pd.DataFrame, d_px: float, resin_level: float, fibre_level: float,
                   min_response: float = 0.15, kappa: float = 0.4, resin_frac: float = 0.35,
                   bright_margin: float = 0.5, surface: float = 1.0, min_hess_ratio: float = 0.35) -> pd.DataFrame:
    """
    Adds boolean columns ``pass_context``, ``pass_bright``, ``pass_shape`` and ``keep``.

    * context: ``response >= max(min_response, kappa * context_resp)``
    * bright (only where ``fibre_frac < resin_frac``): ``bright >= resin + bright_margin * (fibre - resin)``
    * shape (only within ``surface * d`` of the specimen surface): ``hess_ratio >= min_hess_ratio``
    """
    df = cand.copy()
    if not len(df):
        return df
    ctx = np.nan_to_num(df["context_resp"].to_numpy(), nan=0.0)
    df["pass_context"] = df["response"] >= np.maximum(min_response, kappa * ctx)
    thr = resin_level + bright_margin * (fibre_level - resin_level)
    df["resin_zone"] = df["fibre_frac"] < resin_frac
    df["pass_bright"] = ~df["resin_zone"] | (df["bright"] >= thr)
    df["surface_zone"] = df["edge_dist"] < surface * d_px
    df["pass_shape"] = ~df["surface_zone"] | (df["hess_ratio"] >= min_hess_ratio)
    df["keep"] = df["pass_context"] & df["pass_bright"] & df["pass_shape"]
    return df


def intensity_levels(image: np.ndarray, mask: np.ndarray, fibre_threshold: float) -> Dict[str, float]:
    """Median grey value of resin (mask, below the fibre threshold, above the pore tail) and of fibres."""
    im = np.asarray(image)
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY)
    v = cv2.medianBlur(im.astype(np.uint8), 3)[mask].astype(float)
    below, above = v[v <= fibre_threshold], v[v > fibre_threshold]
    return {"resin": float(np.median(below[below > np.percentile(below, 20)])) if len(below) else 0.0,
            "fibre": float(np.median(above)) if len(above) else 255.0}


def detect_centers(image: np.ndarray, mask: np.ndarray, d_px: float, scale: float = 0.7, nms: float = 0.4,
                   sigma_d: float = 4.0, refine: bool = True, fill: bool = True, circles: bool = False,
                   circle_kw: Optional[Dict] = None, **filter_kw) -> Dict:
    """Whole pipeline (``refine``: sub-pixel centres on the fibre, :func:`refine_centers`; the LoG maxima stay
    in ``x_log, y_log``; ``fill``: add fibres the LoG missed in packed regions, :func:`fill_missing`, marked
    ``source == "fill"``; ``circles``: circle fit on all centres, :func:`fit_circles` with *circle_kw*, previous
    centres in ``x_pre, y_pre``, radius in ``r_fit`` (NaN where not accepted), ``circle_ok``, ``arc``) -> dict with ``centers`` (kept), ``candidates`` (all, with features / pass flags),
    ``norm``, ``response``, ``sigma``, ``levels``."""
    norm = normalize_local(image, mask, d_px, sigma_d=sigma_d)
    sigma = log_sigma(d_px, scale)
    resp = log_response(norm, sigma)
    peaks = nms_peaks(resp, nms * d_px, mask)
    cand = candidate_features(peaks, image, norm, mask, d_px, sigma)
    levels = intensity_levels(image, mask, cand.attrs.get("fibre_threshold", 128))
    cand = filter_centers(cand, d_px, levels["resin"], levels["fibre"], **{**DEFAULT_FILTER, **filter_kw})
    centers = cand[cand["keep"]].reset_index(drop=True)
    thr = 0.5 * (levels["resin"] + levels["fibre"])
    if refine and len(centers):
        centers[["x_log", "y_log"]] = centers[["x", "y"]]
        centers[["x", "y"]] = refine_centers(image, centers[["x", "y"]].to_numpy(), d_px, thr)
    centers["source"] = "log"
    if fill:
        xy, added = fill_missing(image, centers[["x", "y"]].to_numpy(), d_px, thr, mask)
        centers[["x", "y"]] = xy[:len(centers)]              # refined again together with the new ones
        if added.any():
            new = pd.DataFrame({"x": xy[added, 0], "y": xy[added, 1], "source": "fill"})
            centers = pd.concat([centers, new], ignore_index=True)
    if circles and len(centers):
        fc = fit_circles(image, centers[["x", "y"]].to_numpy(), d_px, levels, **(circle_kw or {}))
        centers[["x_pre", "y_pre"]] = centers[["x", "y"]].to_numpy()
        centers[["x", "y"]] = fc[["x", "y"]].to_numpy()
        centers["r_fit"] = fc["r"].to_numpy()
        centers["circle_ok"] = fc["ok"].to_numpy()
        centers["arc"] = fc["arc"].to_numpy()
    return {"centers": centers, "candidates": cand, "norm": norm,
            "response": resp, "sigma": sigma, "levels": levels}


def match_centers(ref_xy: np.ndarray, det_xy: np.ndarray, tol: float) -> Dict:
    """One-to-one matching (Hungarian on distances <= *tol*) -> TP, FP, FN, precision, recall, F1, and
    the matched index pairs / position errors."""
    ref_xy, det_xy = np.asarray(ref_xy, float).reshape(-1, 2), np.asarray(det_xy, float).reshape(-1, 2)
    if not len(ref_xy) or not len(det_xy):
        tp = 0
        ri = di = np.array([], int)
    else:
        D = np.hypot(ref_xy[:, None, 0] - det_xy[None, :, 0], ref_xy[:, None, 1] - det_xy[None, :, 1])
        C = np.where(D <= tol, D, 1e6)
        ri, di = linear_sum_assignment(C)
        ok = C[ri, di] < 1e6
        ri, di = ri[ok], di[ok]
        tp = len(ri)
    fp, fn = len(det_xy) - tp, len(ref_xy) - tp
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    err = np.hypot(*(ref_xy[ri] - det_xy[di]).T) if tp else np.array([])
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
            "ref_idx": ri, "det_idx": di, "p_error": err}


def in_box(xy: np.ndarray, box) -> np.ndarray:
    """Points inside ``box = (x0, y0, x1, y1)``."""
    x0, y0, x1, y1 = box
    xy = np.asarray(xy)
    return (xy[:, 0] >= x0) & (xy[:, 0] < x1) & (xy[:, 1] >= y0) & (xy[:, 1] < y1)


def tune_detector(candidates: pd.DataFrame, ref_xy: np.ndarray, d_px: float, levels: Dict[str, float],
                  grid: Dict[str, Sequence[float]], boxes: Optional[Sequence] = None,
                  tol: float = 0.5) -> pd.DataFrame:
    """
    Grid search of the filter parameters on precomputed candidates (the LoG / NMS stay fixed).
    Scored only inside the reference *boxes* (subframes ``(x0, y0, x1, y1)`` where the reference is
    complete); matching tolerance ``tol * d``. Returns one row per combination, best F1 first.
    """
    keys = list(grid)
    ref_xy = np.asarray(ref_xy)
    if boxes is None:
        sel_r = np.ones(len(ref_xy), bool)
        sel_c = np.ones(len(candidates), bool)
    else:
        cxy = candidates[["x", "y"]].to_numpy()
        sel_r = np.any([in_box(ref_xy, b) for b in boxes], 0)
        sel_c = np.any([in_box(cxy, b) for b in boxes], 0)
    cand = candidates[sel_c]
    rows = []
    for vals in product(*grid.values()):
        kw = {**DEFAULT_FILTER, **dict(zip(keys, vals))}
        f = filter_centers(cand, d_px, levels["resin"], levels["fibre"], **kw)
        m = match_centers(ref_xy[sel_r], f.loc[f["keep"], ["x", "y"]].to_numpy(), tol * d_px)
        rows.append({**dict(zip(keys, vals)), **{k: m[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")}})
    return pd.DataFrame(rows).sort_values(["f1", "precision"], ascending=False).reset_index(drop=True)


def render_center_disks(xy: np.ndarray, d_px, shape_hw, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Binary image of disks of diameter *d_px* at the centres (union, clipped to *mask*). *d_px* is one
    diameter or one per centre (e.g. ``2 * r`` from :func:`fit_circles`, NaN -> median)."""
    out = np.zeros(shape_hw, bool)
    H, W = shape_hw
    xy = np.asarray(xy, float).reshape(-1, 2)
    dd = np.broadcast_to(np.asarray(d_px, float), (len(xy),)).copy()
    if np.isnan(dd).any():
        dd[np.isnan(dd)] = np.nanmedian(dd) if np.isfinite(dd).any() else 0.0
    for (x, y), dk in zip(xy, dd):
        r = dk / 2
        x0, x1 = max(int(np.floor(x - r)), 0), min(int(np.ceil(x + r)) + 1, W)
        y0, y1 = max(int(np.floor(y - r)), 0), min(int(np.ceil(y + r)) + 1, H)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out[y0:y1, x0:x1] |= (xx - x) ** 2 + (yy - y) ** 2 <= r ** 2      # pixel centres inside: exact area
    return out & mask if mask is not None else out


def local_vf_map(xy: np.ndarray, d_px: float, mask: np.ndarray, window: float) -> np.ndarray:
    """
    Local V_f: disk image (nominal diameter) averaged over a Gaussian window of std *window* px, normalised
    by the specimen fraction in the same window (no dilution at the surface). NaN outside *mask*.
    """
    disks = render_center_disks(xy, d_px, mask.shape, mask).astype(np.float32)
    vf = _masked_gauss(disks, mask, window)
    vf[~mask] = np.nan
    return vf


def vf_cells(xy: np.ndarray, d_px: float, mask: np.ndarray, cell: float, min_cover: float = 0.5) -> pd.DataFrame:
    """V_f per square cell of side *cell* px (disk area in the cell / specimen area in the cell); cells with
    less than *min_cover* specimen are dropped. Columns ``x0, y0, cx, cy, cover, vf, n``."""
    disks = render_center_disks(xy, d_px, mask.shape, mask)
    H, W = mask.shape
    c = int(round(cell))
    xy = np.asarray(xy)
    rows = []
    for y0 in range(0, H - c + 1, c):
        for x0 in range(0, W - c + 1, c):
            m = mask[y0:y0 + c, x0:x0 + c]
            cover = m.mean()
            if cover < min_cover:
                continue
            n = int(in_box(xy, (x0, y0, x0 + c, y0 + c)).sum()) if len(xy) else 0
            rows.append({"x0": x0, "y0": y0, "cx": x0 + c / 2, "cy": y0 + c / 2, "cover": cover,
                         "vf": disks[y0:y0 + c, x0:x0 + c][m].mean(), "n": n})
    return pd.DataFrame(rows)


def refine_centers(image: np.ndarray, xy: np.ndarray, d_px: float, threshold: float, radius: float = 0.6,
                   iters: int = 3, min_cover: float = 0.3, max_shift: float = 0.35) -> np.ndarray:
    """
    Sub-pixel centre refinement on the fibre itself: each centre moves to the centroid of the fibre pixels
    (median-filtered grey value > *threshold*) that lie within ``radius * d`` of it and are closer to it than
    to any other centre (Voronoi cell, so touching fibres are cut at their contact line). Repeated *iters*
    times. A centre keeps its old position if its region covers < *min_cover* of a disk or the total shift
    exceeds ``max_shift * d``. Removes the integer / plateau bias of the LoG maximum and the pull of
    neighbouring fibres at the reduced LoG scale.
    """
    xy0 = np.asarray(xy, float).reshape(-1, 2)
    if not len(xy0):
        return xy0
    im = np.asarray(image)
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY)
    fib = cv2.medianBlur(im.astype(np.uint8), 3) > threshold
    H, W = fib.shape
    R = radius * d_px
    disk_area = np.pi * (d_px / 2) ** 2
    cur = xy0.copy()
    for _ in range(iters):
        seeds = np.ones((H, W), bool)
        xi = np.clip(np.round(cur[:, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(cur[:, 1]).astype(int), 0, H - 1)
        seeds[yi, xi] = False
        idx_img = np.full((H, W), -1, np.int64)
        idx_img[yi, xi] = np.arange(len(cur))
        dist, (iy, ix) = ndi.distance_transform_edt(seeds, return_indices=True)
        near = idx_img[iy, ix]                          # index of the nearest centre per pixel
        sel = fib & (dist <= R + 1) & (near >= 0)
        py, px = np.nonzero(sel)
        k = near[py, px]
        ok_r = (px - cur[k, 0]) ** 2 + (py - cur[k, 1]) ** 2 <= R ** 2      # exact radius to the float centre
        px, py, k = px[ok_r], py[ok_r], k[ok_r]
        n = np.bincount(k, minlength=len(cur))
        sx = np.bincount(k, px, minlength=len(cur))
        sy = np.bincount(k, py, minlength=len(cur))
        good = n >= min_cover * disk_area
        new = cur.copy()
        new[good, 0] = sx[good] / n[good]
        new[good, 1] = sy[good] / n[good]
        cur = new
    far = np.hypot(*(cur - xy0).T) > max_shift * d_px
    cur[far] = xy0[far]
    return cur


def fill_missing(image: np.ndarray, xy: np.ndarray, d_px: float, threshold: float, mask: Optional[np.ndarray] = None,
                 min_dt: float = 0.28, min_area: float = 0.35, open_px: int = 3, max_rounds: int = 3):
    """
    Gap filling for fibres the LoG misses (densely packed, saturated fibres merge into one bright plateau
    without a LoG maximum): disks of diameter d are drawn at the known centres, the fibre pixels (median-
    filtered grey value > *threshold*) left uncovered are opened by *open_px*, and every peak of their
    distance transform with ``DT >= min_dt * d`` whose uncovered region holds ``>= min_area`` of a disk becomes
    a new centre (sub-pixel refined with :func:`refine_centers`). The interstitial bright space between
    touching fibres is too thin to pass. Repeated until nothing is added.

    Returns ``(xy_all, added)`` — all centres and a bool array marking the added ones.
    """
    xy = np.asarray(xy, float).reshape(-1, 2)
    im = np.asarray(image)
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY)
    fib = cv2.medianBlur(im.astype(np.uint8), 3) > threshold
    if mask is not None:
        fib &= mask
    disk_area = np.pi * (d_px / 2) ** 2
    added = np.zeros(len(xy), bool)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_px + 1,) * 2)
    for _ in range(max_rounds):
        resid = fib & ~render_center_disks(xy, d_px, fib.shape)
        resid = cv2.morphologyEx(resid.astype(np.uint8), cv2.MORPH_OPEN, k)
        dt = ndi.distance_transform_edt(resid)
        pk = (dt == ndi.maximum_filter(dt, footprint=_disk(0.4 * d_px))) & (dt >= min_dt * d_px)
        if not pk.any():
            break
        lab, _ = ndi.label(resid)
        area = np.bincount(lab.ravel())
        py, px = np.nonzero(pk)
        ok = area[lab[py, px]] >= min_area * disk_area
        py, px, v = py[ok], px[ok], dt[py[ok], px[ok]]
        # one peak per 0.6 d (plateaus / double peaks), strongest first
        new = []
        for i in np.argsort(-v):
            if all((px[i] - a) ** 2 + (py[i] - b) ** 2 > (0.6 * d_px) ** 2 for a, b in new):
                new.append((float(px[i]), float(py[i])))
        if not new:
            break
        xy = np.vstack([xy, np.array(new)])
        added = np.r_[added, np.ones(len(new), bool)]
        xy = refine_centers(im, xy, d_px, threshold)
    return xy, added


def gray_image(a: np.ndarray) -> np.ndarray:
    """8-bit greyscale of a micrograph: 2-D unchanged; grey + constant alpha (2 or 4 channels) -> channel 0;
    RGB(A) -> luma."""
    a = np.asarray(a)
    if a.ndim == 3:
        a = a[..., 0] if a.shape[-1] in (2, 4) and np.all(a[..., -1] == a[..., -1].flat[0]) else \
            cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY)
    return a.astype(np.uint8)


def load_centers(path) -> np.ndarray:
    """(N, 2) fibre centres x, y in px from a centres CSV with columns ``x``, ``y`` (pixel-index convention,
    as :func:`detect_centers` and ``scripts/log_centers_dataset.py`` write them: pixel i has its centre at i)."""
    df = pd.read_csv(path)
    if not {"x", "y"} <= set(df.columns):
        raise ValueError(f"{path}: needs columns 'x' and 'y', found {list(df.columns)}")
    xy = df[["x", "y"]].to_numpy(float)
    return xy[np.isfinite(xy).all(1)]


def specimen_mask(gray: np.ndarray, d_px: float, max_resin_frac: float = 0.01) -> np.ndarray:
    """
    Specimen window for a tape on a uniform background (black embedding or saturated white) or a laminate
    filling the frame. Background = pixels with (almost) no resin-grey value (100-230) within a 3 d box,
    connected to the frame border (fibres alone never fill a 3 d box: their blurred rims are grey); it is
    grown back by half the box to the specimen outline. The rest: closed (d), holes filled, regions < 5 %
    of the frame dropped. No background found: the whole frame.
    """
    g = cv2.medianBlur(gray_image(gray), 5)
    w = int(3 * d_px) | 1
    resin_px = ((g >= 100) & (g < 230)).astype(np.float32)
    cand = (cv2.boxFilter(resin_px, -1, (w, w)) < max_resin_frac).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    bg_ids = [i for i in border if i > 0 and st[i, cv2.CC_STAT_AREA] > 4 * w * w]
    if not bg_ids:
        return np.ones(g.shape, bool)
    bg = cv2.dilate(np.isin(lab, bg_ids).astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, w))) > 0
    m = cv2.morphologyEx((~bg).astype(np.uint8), cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * d_px) | 1,) * 2))
    m = ndi.binary_fill_holes(m)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    m = np.r_[False, st[1:, cv2.CC_STAT_AREA] > 0.05 * m.size][lab]
    return m if m.mean() > 0.05 else np.ones(g.shape, bool)


def _ray_edges(img: np.ndarray, xy: np.ndarray, d_px: float, n_rays: int, s_lo: float, s_hi: float,
               step: float, min_contrast: float, dark_floor: float = -np.inf):
    """
    Edge points on *n_rays* rays from each centre, sub-pixel by linear interpolation, for two levels:

    * ``ray``:   halfway between the fibre core and the darkest value on that ray, so a touching neighbour with
                 a shallow dip still gives a (symmetric) point -> best for the centre
    * ``fibre``: one level per fibre, halfway between the core and the resin around it (lower quartile of the
                 per-ray minima) -> the absolute edge for the radius; contact rays without a dip below it drop

    The darkest value is taken from ``s >= s_lo * d`` on and not below *dark_floor*, so the black embedding at
    the specimen surface does not count as resin. Rays that leave the image before the crossing are invalid, all
    rays of a fibre whose core-resin contrast is below *min_contrast* too.
    Returns ``{"ray": (ex, ey, valid), "fibre": (ex, ey, valid), "theta": theta}``.
    """
    th = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    s = np.arange(0.0, s_hi * d_px + step, step)
    ct, st = np.cos(th), np.sin(th)
    px = xy[:, 0, None, None] + ct[None, :, None] * s[None, None, :]          # (n, K, S)
    py = xy[:, 1, None, None] + st[None, :, None] * s[None, None, :]
    prof = ndi.map_coordinates(img, [py.ravel(), px.ravel()], order=1, mode="constant", cval=np.nan)
    prof = prof.reshape(px.shape)
    core = np.nanmedian(prof[:, :, s <= 0.2 * d_px].reshape(len(xy), -1), axis=1)    # (n,)
    out = s >= s_lo * d_px
    low = np.nanmin(np.where(out[None, None, :], prof, np.inf), axis=2)               # darkest beyond s_lo
    low = np.where(np.isfinite(low), np.maximum(low, dark_floor), np.nan)
    resin = np.nanpercentile(low, 25, axis=1)
    nan_seen = np.cumsum(np.isnan(prof), axis=2) > 0
    take = lambda a, i: np.take_along_axis(a, i[..., None], axis=2)[..., 0]
    good_fibre = (core - resin)[:, None] >= min_contrast

    def crossing(level, extra=True):
        below = prof < level[:, :, None]
        below[:, :, ~out] = False
        i1 = np.maximum(np.argmax(below, axis=2), 1)
        i0 = i1 - 1
        v0, v1 = take(prof, i0), take(prof, i1)
        frac = np.clip((v0 - level) / np.where(v0 - v1 == 0, 1, v0 - v1), 0, 1)
        r_e = s[i0] + frac * step
        valid = below.any(axis=2) & ~take(nan_seen, i1) & good_fibre & extra & (v0 >= level) & np.isfinite(r_e)
        return xy[:, 0, None] + ct[None, :] * r_e, xy[:, 1, None] + st[None, :] * r_e, valid

    with np.errstate(invalid="ignore"):
        e_ray = crossing(0.5 * (core[:, None] + low), (core[:, None] - low) >= min_contrast)   # the ray's own dip
        e_fib = crossing(np.broadcast_to(0.5 * (core + resin)[:, None], low.shape))
    return {"ray": e_ray, "fibre": e_fib, "theta": th, "core": core}


def _fit_circles_batch(ex, ey, w0, c0, r0, prior_w, huber, iters=12):
    """Batched geometric circle fit (Gauss-Newton, Huber weights) with a prior pulling r towards *r0*."""
    n = len(c0)
    cx, cy = c0[:, 0].copy(), c0[:, 1].copy()
    r = np.full(n, r0, float)
    for _ in range(iters):
        dx, dy = ex - cx[:, None], ey - cy[:, None]
        rho = np.maximum(np.hypot(dx, dy), 1e-6)
        e = rho - r[:, None]
        w = w0 * np.minimum(1.0, huber / np.maximum(np.abs(e), 1e-9))
        J = np.stack([-dx / rho, -dy / rho, -np.ones_like(rho)], axis=-1)          # (n, K, 3)
        A = np.einsum("nk,nki,nkj->nij", w, J, J)
        b = -np.einsum("nk,nki,nk->ni", w, J, e)
        A[:, 2, 2] += prior_w
        b[:, 2] -= prior_w * (r - r0)
        A += 1e-9 * np.eye(3)
        step = np.linalg.solve(A, b[..., None])[..., 0]
        cx, cy, r = cx + step[:, 0], cy + step[:, 1], r + step[:, 2]
    dx, dy = ex - cx[:, None], ey - cy[:, None]
    e = np.hypot(dx, dy) - r[:, None]
    inl = (w0 > 0) & (np.abs(e) <= 3 * huber)
    rms = np.sqrt(np.sum(np.where(inl, e ** 2, 0), 1) / np.maximum(inl.sum(1), 1))
    return np.c_[cx, cy], r, rms, inl


def _arc_coverage(ok: np.ndarray, th: np.ndarray) -> np.ndarray:
    """Covered arc in degrees from the valid rays: 360 minus the largest angular gap (one ray = 360/K)."""
    K = len(th)
    out = np.zeros(len(ok))
    for i, row in enumerate(ok):
        a = np.degrees(th[row])
        if len(a) == 0:
            continue
        gaps = np.diff(np.r_[a, a[0] + 360])
        out[i] = 360 - (gaps.max() - 360 / K)
    return out


def fit_circles(image: np.ndarray, xy: np.ndarray, d_px: float, levels: Dict[str, float], n_rays: int = 48,
                min_contrast: float = 0.3, prior: float = 3.0, huber: float = 0.05, min_points: int = 8,
                min_arc: float = 120.0, max_rms: float = 0.08, max_shift: float = 0.5,
                r_range=(0.65, 1.35), passes: int = 2, s_lo: float = 0.3, s_hi: float = 0.9,
                centre_edges: str = "both", min_core: float = 0.5) -> pd.DataFrame:
    """
    Circle refinement of approximate centres (LoG / Voronoi), aimed at fibres whose bright area is cut off or
    biased (partly visible, cut by the image border, uneven brightness) and at a per-fibre diameter.

    For every centre *n_rays* rays are cast and the fibre edge is located on each (sub-pixel, see
    :func:`_ray_edges`). Two edge sets are used:

    1. centre (*centre_edges* ``"ray"``, ``"fibre"`` or ``"both"``): ``ray`` edges sit at the level halfway
       between core and the darkest value *on the ray*, so touching neighbours with a shallow dip still
       contribute symmetric points, ``fibre`` edges at the level of 2.; a geometric circle is fitted (Huber
       weights with ``huber * d``, the radius pulled towards d/2 with the weight of *prior* edge points, so
       short arcs of partly visible fibres stay well posed)
    2. radius: edges at one level per fibre, halfway between core and the resin around it (contact rays
       without such a dip drop out), radius = robust mean distance from the fitted centre, same prior

    Edge points closer to another centre than to their own are dropped (Voronoi); the darkest value is not
    taken below ``resin - 0.25 (fibre - resin)``, so the black embedding at the surface does not count as
    resin; fibres with core-resin contrast below ``min_contrast * (fibre - resin)`` get no fit. *passes* > 1
    casts the rays again from the fitted centre (from inside the image).

    A fit is accepted (``ok``) only on a fibre: core grey value >= ``resin + min_core * (fibre - resin)``
    (grey blobs in the resin and dim false detections keep their centre), with >= *min_points* edge points
    covering >= *min_arc* degrees, rms residual <= ``max_rms * d``, shift <= ``max_shift * d`` and radius in
    ``r_range * d/2``; otherwise the input centre is kept and ``r`` is NaN.

    Returns a DataFrame (one row per input centre): ``x, y, r, ok, n_edge, arc, rms, shift``.
    """
    xy0 = np.asarray(xy, float).reshape(-1, 2)
    cols = ["x", "y", "r", "ok", "n_edge", "arc", "rms", "shift"]
    if not len(xy0):
        return pd.DataFrame(columns=cols)
    im = np.asarray(image)
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY)
    img = ndi.gaussian_filter(cv2.medianBlur(im.astype(np.uint8), 3).astype(np.float32), 0.7)
    r0 = d_px / 2
    contrast = min_contrast * max(levels["fibre"] - levels["resin"], 1.0)
    dark_floor = levels["resin"] - 0.25 * max(levels["fibre"] - levels["resin"], 1.0)
    tree = cKDTree(xy0)
    H, W = img.shape
    cur = xy0.copy()
    best = None
    for p in range(passes):
        start = np.c_[np.clip(cur[:, 0], 0, W - 1), np.clip(cur[:, 1], 0, H - 1)]   # rays start in the image
        edges = _ray_edges(img, start, d_px, n_rays, s_lo, s_hi, 0.25, contrast, dark_floor)
        th = edges["theta"]
        for key in ("ray", "fibre"):            # Voronoi: edge point not closer to another centre (1 px tolerance)
            ex, ey, valid = edges[key]
            own = np.hypot(ex - xy0[:, 0, None], ey - xy0[:, 1, None])
            dn, _ = tree.query(np.c_[np.nan_to_num(ex).ravel(), np.nan_to_num(ey).ravel()], k=1)
            valid &= ~(dn.reshape(ex.shape) < own - 1.0)
        # 1) centre (and a first radius) from the per-ray and / or the per-fibre-level edges
        if centre_edges == "both":
            ex, ey, valid = (np.c_[a, b] for a, b in zip(edges["ray"], edges["fibre"]))
        else:
            ex, ey, valid = edges[centre_edges]
        c, r, rms, inl = _fit_circles_batch(np.where(valid, ex, 0.0), np.where(valid, ey, 0.0), valid.astype(float),
                                            cur, r0, prior, huber * d_px)
        n_edge = inl.sum(1)
        K = len(th)
        arc = _arc_coverage(inl[:, :K] | inl[:, K:] if centre_edges == "both" else inl, th)
        # 2) radius about that centre from the per-fibre-level edges (robust mean, pulled towards d/2)
        fx, fy, fv = edges["fibre"]
        rho = np.where(fv, np.hypot(fx - c[:, 0, None], fy - c[:, 1, None]), 0.0)    # NaN off the image
        has_f = fv.any(1)
        rf = np.full(len(c), r0, float)
        if has_f.any():
            rf[has_f] = np.nanmedian(np.where(fv[has_f], rho[has_f], np.nan), axis=1)
        for _ in range(3):
            w = np.where(fv, np.minimum(1.0, huber * d_px / np.maximum(np.abs(rho - rf[:, None]), 1e-9)), 0.0)
            rf = ((w * rho).sum(1) + prior * r0) / (w.sum(1) + prior)
        r = np.where(fv.sum(1) >= min_points // 2, rf, r)
        shift = np.hypot(*(c - xy0).T)
        bright = edges["core"] >= levels["resin"] + min_core * (levels["fibre"] - levels["resin"])
        ok = (bright & (n_edge >= min_points) & (arc >= min_arc) & (rms <= max_rms * d_px) & (shift <= max_shift * d_px)
              & (r >= r_range[0] * r0) & (r <= r_range[1] * r0) & np.isfinite(c).all(1))
        res = dict(c=c, r=r, rms=rms, n_edge=n_edge, arc=arc, shift=shift, ok=ok)
        if best is None:
            best = res
        else:                                   # a later pass replaces an earlier one only where it is accepted
            for k in best:
                best[k] = np.where(ok[:, None] if best[k].ndim == 2 else ok, res[k], best[k])
            best["ok"] = best["ok"] | ok
        cur = np.where(best["ok"][:, None], best["c"], xy0)
    c, r, rms, n_edge, arc, shift, ok = (best[k] for k in ("c", "r", "rms", "n_edge", "arc", "shift", "ok"))
    out = pd.DataFrame({"x": np.where(ok, c[:, 0], xy0[:, 0]), "y": np.where(ok, c[:, 1], xy0[:, 1]),
                        "r": np.where(ok, r, np.nan), "ok": ok, "n_edge": n_edge, "arc": arc, "rms": rms,
                        "shift": np.where(ok, shift, 0.0)})
    return out


def _fit_conics_batch(ex, ey, w0, c0, huber, iters=10):
    """
    Batched robust conic fit ``A u² + B uv + C v² + D u + E v = 1`` (u, v relative to *c0*), IRLS with Huber
    weights on the Sampson distance F / |grad F|. The linear terms absorb a centre offset, so it does not leak
    into the shape. Returns centre (n, 2), semi-axes a >= b (n,), major-axis angle (rad, image axes), rms, inliers.
    """
    u, v = ex - c0[:, 0, None], ey - c0[:, 1, None]
    X = np.stack([u * u, u * v, v * v, u, v], axis=-1)                      # (n, K, 5)
    w = w0.copy()
    for _ in range(iters):
        A = np.einsum("nk,nki,nkj->nij", w, X, X) + 1e-9 * np.eye(5)
        b = np.einsum("nk,nki->ni", w, X)
        p = np.linalg.solve(A, b[..., None])[..., 0]                        # (n, 5)
        F = np.einsum("nki,ni->nk", X, p) - 1.0
        gx = 2 * p[:, 0, None] * u + p[:, 1, None] * v + p[:, 3, None]
        gy = p[:, 1, None] * u + 2 * p[:, 2, None] * v + p[:, 4, None]
        e = F / np.maximum(np.hypot(gx, gy), 1e-9)
        w = w0 * np.minimum(1.0, huber / np.maximum(np.abs(e), 1e-9))
    M = np.stack([np.stack([p[:, 0], p[:, 1] / 2], -1), np.stack([p[:, 1] / 2, p[:, 2]], -1)], -2)   # (n, 2, 2)
    g = p[:, 3:5]
    with np.errstate(invalid="ignore", divide="ignore"):
        x0 = -0.5 * np.linalg.solve(M + 1e-12 * np.eye(2), g[..., None])[..., 0]
        k = 1.0 + np.einsum("ni,nij,nj->n", x0, M, x0)
        ev, evec = np.linalg.eigh(M / k[:, None, None])                     # ev[0] <= ev[1]
        a, b_ = 1 / np.sqrt(ev[:, 0]), 1 / np.sqrt(ev[:, 1])                # a: major (smallest eigenvalue)
    theta = np.arctan2(evec[:, 1, 0], evec[:, 0, 0])
    inl = (w0 > 0) & (np.abs(e) <= 3 * huber)
    rms = np.sqrt(np.sum(np.where(inl, e ** 2, 0), 1) / np.maximum(inl.sum(1), 1))
    return c0 + x0, a, b_, theta, rms, inl


def fit_ellipses(image: np.ndarray, xy: np.ndarray, d_px: float, levels: Dict[str, float], n_rays: int = 64,
                 min_contrast: float = 0.3, huber: float = 0.05, min_points: int = 16, min_arc: float = 240.0,
                 max_rms: float = 0.06, max_shift: float = 0.25, ax_range=(0.65, 1.4), max_ratio: float = 1.5,
                 s_lo: float = 0.3, s_hi: float = 0.9) -> pd.DataFrame:
    """
    Ellipse fit of every fibre outline around good centres (e.g. the circle-fit centres of :func:`fit_circles`).

    A fibre cut obliquely is an ellipse: minor axis = fibre diameter, axis ratio a/b = 1/cos(psi) with psi the
    angle between fibre and section normal, major axis along the fibre's projection onto the section. Edge points
    at one level per fibre (halfway between core and the resin around it, :func:`_ray_edges`; contact rays without
    a dip drop out, points closer to another centre too) on *n_rays* rays; robust general conic fit
    (:func:`_fit_conics_batch`). Accepted (``ok``) with >= *min_points* points over >= *min_arc* degrees, rms
    <= ``max_rms * d``, centre shift <= ``max_shift * d``, semi-axes in ``ax_range * d/2`` and a/b <= *max_ratio*.

    Single fibres are noisy (pixel steps, real shape scatter, a few % in a/b): use :func:`shape_tensor` and
    :func:`mean_inclination` over many fibres (a ply, a tile) for the orientation.

    Returns a DataFrame (one row per input centre): ``x_e, y_e`` (ellipse centre), ``a, b`` (semi-axes, a >= b,
    px), ``theta`` (major-axis angle to image x in degrees, image axes with y down, [0, 180)), ``ok``,
    ``n_edge``, ``arc``, ``rms``; NaN where not accepted.
    """
    xy0 = np.asarray(xy, float).reshape(-1, 2)
    cols = ["x_e", "y_e", "a", "b", "theta", "ok", "n_edge", "arc", "rms"]
    if not len(xy0):
        return pd.DataFrame(columns=cols)
    im = np.asarray(image)
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_RGB2GRAY)
    img = ndi.gaussian_filter(cv2.medianBlur(im.astype(np.uint8), 3).astype(np.float32), 0.7)
    H, W = img.shape
    contrast = min_contrast * max(levels["fibre"] - levels["resin"], 1.0)
    dark_floor = levels["resin"] - 0.25 * max(levels["fibre"] - levels["resin"], 1.0)
    start = np.c_[np.clip(xy0[:, 0], 0, W - 1), np.clip(xy0[:, 1], 0, H - 1)]
    edges = _ray_edges(img, start, d_px, n_rays, s_lo, s_hi, 0.25, contrast, dark_floor)
    ex, ey, valid = edges["fibre"]
    own = np.hypot(ex - xy0[:, 0, None], ey - xy0[:, 1, None])
    dn, _ = cKDTree(xy0).query(np.c_[np.nan_to_num(ex).ravel(), np.nan_to_num(ey).ravel()], k=1)
    valid = valid & ~(dn.reshape(ex.shape) < own - 1.0)
    out = np.full((len(xy0), len(cols)), np.nan)
    c, a, b, th, rms, inl = _fit_conics_batch(np.where(valid, ex, 0.0), np.where(valid, ey, 0.0),
                                              valid.astype(float), xy0, huber * d_px)
    n_edge = inl.sum(1)
    arc = _arc_coverage(inl, edges["theta"])
    r0 = d_px / 2
    with np.errstate(invalid="ignore"):
        ok = ((n_edge >= min_points) & (arc >= min_arc) & (rms <= max_rms * d_px)
              & (np.hypot(*(c - xy0).T) <= max_shift * d_px) & np.isfinite(a) & np.isfinite(b)
              & (b >= ax_range[0] * r0) & (a <= ax_range[1] * r0) & (a / b <= max_ratio))
    out = pd.DataFrame({"x_e": c[:, 0], "y_e": c[:, 1], "a": a, "b": b, "theta": np.degrees(th) % 180.0,
                        "ok": ok, "n_edge": n_edge, "arc": arc, "rms": rms})
    out.loc[~ok, ["x_e", "y_e", "a", "b", "theta"]] = np.nan
    return out


def shape_tensor(a, b, theta_deg) -> np.ndarray:
    """Normalised second-moment tensors (n, 2, 2), trace 2, of ellipses with semi-axes a >= b and major-axis
    angle *theta_deg* (image axes); a circle gives the identity."""
    a, b, t = (np.asarray(v, float).reshape(-1) for v in (a, b, np.radians(theta_deg)))
    c, s = np.cos(t), np.sin(t)
    R = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    D = np.zeros((len(a), 2, 2))
    D[:, 0, 0], D[:, 1, 1] = a ** 2, b ** 2
    T = R @ D @ np.swapaxes(R, 1, 2)
    return 2 * T / np.trace(T, axis1=1, axis2=2)[:, None, None]


def mean_inclination(T: np.ndarray) -> Dict[str, float]:
    """
    Fibre inclination from the mean of many shape tensors (:func:`shape_tensor`, NaN rows ignored): random
    shape noise averages out, the common ellipticity stays. ``ratio`` = a/b of the mean ellipse, ``psi`` =
    arccos(b/a) in degrees (angle between fibre and section normal), ``chi`` = major-axis direction in degrees,
    counter-clockwise from image x with y pointing UP (-90, 90], ``n`` = tensors used.
    """
    T = np.asarray(T, float).reshape(-1, 2, 2)
    T = T[np.isfinite(T).all(axis=(1, 2))]
    if not len(T):
        return {"ratio": np.nan, "psi": np.nan, "chi": np.nan, "n": 0}
    ev, evec = np.linalg.eigh(T.mean(0))
    ratio = float(np.sqrt(ev[1] / ev[0]))
    chi = -np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))                   # y down -> y up
    chi = (chi + 90.0) % 180.0 - 90.0
    return {"ratio": ratio, "psi": float(np.degrees(np.arccos(min(1.0, 1 / ratio)))), "chi": float(chi), "n": len(T)}


def synthetic_fibre_image(shape_hw=(600, 900), d_px: float = 23.0, rel_sd: float = 0.05, vf: float = 0.5,
                          gap: float = 0.3, blur: float = 1.2, noise: float = 6.0, resin: float = 115.0,
                          fibre: float = 240.0, shade: float = 0.15, seed: int = 0):
    """
    Synthetic cross-section with known fibre centres and radii, for validating centre / radius estimators.
    Random sequential addition of disks (diameter ``d_px * (1 + rel_sd * N(0,1))``, at least *gap* px apart,
    centres up to d/2 outside the frame, so fibres are cut by the border) up to about *vf*; rendered 4x
    supersampled (exact sub-pixel edges), blurred (*blur* px), with a brightness drift of +- *shade* along x
    and Gaussian noise (*noise* grey values). Returns ``(image uint8, xy (n, 2), r (n,))``; pixel centres at
    integer coordinates, as for the detector.
    """
    rng = np.random.default_rng(seed)
    H, W = shape_hw
    target = vf * H * W / (np.pi * (d_px / 2) ** 2) * 1.15
    cell = d_px * 1.5
    grid: Dict = {}
    pts, rad = [], []
    tries = 0
    while len(pts) < target and tries < 200 * target:
        tries += 1
        x, y = rng.uniform(-d_px / 2, W + d_px / 2), rng.uniform(-d_px / 2, H + d_px / 2)
        r = d_px / 2 * (1 + rel_sd * rng.standard_normal())
        gx, gy = int(x // cell), int(y // cell)
        near = [j for a in (-1, 0, 1) for b in (-1, 0, 1) for j in grid.get((gx + a, gy + b), ())]
        if any(np.hypot(pts[j][0] - x, pts[j][1] - y) < rad[j] + r + gap for j in near):
            continue
        grid.setdefault((gx, gy), []).append(len(pts))
        pts.append((x, y)); rad.append(r)
    P, R = np.array(pts), np.array(rad)
    ss = 4
    big = np.zeros((H * ss, W * ss), bool)
    for (x, y), r in zip(P, R):
        x0, x1 = int(max((x - r - 1) * ss, 0)), int(min((x + r + 2) * ss, W * ss))
        y0, y1 = int(max((y - r - 1) * ss, 0)), int(min((y + r + 2) * ss, H * ss))
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1] / ss + (0.5 / ss - 0.5)
        big[y0:y1, x0:x1] |= (xx - x) ** 2 + (yy - y) ** 2 <= r * r
    frac = cv2.resize(big.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
    g = ndi.gaussian_filter(resin + (fibre - resin) * frac, blur)
    g = g * (1 + shade * np.sin(np.linspace(0, 3, W)))[None, :] + noise * rng.standard_normal((H, W))
    return np.clip(g, 0, 255).astype(np.uint8), P, R
