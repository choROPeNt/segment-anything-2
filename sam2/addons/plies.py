"""
Ply segmentation and per-ply fibre orientation of laminate cross-sections from fibre centres.

Ply interfaces are resin-rich bands running roughly along x (wavy, inclined). They are traced as
minimum-cost seams through a smoothed fibre-fraction map (dynamic programming column by column, slope
limited), found one after the other until the next seam is no longer resin-rich; every fibre then gets
the number of interfaces above it as its ply index. With per-fibre ellipses (``fit_ellipses``) the mean
shape tensor per ply gives the fibre inclination psi and direction chi of every ply
(``mean_inclination``); in a +-theta laminate cut across 0° the two ply families tilt their ellipses to
opposite sides, which tentatively assigns each ply its sign.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .fibre_centers import mean_inclination, shape_tensor


def fibre_fraction_map(xy: np.ndarray, r: np.ndarray, shape_hw, cell: float, sigma_xy=(4.0, 0.6),
                       mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Coarse fibre-fraction map: fibre areas pi r² binned on a grid of *cell* px, smoothed with an anisotropic
    Gaussian of ``sigma_xy`` (in cells; wide along x so interfaces stay connected, narrow along y so they
    stay sharp). Cells outside *mask* (image size) take the median, so they neither attract nor block seams.
    """
    H, W = shape_hw
    ny, nx = int(np.ceil(H / cell)), int(np.ceil(W / cell))
    xy = np.asarray(xy, float)
    r = np.broadcast_to(np.asarray(r, float), (len(xy),))
    ok = np.isfinite(xy).all(1) & np.isfinite(r)
    h, _, _ = np.histogram2d(xy[ok, 1], xy[ok, 0], bins=(ny, nx), range=((0, ny * cell), (0, nx * cell)),
                             weights=np.pi * r[ok] ** 2)
    phi = h / cell ** 2
    if mask is not None:
        m = np.asarray(mask, bool)
        cov = ndi.zoom(m.astype(float), (ny / m.shape[0], nx / m.shape[1]), order=1) > 0.5
        phi = np.where(cov, phi, np.nan)
    med = np.nanmedian(phi)
    phi = np.where(np.isfinite(phi), phi, med)
    return ndi.gaussian_filter(phi, (sigma_xy[1], sigma_xy[0]), mode="nearest")


def _best_seam(cost: np.ndarray, max_step: int) -> np.ndarray:
    """Minimum-sum path through *cost* (ny, nx) from the left to the right column, row change <= max_step
    per column. Returns the row index per column."""
    ny, nx = cost.shape
    acc = cost[:, 0].copy()
    back = np.zeros((ny, nx), np.int32)
    rows = np.arange(ny)
    for j in range(1, nx):
        best = np.full(ny, np.inf)
        arg = rows.copy()
        for s in range(-max_step, max_step + 1):
            src = rows + s
            valid = (src >= 0) & (src < ny)
            cand = np.full(ny, np.inf)
            cand[valid] = acc[src[valid]] + 0.02 * abs(s)            # small bend penalty: straight when equal
            better = cand < best
            best[better], arg[better] = cand[better], src[better]
        acc = best + cost[:, j]
        back[:, j] = arg
    path = np.zeros(nx, np.int32)
    path[-1] = int(np.argmin(acc))
    for j in range(nx - 1, 0, -1):
        path[j - 1] = back[path[j], j]
    return path


def _longest_run(m: np.ndarray) -> np.ndarray:
    """Mask of the longest run of True in the 1-D mask *m*."""
    out = np.zeros_like(m, bool)
    if not m.any():
        return out
    d = np.diff(np.r_[0, m.astype(int), 0])
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    j = int(np.argmax(ends - starts))
    out[starts[j]:ends[j]] = True
    return out


def _merge_partial(y: np.ndarray, H: float) -> np.ndarray:
    """Join interface pieces that are inside the image in disjoint column ranges and run outside through the
    same edge where the other one is inside (one interface dipping out of the image and back), sorted again."""
    y = [r.copy() for r in np.asarray(y, float)]
    merged = True
    while merged and len(y) > 1:
        merged = False
        for i in range(len(y)):
            for j in range(i + 1, len(y)):
                ii, jj = (y[i] >= 0) & (y[i] < H), (y[j] >= 0) & (y[j] < H)
                if (ii & jj).any() or not ii.any() or not jj.any():
                    continue
                ei, ej = set(np.unique(y[i][jj])), set(np.unique(y[j][ii]))
                if len(ei) == 1 and ei == ej:
                    y[i] = np.where(jj, y[j], y[i])
                    del y[j]
                    merged = True
                    break
            if merged:
                break
    y = np.array(y).reshape(-1, len(y[0]) if y else 0)
    return y[np.argsort([np.mean(np.clip(r, 0, H)) for r in y])] if len(y) else y


def ply_boundaries(xy: np.ndarray, r, shape_hw, d_px: float, mask: Optional[np.ndarray] = None,
                   cell_d: float = 0.5, sigma_d=(3.0, 0.4), max_slope: float = 0.25,
                   min_thickness_d: float = 7.0, resin_frac: float = 0.6, min_span: float = 0.3,
                   max_plies: int = 40) -> Dict:
    """
    Ply interfaces as resin-rich seams across the image.

    Fibre fraction on a grid of ``cell_d * d`` (:func:`fibre_fraction_map`, smoothing ``sigma_d`` in d along
    x and y). Seams are traced left to right with a slope of at most *max_slope* (one row step per
    ``1 / max_slope`` columns); each accepted seam blocks ``+- min_thickness_d * d`` for the next ones.

    Inclined interfaces may enter or leave through the top or bottom edge: the bands within
    ``min_thickness_d / 2 * d`` of these edges count as outside the image, with the neutral cost *resin_frac*,
    and stay open to every seam. Only the longest contiguous in-image stretch of a seam counts (the rest is
    taken as outside). A seam is accepted when this stretch covers at least *min_span* of the width and its mean fibre fraction there is below ``resin_frac`` times the map's median (a real interface
    is resin-rich all along). Rejected candidates are blocked and the search goes on.

    Returns ``{"y": (k, W) interface y per image column, sorted top to bottom, -1 where the interface runs
    above the image and H below it, "phi": map, "cell": px, "score": (k,) mean phi / median along the
    in-image part, "span": (k,) in-image fraction of the width}``.
    """
    H, W = shape_hw
    cell = cell_d * d_px
    phi = fibre_fraction_map(xy, r, shape_hw, cell, (sigma_d[0] / cell_d, sigma_d[1] / cell_d), mask)
    ny, nx = phi.shape
    med = float(np.median(phi))
    cost = phi / med
    k = max(1, int(round(1.0 / max_slope)))                  # one row step per k columns: slope <= 1/k
    nb = int(np.ceil(nx / k))
    pad = np.pad(cost, ((0, 0), (0, nb * k - nx)), mode="edge")
    cb = pad.reshape(ny, nb, k).mean(2)                       # column blocks
    band = int(np.ceil(min_thickness_d / cell_d))             # next interface at least min_thickness away
    edge = int(np.ceil(0.5 * min_thickness_d / cell_d))
    rows = np.arange(ny)[:, None]
    cols = np.arange(nb)
    outside = (rows < edge) | (rows >= ny - edge)             # (ny, 1): edge bands = outside the image
    cb = np.where(outside, resin_frac, cb)
    blocked = np.zeros_like(cb, bool)
    seams, scores, spans = [], [], []
    for _ in range(4 * max_plies):
        if len(seams) >= max_plies:
            break
        path = _best_seam(np.where(blocked & ~outside, 1e3, cb), 1)
        inside = _longest_run(~outside[path, 0])              # one contiguous stretch inside the image
        if not inside.any() or blocked[path, cols][inside].any():
            break                                             # no free seam left
        score, span = float(cb[path, cols][inside].mean()), float(inside.mean())
        if score > resin_frac:
            break                                             # best candidate not resin-rich: done
        if span < min_span:
            blocked |= (np.abs(rows - path[None, :]) <= 1) & inside[None, :]   # short pocket: block, go on
            continue
        seams.append((path, inside)); scores.append(score); spans.append(span)
        blocked |= (np.abs(rows - path[None, :]) < band) & inside[None, :]
    order = np.argsort([p[ins].mean() for p, ins in seams]) if seams else []
    xc = (np.arange(nb) + 0.5) * k * cell
    y = []
    for i in order:
        p, ins = seams[i]
        out_y = np.where(p < ny / 2, -1.0, float(H))
        yi = np.interp(np.arange(W), xc, np.where(ins, (p + 0.5) * cell, out_y))
        out_col = np.interp(np.arange(W), xc, (~ins).astype(float)) > 0.5
        y.append(np.where(out_col, np.interp(np.arange(W), xc, out_y), yi))
    y = np.array(y).reshape(-1, W)
    y = _merge_partial(y, H)
    return {"y": y, "phi": phi, "cell": cell, "score": np.array(scores)[order] if seams else np.array([]),
            "span": np.array(spans)[order] if seams else np.array([])}


def assign_plies(xy: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    """Ply index per point = number of interfaces (``ply_boundaries()["y"]``, (k, W)) above it."""
    xy = np.asarray(xy, float)
    if not len(boundaries):
        return np.zeros(len(xy), int)
    xi = np.clip(np.round(xy[:, 0]).astype(int), 0, boundaries.shape[1] - 1)
    return (boundaries[:, xi] < xy[None, :, 1]).sum(0)


def _two_family_split(chi: np.ndarray, w: np.ndarray) -> float:
    """Midpoint between the two clusters of ply directions *chi* (degrees, axial: wrapped into +-90° about
    their circular mean first): the 1-D split with the smallest weighted within-cluster variance. One value or
    all equal: that value."""
    chi, w = np.asarray(chi, float), np.asarray(w, float)
    if len(chi) < 2:
        return float(chi[0]) if len(chi) else 0.0
    c0 = 0.5 * np.degrees(np.angle(np.sum(w * np.exp(2j * np.radians(chi)))))
    x = (chi - c0 + 90.0) % 180.0 - 90.0
    o = np.argsort(x)
    x, w = x[o], w[o]
    best, ref = np.inf, x.mean()
    for i in range(1, len(x)):
        a, b = slice(0, i), slice(i, None)
        ma, mb = np.average(x[a], weights=w[a]), np.average(x[b], weights=w[b])
        sse = np.sum(w[a] * (x[a] - ma) ** 2) + np.sum(w[b] * (x[b] - mb) ** 2)
        if sse < best:
            best, ref = sse, 0.5 * (ma + mb)
    return float((ref + c0 + 90.0) % 180.0 - 90.0)


def ply_orientation(ply: np.ndarray, a, b, theta, min_fibres: int = 50, n_sd: float = 2.0) -> pd.DataFrame:
    """
    Mean fibre inclination per ply from per-fibre ellipses (semi-axes *a*, *b*, angle *theta* in degrees as
    :func:`~sam2.addons.fibre_centers.fit_ellipses` gives them; NaN rows ignored): ``ratio``, ``psi`` and
    ``chi`` (:func:`~sam2.addons.fibre_centers.mean_inclination`), ``n``, the bootstrap SD of psi and chi
    (``psi_sd``, ``chi_sd``), ``dchi`` = chi minus the split between the two chi clusters of the plies (:func:`_two_family_split`), and ``family`` = sign of dchi
    (+1 / -1) where ``|dchi| > n_sd * chi_sd`` and the ply has >= *min_fibres* ellipses, else 0 (undecided).

    Why the sign of dchi separates the families of a +-theta laminate cut across 0°: a section pitched by a
    small angle alpha (about the in-plane axis x) projects fibre (+-sin theta, 0, cos theta) to a major axis
    at tan chi = +-sin(alpha) cos(theta) / sin(theta), i.e. to opposite sides, with the same psi for both.
    Which family is +theta needs the sign of alpha (or the known stacking): the assignment is up to one sign.
    """
    T = shape_tensor(a, b, theta)
    ply = np.asarray(ply)
    rng = np.random.default_rng(0)
    rows = []
    for k in np.unique(ply):
        Tk = T[(ply == k) & np.isfinite(T).all(axis=(1, 2))]
        if not len(Tk):
            continue                                          # ply without accepted ellipses (edge sliver)
        m = mean_inclination(Tk)
        boots = [mean_inclination(Tk[rng.integers(0, len(Tk), len(Tk))]) for _ in range(50)] if len(Tk) else []
        rows.append({"ply": int(k), **m,
                     "psi_sd": float(np.std([s["psi"] for s in boots])) if boots else np.nan,
                     "chi_sd": float(np.std([s["chi"] for s in boots])) if boots else np.nan})
    df = pd.DataFrame(rows)
    good = df.n >= min_fibres
    ref = _two_family_split(df.chi[good].to_numpy(), df.n[good].to_numpy()) if good.any() else 0.0
    dchi = (df.chi - ref + 90.0) % 180.0 - 90.0
    df["dchi"] = dchi
    sig = good & (dchi.abs() > n_sd * df.chi_sd)
    df["family"] = np.where(sig, np.sign(dchi), 0).astype(int)
    return df


def interface_angle(boundaries: np.ndarray) -> float:
    """Mean angle of the ply interfaces (``ply_boundaries()["y"]``) to image x in degrees, y pointing UP
    (same convention as chi); NaN without interfaces."""
    if not len(boundaries):
        return np.nan
    x = np.arange(boundaries.shape[1])
    H = boundaries.max()
    slopes = [np.polyfit(x[(yb >= 0) & (yb < H)], yb[(yb >= 0) & (yb < H)], 1)[0] for yb in boundaries
              if ((yb >= 0) & (yb < H)).sum() > 10]
    return float(-np.degrees(np.arctan(np.mean(slopes))))


def pm_theta_frame(ply: np.ndarray, a, b, theta, family: Dict[int, int]) -> Dict[str, float]:
    """
    Fit of a +-theta laminate section: fibres of all plies of each family (``family`` = {ply: +1 / -1 / 0},
    as :func:`ply_orientation` gives it) pooled into one mean shape tensor per family (A = +1, B = -1).

    Model (small angles): fibres (+-sin theta, 0, cos theta) in a section rotated by yaw beta (about the
    thickness axis) and pitch alpha (about the in-plane axis), image rotated by chi0. Then psi_A,B = theta -+
    beta, chi_A,B = chi0 +- delta with tan delta = sin(alpha) / tan(psi). Returns ``theta`` = mean psi,
    ``yaw`` = (psi_B - psi_A) / 2, ``chi0``, ``delta`` = (chi_A - chi_B) / 2, ``pitch`` (degrees), and the
    per-family psi / chi / n. Which family is +theta is not determined (sign of alpha unknown).
    """
    T = shape_tensor(a, b, theta)
    ply = np.asarray(ply)
    fam = np.array([family.get(int(k), 0) for k in ply])
    mA, mB = mean_inclination(T[fam == 1]), mean_inclination(T[fam == -1])
    out = {"psi_A": mA["psi"], "chi_A": mA["chi"], "n_A": mA["n"],
           "psi_B": mB["psi"], "chi_B": mB["chi"], "n_B": mB["n"]}
    if not (mA["n"] and mB["n"]):
        return {**out, "theta": np.nan, "yaw": np.nan, "chi0": np.nan, "delta": np.nan, "pitch": np.nan}
    dchi = (mA["chi"] - mB["chi"] + 90.0) % 180.0 - 90.0
    th = 0.5 * (mA["psi"] + mB["psi"])
    s = np.tan(np.radians(0.5 * dchi)) * np.tan(np.radians(th))
    return {**out, "theta": th, "yaw": 0.5 * (mB["psi"] - mA["psi"]),
            "chi0": float((mB["chi"] + 0.5 * dchi + 90.0) % 180.0 - 90.0), "delta": 0.5 * dchi,
            "pitch": float(np.degrees(np.arcsin(np.clip(s, -1, 1))))}


def refine_interfaces(boundaries: np.ndarray, xy: np.ndarray, ply: np.ndarray, a, b, theta,
                      family: Dict[int, int], chi_ref: float, d_px: float, block_d: float = 12.0,
                      max_shift_d: float = 10.0, min_gap_d: float = 3.0, step_d: float = 0.5,
                      side_d: float = 3.0, smooth_per_d: float = 0.5, prior_per_d: float = 0.1,
                      phi: Optional[np.ndarray] = None, cell: Optional[float] = None,
                      resin_weight: float = 10.0) -> np.ndarray:
    """
    Move ply interfaces locally to where the fibre orientation changes family.

    The fibre-fraction seams of :func:`ply_boundaries` cannot tell on which side of a wide resin pocket an
    interface runs. Between plies of opposite families (``family`` = {ply: +1 / -1}, from
    :func:`ply_orientation`; *ply* the current fibre labels) the ellipses lean to opposite sides of *chi_ref*:
    per fibre q = (a² - b²) / (a² + b²) * sin(2 (chi - chi_ref)), > 0 for family +1 (noisy: the mean per ply is
    a few % of its scatter, so single blocks are not decisive).

    Per interface, in column blocks of *block_d* d, every shift o (steps of ``step_d * d`` within
    +-``max_shift_d * d``, keeping ``min_gap_d * d`` to the neighbours) gets the log-likelihood gain of
    relabelling the fibres it moves: with q ~ N(+-mu, sigma²) per family (mu = mean |q| per ply, sigma² the
    pooled scatter within plies), g(o) = mu / sigma² * f_up * (sum q above - sum q below), relative to o = 0,
    in nats. The plies on either side are the majority labels within ``side_d * d`` of the seam. The shifts of
    all blocks are chosen together by dynamic programming: maximise sum g - ``smooth_per_d`` * |o_j - o_j-1| / d
    - ``prior_per_d`` * |o_j| / d (nats). Blocks between plies of the same or undecided family have g = 0 (they
    follow their neighbours, pulled back to the seam). Parts outside the image (y = -1 / H) stay.

    The penalties are set so that noise alone does not move the seams: on Laminate Ref with the ellipse
    orientations shuffled among the fibres the interfaces move 0.4 µm on average (real data: 11 µm); with
    smooth 0.3 / prior 0.05 the shuffled data move them as much as the real ones. Optimising the assignment
    inflates the chi contrast between plies a little (selection bias): quote per-ply chi with that in mind.
    Returns the refined boundaries (k, W).
    """
    B = np.array(boundaries, float)
    if not len(B):
        return B
    k_if, W = B.shape
    H = float(B.max())
    xy = np.asarray(xy, float)
    ply = np.asarray(ply)
    a, b, th = (np.asarray(v, float) for v in (a, b, theta))
    q = (a ** 2 - b ** 2) / (a ** 2 + b ** 2) * np.sin(np.radians(2 * (-th - chi_ref)))   # chi = -theta (y up)
    good = np.isfinite(q)
    labs = np.unique(ply[good])
    means = np.array([q[good & (ply == k)].mean() for k in labs])
    cnt = np.array([(good & (ply == k)).sum() for k in labs])
    mu = float(np.average(np.abs(means), weights=cnt))
    var = float(np.sum([np.sum((q[good & (ply == k)] - m) ** 2) for k, m in zip(labs, means)]) / max(cnt.sum() - len(labs), 1))
    llr = mu / max(var, 1e-12)
    w = block_d * d_px
    edges = np.arange(0, W + w, w)
    centres = (0.5 * (edges[:-1] + edges[1:])).clip(max=W - 1)
    rel = None if phi is None else np.asarray(phi, float) / float(np.median(phi))
    offs = np.arange(-max_shift_d, max_shift_d + 1e-9, step_d) * d_px
    nb, no = len(centres), len(offs)
    gap = min_gap_d * d_px
    out = B.copy()
    for i in range(k_if):
        G = np.zeros((nb, no))
        active = np.zeros(nb, bool)
        for j, (x0, x1) in enumerate(zip(edges[:-1], edges[1:])):
            cols = slice(int(x0), int(min(x1, W)))
            yb = B[i, cols]
            if not len(yb) or (yb < 0).any() or (yb >= H).any():
                continue
            active[j] = True
            y0 = float(np.mean(yb))
            lo = (np.mean(out[i - 1, cols]) + gap) if i > 0 and (out[i - 1, cols] >= 0).all() else gap
            hi = (np.mean(B[i + 1, cols]) - gap) if i < k_if - 1 and (B[i + 1, cols] < H).all() else H - gap
            G[j, (y0 + offs < lo) | (y0 + offs > hi)] = -np.inf
            G[j, no // 2] = max(G[j, no // 2], 0.0)                 # the seam itself always allowed
            if rel is not None:                                       # stay in the resin
                c0, c1 = int(x0 / cell), max(int(min(x1, W) / cell), int(x0 / cell) + 1)
                prof = rel[:, c0:c1].mean(1)                           # rel. fibre fraction per map row
                rows_y = (np.arange(len(prof)) + 0.5) * cell
                cost = np.interp(y0 + offs, rows_y, prof)
                G[j] -= resin_weight * (cost - np.interp(y0, rows_y, prof))
            sel = good & (xy[:, 0] >= x0) & (xy[:, 0] < x1) & (np.abs(xy[:, 1] - y0) < offs[-1] + d_px)
            if sel.sum() < 10:
                continue
            ys, qs, ps = xy[sel, 1], q[sel], ply[sel]
            up = ps[(ys < y0) & (ys > y0 - side_d * d_px)]
            dn = ps[(ys >= y0) & (ys < y0 + side_d * d_px)]
            if not len(up) or not len(dn):
                continue
            f_up = family.get(int(np.bincount(up).argmax()), 0)
            f_dn = family.get(int(np.bincount(dn).argmax()), 0)
            if f_up == 0 or f_dn == 0 or f_up == f_dn:
                continue
            o = np.argsort(ys)
            ys, qs = ys[o], qs[o] * f_up
            cs = np.r_[0.0, np.cumsum(qs)]
            S = 2 * cs[np.searchsorted(ys, y0 + offs)] - qs.sum()    # f_up (sum above - sum below)
            S0 = 2 * cs[np.searchsorted(ys, y0)] - qs.sum()
            G[j] += llr * (S - S0)
        if not active.any():
            continue
        # DP over blocks: maximise sum G - smooth |do| - prior |o|
        pen = smooth_per_d * np.abs(offs[:, None] - offs[None, :]) / d_px
        prior = prior_per_d * np.abs(offs) / d_px
        acc = G[0] - prior
        back = np.zeros((nb, no), int)
        for j in range(1, nb):
            tot = acc[None, :] - pen                                 # [to, from]
            back[j] = np.argmax(tot, axis=1)
            acc = tot[np.arange(no), back[j]] + G[j] - prior
        path = np.zeros(nb, int)
        path[-1] = int(np.argmax(acc))
        for j in range(nb - 1, 0, -1):
            path[j - 1] = back[j, path[j]]
        shift = np.where(active, offs[path], 0.0)
        d = np.interp(np.arange(W), centres, shift)
        inside = (B[i] >= 0) & (B[i] < H)
        new = np.where(inside, B[i] + d, B[i])
        if i > 0:                                                  # never cross the (refined) one above
            above = (out[i - 1] >= 0) & inside
            new = np.where(above, np.maximum(new, out[i - 1] + gap), new)
        out[i] = new
    return out


def local_ply_angle(xy: np.ndarray, boundaries: np.ndarray, d_px: float, window_d: float = 4.0) -> np.ndarray:
    """
    Local ply direction at each point, in degrees to image x with y pointing UP (as chi): the slopes of the
    nearest interface above and below (``ply_boundaries()["y"]``, smoothed over ``window_d * d``),
    interpolated linearly in depth between them (only one where the point lies above the first / below the
    last interface, or the other one runs outside the image). 0 without interfaces.

    A ply rotated by s within the section rotates the major axes of both fibre families by s, so measuring
    chi relative to this angle removes ply waviness and inclination from the family signal
    (``ply_orientation(..., theta + local_ply_angle)``).
    """
    xy = np.asarray(xy, float)
    B = np.asarray(boundaries, float)
    if not len(B):
        return np.zeros(len(xy))
    k, W = B.shape
    H = float(B.max())
    inside = (B >= 0) & (B < H)
    win = max(3, int(window_d * d_px) | 1)
    slope = np.zeros_like(B)
    for i in range(k):
        yb = np.where(inside[i], B[i], np.nan)
        g = np.gradient(yb)
        g = np.where(np.isfinite(g), g, 0.0)
        wts = ndi.uniform_filter1d(np.isfinite(np.gradient(yb)).astype(float), win, mode="nearest")
        slope[i] = ndi.uniform_filter1d(g, win, mode="nearest") / np.maximum(wts, 1e-9)
    ang = -np.degrees(np.arctan(slope))                                     # y down -> y up
    xi = np.clip(np.round(xy[:, 0]).astype(int), 0, W - 1)
    yb, ins, an = B[:, xi], inside[:, xi], ang[:, xi]                        # (k, n)
    dy = xy[None, :, 1] - yb
    up = np.where(ins & (dy >= 0), dy, np.inf)                               # interfaces above
    dn = np.where(ins & (dy < 0), -dy, np.inf)                               # interfaces below
    iu, idn = up.argmin(0), dn.argmin(0)
    du, dd = up.min(0), dn.min(0)
    n = np.arange(len(xy))
    au, ad = an[iu, n], an[idn, n]
    both = np.isfinite(du) & np.isfinite(dd)
    mix = (au * np.where(both, dd, 0.0) + ad * np.where(both, du, 0.0)) / np.maximum(np.where(both, du + dd, 1.0), 1e-9)
    return np.where(both, mix, np.where(np.isfinite(du), au, np.where(np.isfinite(dd), ad, 0.0)))


def ply_thickness(boundaries: np.ndarray, H: int) -> Dict[int, Dict[str, float]]:
    """
    Vertical ply thickness per ply index (as :func:`assign_plies` numbers them): per image column the
    interval between consecutive interfaces (clipped to the image), median and IQR over the columns where the
    ply is present. ``edge`` = the ply touches the top or bottom of the image somewhere (thickness truncated).
    """
    B = np.asarray(boundaries, float)
    W = B.shape[1] if len(B) else 1
    vals = np.sort(np.clip(B, 0, H), axis=0) if len(B) else np.zeros((0, W))
    lo = np.vstack([np.zeros((1, W)), vals])
    hi = np.vstack([vals, np.full((1, W), float(H))])
    out = {}
    for k in range(len(lo)):
        wdt = hi[k] - lo[k]
        pres = wdt > 0
        if not pres.any():
            continue
        edge = bool(((lo[k] <= 0) & pres).any() or ((hi[k] >= H) & pres).any())
        out[k] = {"thickness_px": float(np.median(wdt[pres])),
                  "thickness_iqr_px": float(np.subtract(*np.percentile(wdt[pres], [75, 25]))), "edge": edge}
    return out


def apply_interface_fixes(boundaries: np.ndarray, fixes: pd.DataFrame, H: int) -> np.ndarray:
    """
    Manual corrections of ply interfaces (``ply_boundaries()["y"]``, numbered top to bottom from 0, as the
    figures label them). *fixes* has columns ``interface``, ``x``, ``y`` (px, image axes):

    - points for an existing interface replace it between the first and last point (linear through the
      points, sorted by x; a first / last point within 1 % of the width from an image edge extends to it);
    - points for an index >= the number of interfaces add a new interface through them, kept flat from the
      first / last point to the image edges (y <= 0 or >= H there means: the interface leaves the image);
    - a row with ``x`` empty (NaN) deletes that interface.

    Applied on the original numbering, then the interfaces are sorted top to bottom again.
    """
    B = [np.array(b, float) for b in np.asarray(boundaries, float)]
    W = B[0].shape[0] if B else int(np.nanmax(fixes.x)) + 1
    cols = np.arange(W)
    delete = set()
    new = {}
    for i, grp in fixes.groupby("interface"):
        i = int(i)
        if grp.x.isna().any():
            delete.add(i)
            continue
        g = grp.sort_values("x")
        x, y = g.x.to_numpy(float), g.y.to_numpy(float)
        y = np.where(y <= 0, -1.0, np.where(y >= H, float(H), y))
        tol = 0.01 * W                                                       # points this close to an
        lo_x = 0 if x[0] <= tol else x[0]                                    # image edge extend to it
        hi_x = W - 1 if x[-1] >= W - 1 - tol else x[-1]
        if i < len(B):
            span = (cols >= lo_x) & (cols <= hi_x)
            B[i] = np.where(span, np.interp(cols, x, y), B[i])
        else:
            new[i] = np.interp(cols, x, y)                                   # flat beyond the end points
    out = [b for j, b in enumerate(B) if j not in delete] + [new[i] for i in sorted(new)]
    if not out:
        return np.zeros((0, W))
    out = np.array(out)
    key = [np.mean(np.clip(b, 0, H)) for b in out]
    return out[np.argsort(key)]
