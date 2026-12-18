"""
Prompt fill: segment the fibres the existing labels miss with SAM 2 point/box prompts, no automatic mask
generator. A conventional binarization and instance labelling only decide *where* to prompt; SAM 2
makes every mask.

1. Fibre size (median area / diameter) from the existing labels.
2. Local threshold map (:func:`local_threshold_map`): per block halfway between the labelled fibres and
   the resin around them, so vignetting / stained resin do not shift the binarization.
3. Candidates (:func:`prompt_instances`): unlabelled bright pixels, cracks bridged, split into
   fibre-sized pieces by a watershed on the distance transform (seeds ~one fibre radius apart).
4. One prompt per piece: its box plus a positive point at its centre; the neighbouring pieces and the
   existing fibres around (not closer than 0.6 D: possibly the same, cut-short fibre) are negative points.
   SAM 2 runs only on 512 px windows that contain candidates, mirror-padded at the image border.
5. A mask is kept as a new fibre (size, brightness, convex, round unless at the border, little overlap)
   or, if it lies on one existing fibre cut short by a scratch, extends it (strict union check).

    stats = fibre_stats(labels)
    labels, added, info = prompt_fill(image, labels, predictor, stats=stats)
"""

import numpy as np
from scipy import ndimage as ndi

from .labelmap_tools import shape_metrics


def fibre_stats(label_map):
    """Median area and equivalent diameter of the labelled fibres (instances not touching the border)."""
    H, W = label_map.shape
    areas = []
    for lid, sl in enumerate(ndi.find_objects(label_map), start=1):
        if sl is None or sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W:
            continue
        areas.append(int((label_map[sl] == lid).sum()))
    a = float(np.median(areas)) if areas else 10000.0
    return {"area": a, "diameter": 2.0 * np.sqrt(a / np.pi), "n": len(areas)}


def local_threshold_map(gray, label_map, block=256, fallback=None, dilate=5):
    """
    Brightness threshold per pixel, learned from the existing labels: per *block* x *block* tile (with
    its 8 neighbours) the midpoint between the median grey value of the labelled fibres and of the resin
    (unlabelled pixels more than *dilate* px from a label, darker than that fibre median), bilinearly
    interpolated. Tiles without enough samples get *fallback* (default: Otsu of the image).
    """
    import cv2

    H, W = gray.shape
    fib = label_map > 0
    resin = ~ndi.binary_dilation(fib, iterations=dilate)
    if fallback is None:
        from skimage.filters import threshold_otsu
        fallback = float(threshold_otsu(gray))
    ny, nx = int(np.ceil(H / block)), int(np.ceil(W / block))
    t = np.full((ny, nx), np.nan, np.float32)
    for i in range(ny):
        for j in range(nx):
            sl = np.s_[max((i - 1) * block, 0):(i + 2) * block, max((j - 1) * block, 0):(j + 2) * block]
            g, f, r = gray[sl], fib[sl], resin[sl]
            if f.sum() < 500 or r.sum() < 500:
                continue
            fm = float(np.median(g[f]))
            rv = g[r & (g < fm)]
            if rv.size < 500:
                continue
            t[i, j] = 0.5 * (fm + float(np.median(rv)))
    t[np.isnan(t)] = fallback
    return cv2.resize(t, (W, H), interpolation=cv2.INTER_LINEAR)


def residual_regions(gray, label_map, threshold, min_area, dilate=3, open_px=3, close_px=3):
    """
    Bright pixels (*threshold*: scalar or per-pixel map) not covered by the (slightly dilated) labels;
    dark cracks inside a fibre are bridged (closing by *close_px*, holes filled, only within the
    residual), regions >= *min_area* px. Returns a boolean mask.
    """
    covered = ndi.binary_dilation(label_map > 0, iterations=dilate)
    res = (gray > threshold) & ~covered
    if close_px:                                    # only within the residual: never bridges to labelled fibres
        res = ndi.binary_fill_holes(ndi.binary_closing(res, iterations=close_px)) & ~covered
    if open_px:
        res = ndi.binary_opening(res, structure=np.ones((3, 3), bool), iterations=open_px)
    comp, n = ndi.label(res)
    if n:
        areas = ndi.sum(np.ones_like(comp), comp, index=np.arange(1, n + 1))
        res = np.isin(comp, 1 + np.flatnonzero(areas >= min_area))
    return res


def prompt_instances(residual, radius, min_area):
    """
    Split a residual mask into fibre-sized pieces: watershed on the distance transform, seeds = its peaks
    at least ~0.7 *radius* apart and >= 0.3 *radius* deep. Returns (instance label map, list of dicts with
    ``box`` [x0, y0, x1, y1], ``point`` (x, y) = deepest pixel, ``area``) for pieces >= *min_area* px.
    """
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    dist = ndi.distance_transform_edt(residual)
    comp, _ = ndi.label(residual)
    pk = peak_local_max(dist, min_distance=max(int(0.7 * radius), 3), threshold_abs=0.3 * radius,
                        labels=comp, exclude_border=False)
    markers = np.zeros(residual.shape, np.int32)
    markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    # components without a deep enough peak (border slivers, small pieces) get their deepest pixel
    for c in np.setdiff1d(np.unique(comp[comp > 0]), np.unique(comp[markers > 0])):
        y, x = ndi.maximum_position(dist, comp, c)
        markers[int(y), int(x)] = markers.max() + 1
    inst = watershed(-dist, markers, mask=residual)
    out = []
    for lid, sl in enumerate(ndi.find_objects(inst), start=1):
        if sl is None:
            continue
        m = inst[sl] == lid
        if m.sum() < min_area:
            inst[sl][m] = 0
            continue
        d = np.where(m, dist[sl], 0)
        y, x = np.unravel_index(np.argmax(d), d.shape)
        out.append({"id": lid, "box": [sl[1].start, sl[0].start, sl[1].stop, sl[0].stop],
                    "point": (int(x + sl[1].start), int(y + sl[0].start)), "area": int(m.sum())})
    return inst, out


def _solidity(seg):
    import cv2

    pts = cv2.findNonZero(np.pad(seg, 1).astype(np.uint8))
    if pts is None:
        return 0.0
    ha = cv2.contourArea(cv2.convexHull(pts))
    return float(seg.sum()) / ha if ha > 0 else 0.0


def _fibre_shape_ok(seg, border, min_solidity, min_circularity, min_axis_ratio):
    if _solidity(seg) < min_solidity:
        return False
    if border:                                      # cut by the image border: convex is enough
        return True
    circ, ar = shape_metrics(seg)
    return circ >= min_circularity and ar >= min_axis_ratio


def _accept(m, wy0, wx0, window, lab, gray, thr, A, min_area, max_area, border_min_area, min_bright_fraction,
            min_solidity, min_circularity, min_axis_ratio, max_overlap, border_margin, close_px,
            extend=True, min_extend=0.05, dominant=0.8, ext_max_area=1.3, ext_min_solidity=0.93,
            ext_min_circularity=0.75, ext_min_axis_ratio=0.75):
    """
    Clip a window mask to the image and check it. Returns a reject reason (str) or a dict:

    * ``add``: a new fibre (at most *max_overlap* of the mask already labelled),
    * ``extend``: the mask lies mostly on one existing fibre (>= *dominant* of its labelled pixels) whose
      label is too small, e.g. cut short by a scratch: if the union of both is a fibre (size, shape) and
      adds >= *min_extend* x the fibre area, the existing fibre grows into the unlabelled mask pixels.
      The union is checked as strictly as a split-fibre join (``ext_*``): growing a fibre into a
      neighbouring one must not pass.
    """
    H, W = lab.shape
    iy0, iy1, ix0, ix1 = max(wy0, 0), min(wy0 + window, H), max(wx0, 0), min(wx0 + window, W)
    sub = m[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0]
    if close_px:                                    # cracks across a fibre: close notches, fill holes
        sub = ndi.binary_closing(np.pad(sub, close_px), iterations=close_px)[close_px:-close_px, close_px:-close_px]
        sub = ndi.binary_fill_holes(sub)
    ys, xs = np.nonzero(sub)
    if ys.size == 0:
        return "size"
    y0, y1, x0, x1 = iy0 + ys.min(), iy0 + ys.max() + 1, ix0 + xs.min(), ix0 + xs.max() + 1
    seg = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    area = int(seg.sum())
    border = y0 < border_margin or x0 < border_margin or y1 > H - border_margin or x1 > W - border_margin
    lo = border_min_area if border else min_area * A
    if area > max_area * A or area < lo:
        return "size"
    t = thr[y0:y1, x0:x1][seg] if np.ndim(thr) == 2 else thr
    if float((gray[y0:y1, x0:x1][seg] > t).mean()) < min_bright_fraction:
        return "dark"
    L = lab[y0:y1, x0:x1]
    taken = L[seg]
    if (taken > 0).mean() <= max_overlap:
        if not _fibre_shape_ok(seg, border, min_solidity, min_circularity, min_axis_ratio):
            return "shape"
        write = seg & (L == 0)
        if write.sum() < lo:
            return "size"
        return {"action": "add", "box": (y0, y1, x0, x1), "write": write}
    if not extend:
        return "overlap"
    ids, cnt = np.unique(taken[taken > 0], return_counts=True)
    lid = int(ids[np.argmax(cnt)])
    if cnt.max() < dominant * cnt.sum():            # covers several fibres: not one cut-short fibre
        return "overlap"
    write = seg & (L == 0)
    if write.sum() < min_extend * A:
        return "overlap"                            # nothing worth adding: the fibre is already complete
    # union of the existing fibre and the new pixels, in a box covering both
    sl = ndi.find_objects((lab[max(y0 - 2 * (y1 - y0), 0):y1 + 2 * (y1 - y0), max(x0 - 2 * (x1 - x0), 0):x1 + 2 * (x1 - x0)] == lid).astype(np.uint8))
    oy, ox = max(y0 - 2 * (y1 - y0), 0), max(x0 - 2 * (x1 - x0), 0)
    if not sl or sl[0] is None:
        return "overlap"
    uy0, uy1 = min(y0, oy + sl[0][0].start), max(y1, oy + sl[0][0].stop)
    ux0, ux1 = min(x0, ox + sl[0][1].start), max(x1, ox + sl[0][1].stop)
    union = lab[uy0:uy1, ux0:ux1] == lid
    union[y0 - uy0:y1 - uy0, x0 - ux0:x1 - ux0] |= write
    if union.sum() > ext_max_area * A:
        return "size"
    uborder = uy0 < border_margin or ux0 < border_margin or uy1 > H - border_margin or ux1 > W - border_margin
    if not _fibre_shape_ok(union, uborder, ext_min_solidity, ext_min_circularity, ext_min_axis_ratio):
        return "shape"
    return {"action": "extend", "lid": lid, "box": (y0, y1, x0, x1), "write": write}


def prompt_fill(image, label_map, predictor, bright_threshold=None, stats=None, window=512, min_region=0.15,
                min_area=0.55, max_area=1.6, border_min_area=300, min_score=0.5, min_bright_fraction=0.5,
                min_solidity=0.9, min_circularity=0.7, min_axis_ratio=0.6, max_overlap=0.2, neg_radius=1.5,
                border_margin=3, close_px=3, extend=True, box_pad=0.1, threshold_block=256):
    """
    One prompt-fill round (see module doc). Sizes are relative to the median fibre area of *stats*
    (:func:`fibre_stats`): candidate pieces >= *min_region*, masks between *min_area* and *max_area*
    (border masks >= *border_min_area* px). *bright_threshold*: scalar, per-pixel map, or None for the
    local map learned from the labels (:func:`local_threshold_map`). *predictor* is a
    ``SAM2ImagePredictor``; one box + point prompt per candidate piece (box padded by *box_pad* x D), all
    three SAM masks tried (best score first). With *extend*, a mask lying on one existing fibre that is
    too small (cut by a scratch) grows that fibre instead of being dropped (see :func:`_accept`).

    Returns (label_map, added ids, info dict with counts, extended ids, prompts and the threshold map).
    """
    H, W = label_map.shape
    lab = label_map.copy()
    stats = stats or fibre_stats(lab)
    A, D = stats["area"], stats["diameter"]
    gray = (image.mean(axis=-1) if image.ndim == 3 else image).astype(np.float32)
    rgb = image if image.ndim == 3 else np.stack([image] * 3, -1)
    if bright_threshold is None or np.ndim(bright_threshold) == 0:
        thr = local_threshold_map(gray, lab, threshold_block, fallback=bright_threshold)
    else:
        thr = bright_threshold

    res = residual_regions(gray, lab, thr, min_region * A, close_px=close_px)
    _, cands = prompt_instances(res, D / 2, min_region * A)

    # windows of size `window` on a grid with step window/2; a candidate goes to the window whose central
    # half contains its point, so it lies completely inside (fibres < window/4 in radius)
    step = window // 2
    half = window                                   # pad by a full window: windows near the end stay complete
    padded = np.pad(rgb, ((half, half), (half, half), (0, 0)), mode="symmetric")
    with np.errstate(invalid="ignore"):          # ids without pixels (joined away) give NaN, dropped below
        centres = ndi.center_of_mass(np.ones_like(lab), lab, index=np.arange(1, lab.max() + 1)) if lab.max() else []
    centres = np.array([c for c in centres if not np.isnan(c[0])]).reshape(-1, 2)        # (y, x)
    groups = {}
    for c in cands:
        groups.setdefault((c["point"][1] // step, c["point"][0] // step), []).append(c)

    nxt = int(lab.max()) + 1
    added, extended, prompts = [], [], []
    rejected = {"score": 0, "size": 0, "dark": 0, "shape": 0, "overlap": 0}
    allpts = np.array([c["point"] for c in cands]).reshape(-1, 2)                         # (x, y)
    for (gy, gx), group in groups.items():
        wy0, wx0 = gy * step - step // 2, gx * step - step // 2                           # window top-left
        crop = padded[wy0 + half:wy0 + half + window, wx0 + half:wx0 + half + window]
        predictor.set_image(np.ascontiguousarray(crop))
        for c in group:
            px, py = c["point"]
            neg = [(int(x), int(y)) for x, y in allpts
                   if (x, y) != (px, py) and (x - px) ** 2 + (y - py) ** 2 < (neg_radius * D) ** 2]
            neg += [(int(x), int(y)) for y, x in centres
                    if (0.6 * D) ** 2 <= (x - px) ** 2 + (y - py) ** 2 < (neg_radius * D) ** 2]
            off = np.array([wx0, wy0], dtype=np.float32)
            coords = np.array([(px, py)] + neg, dtype=np.float32) - off
            plabels = np.array([1] + [0] * len(neg), dtype=np.int32)
            pad = box_pad * D
            x0, y0, x1, y1 = c["box"]
            box = np.array([x0 - pad, y0 - pad, x1 + pad, y1 + pad], dtype=np.float32) - np.r_[off, off]
            box = np.clip(box, 0, window - 1)
            masks, scores, _ = predictor.predict(point_coords=coords, point_labels=plabels, box=box,
                                                 multimask_output=True)
            prompts.append((px, py))
            reason = "score"
            for j in np.argsort(-scores):                # best score first, first mask that passes wins
                if scores[j] < min_score:
                    break
                reason = _accept(masks[j].astype(bool), wy0, wx0, window, lab, gray, thr, A,
                                 min_area, max_area, border_min_area, min_bright_fraction, min_solidity,
                                 min_circularity, min_axis_ratio, max_overlap, border_margin, close_px,
                                 extend=extend)
                if not isinstance(reason, str):
                    y0_, y1_, x0_, x1_ = reason["box"]
                    if reason["action"] == "add":
                        lab[y0_:y1_, x0_:x1_][reason["write"]] = nxt
                        added.append(nxt)
                        nxt += 1
                    else:
                        lab[y0_:y1_, x0_:x1_][reason["write"]] = reason["lid"]
                        extended.append(reason["lid"])
                    break
            if isinstance(reason, str):
                rejected[reason] += 1
        predictor.reset_predictor()
    info = {"candidates": len(cands), "windows": len(groups), "prompts": len(prompts), "rejected": rejected,
            "extended": extended, "prompt_points": prompts, "threshold": thr, "fibre_area": A,
            "fibre_diameter": D}
    return lab, added, info


def fibre_shape_limits(label_map, stats=None, q=1.0):
    """
    Shape limits learned from the labelled fibres: the *q*-th percentile of circularity, axis ratio and
    solidity of the complete fibres (not touching the border, 0.7-1.3 x the median area).
    """
    H, W = label_map.shape
    A = (stats or fibre_stats(label_map))["area"]
    M = []
    for lid, sl in enumerate(ndi.find_objects(label_map), start=1):
        if sl is None or sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W:
            continue
        m = label_map[sl] == lid
        if not 0.7 * A <= m.sum() <= 1.3 * A:
            continue
        M.append((*shape_metrics(m), _solidity(m)))
    if len(M) < 20:
        return {"circularity": 0.75, "axis_ratio": 0.7, "solidity": 0.93}
    c, r, s = np.percentile(np.array(M), q, axis=0)
    return {"circularity": float(c), "axis_ratio": float(r), "solidity": float(min(s, 0.95))}


def sam_join(image, label_map, predictor, stats=None, limits=None, window=512, gap=3, max_part=0.8,
             max_union=1.4, min_contact=0.2, min_cover=0.8, min_score=0.5, neg_radius=1.5, box_pad=0.1,
             border_margin=3):
    """
    Join fibres split into two pieces (scratch) that the geometric join (:func:`merge_split_fibres`)
    missed because the pieces leave a gap / dents: SAM 2 decides with the real outline.

    Candidate pairs touch (at most *gap* px apart) along >= *min_contact* x D, at least one piece is
    smaller than *max_part* x the median fibre area and the union at most *max_union* x it. SAM 2 gets the
    box of both pieces and a positive point in each (existing fibres around as negatives). A mask that
    covers >= *min_cover* of both pieces and has the shape of a real fibre (*limits*:
    :func:`fibre_shape_limits`; border fibres: solidity only) replaces both: the pieces and the
    unlabelled mask pixels get the smaller id.

    Returns (label_map, joins) with joins a list of (kept id, merged id).
    """
    from .fibre_merge import contact_lengths

    H, W = label_map.shape
    lab = label_map.copy()
    stats = stats or fibre_stats(lab)
    limits = limits or fibre_shape_limits(lab, stats)
    A, D = stats["area"], stats["diameter"]
    rgb = image if image.ndim == 3 else np.stack([image] * 3, -1)
    objs = ndi.find_objects(lab)
    area = {i + 1: int((lab[s] == i + 1).sum()) for i, s in enumerate(objs) if s is not None}
    cands = []
    for (a, b), n in contact_lengths(lab, gap).items():
        if min(area[a], area[b]) > max_part * A or area[a] + area[b] > max_union * A or n < min_contact * D:
            continue
        cands.append((n, a, b))
    if not cands:
        return lab, []
    half = window
    padded = np.pad(rgb, ((half, half), (half, half), (0, 0)), mode="symmetric")
    with np.errstate(invalid="ignore"):          # ids without pixels give NaN, skipped below
        centres = ndi.center_of_mass(np.ones_like(lab), lab, index=np.arange(1, lab.max() + 1))
    joins, used = [], set()
    for n, a, b in sorted(cands, reverse=True):
        if a in used or b in used:
            continue
        sa, sb = objs[a - 1], objs[b - 1]
        y0, y1 = min(sa[0].start, sb[0].start), max(sa[0].stop, sb[0].stop)
        x0, x1 = min(sa[1].start, sb[1].start), max(sa[1].stop, sb[1].stop)
        wy0, wx0 = (y0 + y1) // 2 - window // 2, (x0 + x1) // 2 - window // 2
        crop = padded[wy0 + half:wy0 + half + window, wx0 + half:wx0 + half + window]
        predictor.set_image(np.ascontiguousarray(crop))
        pos = []
        for lid in (a, b):                          # deepest pixel of each piece
            sl = objs[lid - 1]
            d = ndi.distance_transform_edt(lab[sl] == lid)
            yy, xx = np.unravel_index(np.argmax(d), d.shape)
            pos.append((xx + sl[1].start, yy + sl[0].start))
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
        neg = [(x, y) for i, (y, x) in enumerate(centres, 1)
               if i not in (a, b) and not np.isnan(y) and (x - cx) ** 2 + (y - cy) ** 2 < (neg_radius * D) ** 2]
        off = np.array([wx0, wy0], dtype=np.float32)
        coords = np.array(pos + neg, dtype=np.float32) - off
        plabels = np.array([1, 1] + [0] * len(neg), dtype=np.int32)
        pad = box_pad * D
        box = np.clip(np.array([x0 - pad, y0 - pad, x1 + pad, y1 + pad], np.float32) - np.r_[off, off], 0, window - 1)
        masks, scores, _ = predictor.predict(point_coords=coords, point_labels=plabels, box=box, multimask_output=True)
        predictor.reset_predictor()
        for j in np.argsort(-scores):
            if scores[j] < min_score:
                break
            m = masks[j].astype(bool)
            iy0, iy1, ix0, ix1 = max(wy0, 0), min(wy0 + window, H), max(wx0, 0), min(wx0 + window, W)
            sub = ndi.binary_fill_holes(m[iy0 - wy0:iy1 - wy0, ix0 - wx0:ix1 - wx0])
            L = lab[iy0:iy1, ix0:ix1]
            if (sub & (L == a)).sum() < min_cover * area[a] or (sub & (L == b)).sum() < min_cover * area[b]:
                continue
            ys, xs = np.nonzero(sub)
            seg = sub[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            if seg.sum() > max_union * A:
                continue
            gy0, gx0 = iy0 + ys.min(), ix0 + xs.min()
            border = gy0 < border_margin or gx0 < border_margin or \
                gy0 + seg.shape[0] > H - border_margin or gx0 + seg.shape[1] > W - border_margin
            if _solidity(seg) < limits["solidity"]:
                continue
            if not border:
                circ, ar = shape_metrics(seg)
                if circ < limits["circularity"] or ar < limits["axis_ratio"]:
                    continue
            keep, drop = min(a, b), max(a, b)
            L[L == drop] = keep
            L[sub & (L == 0)] = keep
            joins.append((keep, drop))
            used.update((a, b))
            break
    return lab, joins
