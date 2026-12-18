"""
SAM 2 masks prompted by pre-evaluated fibre centres (e.g. the LoG detector of :mod:`sam2.addons.fibre_centers`)
instead of the regular point grid of :class:`SAM2AutomaticMaskGenerator`.

One prompt per centre: a positive point on the centre and negative points on its neighbour centres within
``neg_radius * d`` (they keep the mask from spreading into touching fibres, which single points in packed
bundles do). The returned detections have the AMG dict format (``segmentation``, ``area``, ``bbox``,
``predicted_iou``, ``stability_score``, ``point_coords``, ``crop_box``), so the patch-border filter and
:meth:`Sam2Patcher.stitch_sam2_instances` take them unchanged.
"""

from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.utils.amg import calculate_stability_score


def _prompt_component(mask: np.ndarray, x: float, y: float) -> Optional[np.ndarray]:
    """Connected part of *mask* that holds the prompt (x, y), else the part nearest to it; None if empty."""
    n, cc = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    if n == 2:
        return cc == 1
    h, w = mask.shape
    xi, yi = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
    k = cc[yi, xi]
    if k == 0:                                           # prompt off the mask: nearest component
        ys, xs = np.nonzero(cc)
        k = cc[ys, xs][np.argmin((xs - x) ** 2 + (ys - y) ** 2)]
    return cc == k


def center_prompt_masks(predictor: SAM2ImagePredictor, patch: np.ndarray, centers_xy: np.ndarray,
                        d_px: float, neighbours_xy: Optional[np.ndarray] = None, neg_radius: float = 1.6,
                        upscale_to: int = 0, pred_iou_thresh: float = 0.0, stability_score_thresh: float = 0.0,
                        stability_score_offset: float = 1.0, min_mask_region_area: int = 0,
                        max_area_factor: float = 4.0, batch: int = 64) -> List[Dict]:
    """
    SAM 2 masks for one *patch* (H, W[, 3]), one per centre in *centers_xy* (N, 2; x, y in patch pixels).

    *neighbours_xy* (M, 2; patch pixels, may lie outside the patch, default *centers_xy*): centres used as
    negative points within ``neg_radius * d_px`` of each prompt (the prompt itself excluded). *upscale_to*:
    the patch is enlarged to this size (longer side) before SAM 2 (small fibres; 0 = as is), masks come
    back at patch size. Masks are kept as the connected part holding the prompt; dropped if their
    predicted IoU or stability score is below the threshold, if smaller than *min_mask_region_area* or
    larger than ``max_area_factor`` disks of diameter *d_px* (leaked into the matrix).
    Returns AMG-style detection dicts in patch coordinates.
    """
    xy = np.asarray(centers_xy, float).reshape(-1, 2)
    if len(xy) == 0:
        return []
    nb_xy = xy if neighbours_xy is None else np.asarray(neighbours_xy, float).reshape(-1, 2)
    h, w = patch.shape[:2]
    rgb = patch if patch.ndim == 3 else np.dstack([patch] * 3)
    scale = upscale_to / max(h, w) if upscale_to and upscale_to > max(h, w) else 1.0
    if scale > 1.0:
        rgb = cv2.resize(rgb, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
    predictor.set_image(rgb)

    # prompt points: [centre, neighbours...], padded with label -1 (SAM's "not a point")
    tree = cKDTree(nb_xy)
    groups = []
    for c in xy:
        nb = [j for j in tree.query_ball_point(c, neg_radius * d_px) if np.hypot(*(nb_xy[j] - c)) > 0.25 * d_px]
        groups.append(np.vstack([c, nb_xy[nb]]) if nb else c[None])
    k = max(len(g) for g in groups)
    coords = np.zeros((len(xy), k, 2), np.float32)
    labels = -np.ones((len(xy), k), np.int32)
    for i, g in enumerate(groups):
        coords[i, :len(g)] = (g + 0.5) * scale           # pixel index -> continuous coordinates
        labels[i, 0], labels[i, 1:len(g)] = 1, 0

    max_area = max_area_factor * np.pi * d_px ** 2 / 4
    out = []
    for b0 in range(0, len(xy), batch):
        pc = torch.as_tensor(coords[b0:b0 + batch], device=predictor.device)
        pl = torch.as_tensor(labels[b0:b0 + batch], device=predictor.device)
        uc = predictor._transforms.transform_coords(pc, normalize=True, orig_hw=predictor._orig_hw[-1])
        logits, iou, _ = predictor._predict(uc, pl, None, None, multimask_output=False, return_logits=True)
        logits = logits[:, 0].float()
        stab = calculate_stability_score(logits, predictor.mask_threshold, stability_score_offset).cpu().numpy()
        iou = iou[:, 0].float().cpu().numpy()
        masks = (logits > predictor.mask_threshold).cpu().numpy()
        for j in range(len(masks)):
            if iou[j] < pred_iou_thresh or stab[j] < stability_score_thresh:
                continue
            m = masks[j]
            if scale > 1.0:
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            cx, cy = xy[b0 + j]
            m = _prompt_component(m, cx, cy)
            if m is None:
                continue
            area = int(m.sum())
            if area < max(min_mask_region_area, 1) or area > max_area:
                continue
            x0, y0, bw, bh = cv2.boundingRect(m.astype(np.uint8))
            out.append({"segmentation": m, "area": area, "bbox": [x0, y0, bw, bh],
                        "predicted_iou": float(iou[j]), "stability_score": float(stab[j]),
                        "point_coords": [[float(cx), float(cy)]], "crop_box": [0, 0, w, h]})
    predictor.reset_predictor()
    return out


def mask_nms(detections: List[Dict], iou_thresh: float = 0.5) -> List[Dict]:
    """Greedy mask NMS (highest predicted IoU first): drop a mask overlapping a kept one by more than
    *iou_thresh* (two centres on one fibre give the same mask)."""
    order = sorted(range(len(detections)), key=lambda i: -detections[i]["predicted_iou"])
    kept: List[Dict] = []
    for i in order:
        d = detections[i]
        x0, y0, bw, bh = d["bbox"]
        ok = True
        for e in kept:
            ex, ey, ew, eh = e["bbox"]
            if x0 >= ex + ew or ex >= x0 + bw or y0 >= ey + eh or ey >= y0 + bh:
                continue
            inter = np.logical_and(d["segmentation"], e["segmentation"]).sum()
            if inter / (d["area"] + e["area"] - inter) > iou_thresh:
                ok = False
                break
        if ok:
            kept.append(d)
    return kept
