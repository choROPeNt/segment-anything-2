
import numpy as np

from dataclasses import dataclass
from typing import List, Tuple, Dict, Set, Any, Sequence



@dataclass
class Sam2Patcher:
    """
    Tiling & stitching helper for SAM2-style instance dicts.

    Parameters
    ----------
    patch_h, patch_w : int
        Patch (tile) height/width in pixels.
    overlap_h, overlap_w : int
        Overlap (stride = patch - overlap). Must satisfy 0 <= overlap < patch.
    pad_mode : {"reflect", "constant"}
        How to pad on the bottom/right if the image is not a multiple of the patch size.
    pad_value : int or float
        Value used for 'constant' padding.
    merge_iou : float
        IoU threshold to merge touching/overlapping instances across tiles.
    """
    patch_h: int
    patch_w: int
    overlap_h: int = 0
    overlap_w: int = 0
    pad_mode: str = "reflect"
    pad_value: float = 0.0
    merge_iou: float = 0.5

    # ----------------------------- public API ---------------------------------
    def tile_numpy(
        self,
        img: np.ndarray
    ) -> Tuple[List[np.ndarray], List[Tuple[int, int]], Tuple[int, ...]]:
        """
        Split an image into overlapping patches. Supports:

        - grayscale: (H, W)
        - RGB:       (H, W, 3)

        Patches at the right/bottom edge automatically fall back to the minimum
        available size (no padding).

        Returns
        -------
        patches : list[np.ndarray]
            List of patches; each has shape:
            - (h_i, w_i) for grayscale
            - (h_i, w_i, 3) for RGB
        offsets : list[tuple[int, int]]
            Top-left (y0, x0) offsets of each patch in original image coordinates.
        canvas_shape : tuple[int, ...]
            Original image shape; useful for stitching later.
        """
        if img.ndim == 2:
            H, W = img.shape
            is_rgb = False
        elif img.ndim == 3 and img.shape[-1] == 3:
            H, W, _ = img.shape
            is_rgb = True
        else:
            raise ValueError("Expected image of shape (H, W) or (H, W, 3)")

        ys = self._positions(H, self.patch_h, self.overlap_h)
        xs = self._positions(W, self.patch_w, self.overlap_w)

        patches: List[np.ndarray] = []
        offsets: List[Tuple[int, int]] = []

        for y0 in ys:
            for x0 in xs:
                y1 = min(y0 + self.patch_h, H)
                x1 = min(x0 + self.patch_w, W)

                if is_rgb:
                    patch = img[y0:y1, x0:x1, :].copy()
                else:
                    patch = img[y0:y1, x0:x1].copy()

                patches.append(patch)
                offsets.append((y0, x0))

        return patches, offsets, img.shape



    def stitch_sam2_instances(
        self,
        padded_shape_hw: Tuple[int, int],
        offsets: Sequence[Tuple[int, int]],
        per_tile_sam2: Sequence[List[Dict[str, Any]]],
        debug: bool = False,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Merge per-tile SAM2 masks into a global instance map.

        Speedups over the naive approach:
        - ``inst_area`` dict: O(1) lookup for existing region sizes, avoids
          ``np.unique(im_sub.ravel())`` per mask.
        - ``inst_bbox`` dict: tracks tight bounding boxes incrementally so the
          final instance-list build only scans each instance's own bbox instead
          of the full canvas (avoids O(N * H * W) ``np.where`` loop).
        - Neighbour-only IoU: each tile only considers IDs placed by the
          already processed tiles that overlap it, avoiding spurious merges
          with distant instances that happen to overlap the bbox. With an
          overlap larger than the stride these are more than the 4 direct
          neighbours (e.g. 512 px patches, overlap 400: up to 4 tiles back).
        """
        H, W = padded_shape_hw
        inst_map = np.zeros((H, W), dtype=np.uint32)
        next_id = 1
        merge_iou = float(self.merge_iou)

        # incremental instance metadata: id → [gy0, gx0, gy1, gx1, area_written]
        inst_area: Dict[int, int] = {}          # id → pixel count in inst_map
        inst_bbox: Dict[int, List[int]] = {}    # id → [gy0, gx0, gy1, gx1]

        # tile (y0, x0) → its extent [y0, x0, y1, x1] and the instance IDs it placed
        tile_ext: Dict[Tuple[int, int], Tuple[int, int, int, int]] = {}
        tile_ids: Dict[Tuple[int, int], Set[int]] = {}

        for (tile_y0, tile_x0), detections in zip(offsets, per_tile_sam2):
            if not detections:
                continue

            th, tw = np.asarray(detections[0]["segmentation"]).shape[:2]
            ty1, tx1 = tile_y0 + th, tile_x0 + tw
            tile_key = (tile_y0, tile_x0)

            # IDs written by the already processed tiles that overlap this one
            neighbour_ids: Set[int] = set()
            for nk, (ny0, nx0, ny1, nx1) in tile_ext.items():
                if ny0 < ty1 and tile_y0 < ny1 and nx0 < tx1 and tile_x0 < nx1:
                    neighbour_ids.update(tile_ids[nk])

            tile_ext[tile_key] = (tile_y0, tile_x0, ty1, tx1)
            tile_ids.setdefault(tile_key, set())

            for d in detections:
                m = np.asarray(d["segmentation"], dtype=bool, order="C")
                if not m.any():
                    continue

                bx, by, bw, bh = d.get("bbox", [0, 0, m.shape[1], m.shape[0]])
                if bw <= 0 or bh <= 0:
                    ys_m = np.flatnonzero(m.any(axis=1))
                    if ys_m.size == 0:
                        continue
                    xs_m = np.flatnonzero(m.any(axis=0))
                    by, bx = int(ys_m[0]), int(xs_m[0])
                    bh = int(ys_m[-1] - ys_m[0] + 1)
                    bw = int(xs_m[-1] - xs_m[0] + 1)

                by0, bx0 = int(by), int(bx)
                by1, bx1 = by0 + int(bh), bx0 + int(bw)

                gy0 = max(tile_y0 + by0, 0); gx0 = max(tile_x0 + bx0, 0)
                gy1 = min(tile_y0 + by1, H); gx1 = min(tile_x0 + bx1, W)

                if gy0 >= gy1 or gx0 >= gx1:
                    continue

                m_sub = m[by0:by1, bx0:bx1]
                if not m_sub.any():
                    continue

                area_m = int(m_sub.sum())
                im_sub = inst_map[gy0:gy1, gx0:gx1]

                # tiny masks: skip IoU, just assign new id
                if area_m < 8:
                    tgt = next_id; next_id += 1
                    write = m_sub & (im_sub == 0)
                    if write.any():
                        n = int(write.sum())
                        im_sub[write] = np.uint32(tgt)
                        inst_area[tgt] = n
                        inst_bbox[tgt] = [gy0, gx0, gy1, gx1]
                        tile_ids[tile_key].add(tgt)
                    continue

                # ---- IoU against neighbour instances only ----
                labels_inter = im_sub[m_sub].ravel()
                best_iou = 0.0
                tgt = None

                if labels_inter.size:
                    u_inter, inter_counts = np.unique(labels_inter, return_counts=True)
                    nz = u_inter != 0
                    if nz.any():
                        oids = u_inter[nz]
                        cnts = inter_counts[nz].astype(np.float32)
                        # restrict to neighbours (or same tile if merging within tile)
                        valid = np.fromiter(
                            (int(o) in neighbour_ids or int(o) in tile_ids[tile_key]
                             for o in oids),
                            dtype=bool, count=len(oids)
                        )
                        if valid.any():
                            oids = oids[valid]; cnts = cnts[valid]
                            reg_areas = np.fromiter(
                                (inst_area.get(int(o), 1) for o in oids),
                                dtype=np.float32, count=len(oids)
                            )
                            denom = area_m + reg_areas - cnts
                            denom[denom == 0.0] = 1.0
                            ious = cnts / denom
                            j = int(ious.argmax())
                            best_iou = float(ious[j])
                            tgt = int(oids[j])

                if tgt is None or best_iou < merge_iou:
                    tgt = next_id; next_id += 1

                write = m_sub & (im_sub == 0)
                if write.any():
                    n = int(write.sum())
                    im_sub[write] = np.uint32(tgt)
                    if tgt in inst_bbox:
                        bb = inst_bbox[tgt]
                        bb[0] = min(bb[0], gy0); bb[1] = min(bb[1], gx0)
                        bb[2] = max(bb[2], gy1); bb[3] = max(bb[3], gx1)
                        inst_area[tgt] += n
                    else:
                        inst_bbox[tgt] = [gy0, gx0, gy1, gx1]
                        inst_area[tgt] = n
                    tile_ids[tile_key].add(tgt)

        if debug:
            print(f"[stitch] instances={len(inst_bbox)}, unique_ids={int(inst_map.max())}")

        # ---- Build instance list using tracked bboxes (avoids O(N*H*W) scan) ----
        instances: List[Dict[str, Any]] = []
        for oid, (gy0, gx0, gy1, gx1) in inst_bbox.items():
            crop = inst_map[gy0:gy1, gx0:gx1] == oid
            ys_c, xs_c = np.where(crop)
            if ys_c.size == 0:
                continue
            # tight bbox within the tracked window
            rgy0 = gy0 + int(ys_c.min()); rgx0 = gx0 + int(xs_c.min())
            rgy1 = gy0 + int(ys_c.max()) + 1; rgx1 = gx0 + int(xs_c.max()) + 1
            seg_crop = (inst_map[rgy0:rgy1, rgx0:rgx1] == oid)
            instances.append({
                "id": int(oid),
                "area": int(ys_c.size),
                "segmentation_crop": seg_crop,
                "bbox": [rgx0, rgy0, rgx1 - rgx0, rgy1 - rgy0],
            })

        return inst_map, instances

    # --------------------------- private helpers ------------------------------

    @staticmethod
    def _positions(full: int, win: int, overlap: int) -> List[int]:
        if not (0 <= overlap < win):
            raise ValueError("0 <= overlap < win required")
        if full <= win:
            return [0]
        stride = win - overlap
        pos = [0]
        x = 0
        while True:
            x += stride
            if x + win >= full:
                last = max(0, full - win)
                if last != pos[-1]:
                    pos.append(last)
                break
            pos.append(x)
        return pos

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        inter = np.logical_and(a, b).sum()
        if inter == 0:
            return 0.0
        union = np.logical_or(a, b).sum()
        return float(inter) / float(union)

    @staticmethod
    def _bbox2d(mask_bool: np.ndarray) -> Tuple[List[int], List[int]]:
        ys, xs = np.where(mask_bool)
        if ys.size == 0:
            return [0, 0, 0, 0], [0, 0, 0, 0]
        y0, x0 = int(ys.min()), int(xs.min())
        y1, x1 = int(ys.max()) + 1, int(xs.max()) + 1
        w, h = x1 - x0, y1 - y0
        return [x0, y0, w, h], [x0, y0, x1, y1]

    def _instances_from_maps(self, inst_map: np.ndarray, conf_map: np.ndarray) -> List[Dict[str, Any]]:
        """Build SAM2-style dicts for each global instance id (>0)."""
        instances: List[Dict[str, Any]] = []
        ids = np.unique(inst_map)
        ids = ids[ids > 0]
        for iid in ids:
            seg = (inst_map == iid)
            area = int(seg.sum())
            if area == 0:
                continue
            bbox, crop_box = self._bbox2d(seg)
            scores = conf_map[seg]
            predicted_iou = float(scores.mean()) if scores.size else 0.0
            instances.append({
                "segmentation": seg,          # (H,W) bool, global coords
                "area": area,
                "bbox": bbox,                 # [x, y, w, h], global coords
                "predicted_iou": predicted_iou,
                "point_coords": [],           # optional: fill if prompts used
                "stability_score": None,      # optional: fill if computed
                "crop_box": crop_box,         # [x0, y0, x1, y1], global coords
            })
        return instances

def drop_border_detections(detections, offset, patch_shape_hw, image_shape_hw, margin=2):
    """
    Drop detections that touch a patch edge lying inside the image.

    A mask touching such an edge is a cut-off part of an object that continues in the neighbouring
    patch. With an overlap larger than the largest object, every object lies completely inside at
    least one patch, so only complete masks reach the stitching. Edges on the image border are kept
    (objects cut by the image itself have no other patch).

    *offset* is the patch's top-left (y0, x0) in the image, *margin* the distance in px from the
    edge that counts as touching. ``bbox`` of each detection is [x, y, w, h] in patch coordinates.
    """
    y0, x0 = offset
    ph, pw = patch_shape_hw
    H, W = image_shape_hw
    top, left = y0 > 0, x0 > 0                     # edge is inside the image
    bottom, right = y0 + ph < H, x0 + pw < W
    kept = []
    for d in detections:
        bx, by, bw, bh = d["bbox"]
        if ((top and by < margin) or (left and bx < margin)
                or (bottom and by + bh > ph - margin) or (right and bx + bw > pw - margin)):
            continue
        kept.append(d)
    return kept


def downscale_detection(det, shape_hw, scale):
    """
    Bring one SAM 2 mask-generator detection from an upscaled patch back to patch size.

    *scale* is the factor the patch was enlarged by; masks are area-resampled and thresholded at 0.5,
    ``area`` / ``bbox`` are recomputed, ``point_coords`` / ``crop_box`` are divided by *scale*.
    Returns None if nothing of the mask survives the downscaling.
    """
    import cv2

    h, w = shape_hw
    seg = cv2.resize(np.asarray(det["segmentation"], dtype=np.float32), (w, h),
                     interpolation=cv2.INTER_AREA) >= 0.5
    ys, xs = np.nonzero(seg)
    if ys.size == 0:
        return None
    out = dict(det)
    out["segmentation"] = seg
    out["area"] = int(ys.size)
    out["bbox"] = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    if det.get("point_coords") is not None:
        out["point_coords"] = (np.asarray(det["point_coords"], dtype=float) / scale).tolist()
    if det.get("crop_box") is not None:
        out["crop_box"] = [int(round(v / scale)) for v in det["crop_box"]]
    return out


def generate_upscaled(mask_generator, patch, target=1024):
    """
    Run a :class:`SAM2AutomaticMaskGenerator` on *patch* enlarged to *target* px (longer side) and
    return the detections at the original patch size.

    Useful for low-magnification images: small objects get the size SAM 2 works best at
    (e.g. 256 px patches → 1024, factor 4).  ``target <= 0`` or a patch already that large: no rescaling.
    """
    import cv2

    h, w = patch.shape[:2]
    scale = target / max(h, w) if target and target > 0 else 1.0
    if scale <= 1.0:
        return mask_generator.generate(patch)

    up = cv2.resize(patch, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
    dets = mask_generator.generate(up)
    out = [downscale_detection(d, (h, w), scale) for d in dets]
    return [d for d in out if d is not None]
