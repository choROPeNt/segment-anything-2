import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import find_objects

from .labelmap_tools import reindex_labelmap


def load_labkit_json(
    json_path: Path | str,
    label_map: dict[str, int] | None = None,
    dtype: type = np.int32,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Read a LabelKit sparse-label JSON and return a dense 2-D label image.

    Coordinates are stored as ``[x, y]`` in the file; the output array uses
    row-major layout ``(row=y, col=x)``.

    Parameters
    ----------
    json_path : Path | str
        Path to the ``.labeling`` / ``.json`` file exported by LabelKit.
    label_map : dict[str, int], optional
        Mapping from JSON label key to output integer value,
        e.g. ``{"g-fiber": 1, "matrix": 2}``.  Keys not present in the
        dict fall back to ``int(key)``.
    dtype : np.dtype
        Integer dtype for the output label image.  Defaults to ``np.int32``.

    Returns
    -------
    out : np.ndarray (H, W)
        Dense label map.  Each pixel holds the mapped integer value.
    data : dict
        Raw parsed JSON payload.
    """
    json_path = Path(json_path)

    with open(json_path, "r", encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)

    interval = data["interval"]
    xmin, ymin = interval["min"]
    xmax, ymax = interval["max"]

    width  = xmax - xmin + 1
    height = ymax - ymin + 1

    out = np.zeros((height, width), dtype=dtype)

    for key, coords in data["labels"].items():
        print(key)
        if not coords:
            continue
        if label_map is not None:
            if key not in label_map:
                continue
            value = label_map[key]
        else:
            try:
                value = int(key)
            except ValueError:
                continue
        xy = np.asarray(coords, dtype=np.int64)  # (N, 2)
        out[xy[:, 1] - ymin, xy[:, 0] - xmin] = value

    return out, data


def read_labelkit_json(json_file, dtype=np.uint16):
    """
    Read a LabelKit-style sparse label JSON and reconstruct a dense 2D label map.

    Labels are assigned purely by instance order:
        first label  -> 1
        second label -> 2
        ...

    Returns
    -------
    label_map : np.ndarray
        Dense 2D label map of shape (H, W)
    meta : dict
        Parsed metadata
    """
    json_file = Path(json_file)

    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    interval = data["interval"]
    mins = interval["min"]
    maxs = interval["max"]
    ndim = interval["n"]

    if ndim != 2:
        raise ValueError(f"Expected 2D data, got n={ndim}")

    width  = maxs[0] - mins[0] + 1  # inclusive max
    height = maxs[1] - mins[1] + 1

    label_map = np.zeros((height, width), dtype=dtype)
    label_name_to_id = {}

    for instance_id, (label_name, coords) in enumerate(data["labels"].items(), start=1):
        label_name_to_id[label_name] = instance_id

        coords = np.asarray(coords, dtype=np.int64)
        if coords.size == 0:
            continue

        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(f"Label {label_name} has invalid coordinate shape: {coords.shape}")

        x = coords[:, 0] - mins[0]  # coordinates are [x, y]
        y = coords[:, 1] - mins[1]

        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        label_map[y[valid], x[valid]] = instance_id

    meta = {
        "interval": interval,
        "pixelSizes": data.get("pixelSizes"),
        "num_labels": len(data.get("labels", {})),
        "shape": label_map.shape,
        "label_name_to_id": label_name_to_id,
    }

    return label_map, meta


def export_labels_to_labelkit(label_map, ids, output_path, meta):
    """
    Export a subset of labels as a LabelKit-style sparse JSON.

    The output can be opened in LabelKit on top of the original image for
    manual correction.  Coordinate system matches the original file exactly
    so re-importing is seamless.

    Parameters
    ----------
    label_map   : np.ndarray (H, W)
    ids         : list of int  — label IDs to export
    output_path : str or Path
    meta        : dict returned by read_labelkit_json  (carries interval / pixelSizes)
    """
    interval = meta["interval"]
    ox, oy   = interval["min"]   # origin offset (pixels → absolute coords)

    labels_dict = {}
    for label_id, sl in enumerate(find_objects(label_map), start=1):
        if label_id not in ids or sl is None:
            continue
        sy, sx = sl
        ys, xs = np.where(label_map[sy, sx] == label_id)
        # shift back to absolute coordinates
        coords = np.stack([xs + sx.start + ox,
                           ys + sy.start + oy], axis=1).tolist()
        labels_dict[str(label_id)] = coords

    payload = {
        "interval"  : interval,
        "pixelSizes": meta.get("pixelSizes"),
        "labels"    : labels_dict,
    }

    output_path = Path(output_path)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f)

    print(f"Exported {len(labels_dict)} labels → {output_path}")


def merge_corrected_labels(label_map, corrected_json, ids_to_replace, meta):
    """
    Replace specific labels in *label_map* with a corrected LabelKit JSON
    and reindex the whole map.

    Workflow
    --------
    1. export_labels_to_labelkit(label_map, bad_ids, 'fix.labeling', meta)
    2. open fix.labeling in LabelKit, correct manually, save
    3. label_map_, id_map = merge_corrected_labels(label_map_, 'fix.labeling',
                                                    bad_ids, meta)

    Parameters
    ----------
    label_map       : np.ndarray (H, W)  — current full label map
    corrected_json  : str or Path        — .labeling file from LabelKit
    ids_to_replace  : list of int        — old IDs to remove before merging
    meta            : dict from read_labelkit_json  (for coordinate origin)

    Returns
    -------
    out    : reindexed label map
    id_map : {new_id -> original_id}
    """
    # 1. zero out the labels being replaced
    base = label_map.copy()
    for i in ids_to_replace:
        base[base == i] = 0

    # 2. read corrected labels — coordinates already in absolute space
    corrected_map, _ = read_labelkit_json(corrected_json,
                                          dtype=label_map.dtype)

    # 3. paste corrected labels above the current max to avoid collisions
    offset  = int(base.max())
    new_ids = np.unique(corrected_map)
    new_ids = new_ids[new_ids > 0]

    # clip corrected map to base shape (labeling may cover same full canvas)
    h, w = base.shape
    corrected_map = corrected_map[:h, :w]

    for nid in new_ids:
        base[corrected_map == nid] = offset + int(nid)

    return reindex_labelmap(base)


def default_labeling_path(h5_path):
    """
    Labkit labeling of a result h5: ``<stem>.tiff.labeling`` (image file name incl. ending + .labeling,
    as :func:`h5_to_labkit` writes it), else the older ``<stem>.labeling``; None if neither exists. If
    both exist and the older one is newer, it is used with a warning (edited after the export).
    """
    h5_path = Path(h5_path)
    new, old = h5_path.with_suffix(".tiff.labeling"), h5_path.with_suffix(".labeling")
    if new.exists() and old.exists() and old.stat().st_mtime > new.stat().st_mtime:
        print(f"  warning: {old.name} is newer than {new.name}, using it")
        return old
    return new if new.exists() else old if old.exists() else None


def h5_to_labkit(h5_path, out_dir=None, image_key="image", labels_key="labels", overwrite=False):
    """
    Export a segmentation result ``.h5`` (e.g. from ``scripts/analyse.py``) for review in Labkit:
    ``<stem>.tiff`` (the image) and ``<stem>.tiff.labeling`` (image file name + ``.labeling``, the name
    Labkit expects next to the image; every instance of the label map, same sparse
    JSON format as :func:`export_labels_to_labelkit`, pixel coordinates).

    Parameters
    ----------
    h5_path : str or Path
    out_dir : folder for both files (default: next to the h5)
    image_key, labels_key : datasets of the image and the instance label map in the h5
    overwrite : rewrite existing files (default: skip them)

    Returns
    -------
    (tiff_path, labeling_path)
    """
    import cv2
    import h5py

    h5_path = Path(h5_path)
    out_dir = h5_path.parent if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tif = out_dir / f"{h5_path.stem}.tiff"
    lab = tif.with_name(tif.name + ".labeling")                 # <image file incl. ending>.labeling

    with h5py.File(h5_path, "r") as hf:
        if overwrite or not tif.exists():
            image = hf[image_key][()]
            if image.ndim == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)       # cv2 writes BGR
            cv2.imwrite(str(tif), image)
            del image
        if overwrite or not lab.exists():
            label_map = hf[labels_key][()]
            H, W = label_map.shape
            meta = {"interval": {"min": [0, 0], "max": [W - 1, H - 1], "n": 2},
                    "pixelSizes": [{"size": 1.0}, {"size": 1.0}]}
            export_labels_to_labelkit(label_map, range(1, int(label_map.max()) + 1), lab, meta)
    return tif, lab


def labkit_to_h5(h5_path, labeling_path=None, labels_key="labels", force=False):
    """
    Merge a corrected Labkit ``.labeling`` back into a segmentation result ``.h5`` (reverse of
    :func:`h5_to_labkit`).

    ``labels`` is replaced by the corrected label map and ``instances`` rebuilt from it with the same
    fields ``scripts/analyse.py`` writes (id, area, bbox [x, y, w, h], segmentation_crop, circularity,
    axis_ratio and, if the h5 has a ``bright_threshold``, mean_intensity / bright_fraction). No filter
    is applied: the corrected labels are taken as they are. The SAM 2 labels are kept once as
    ``labels_sam`` so the correction can be compared or undone. Previews are refreshed.

    Labels keep their id when their name is numeric (as exported); fibres drawn in Labkit under its
    default names ("Label 1", ...) get new ids after the largest one.

    Parameters
    ----------
    h5_path : str or Path
    labeling_path : the corrected file (default: ``<h5 stem>.tiff.labeling`` next to the h5, as
        :func:`h5_to_labkit` writes it; an older ``<h5 stem>.labeling`` is used if that is missing)
    labels_key : dataset of the instance label map in the h5
    force : merge even if the labeling equals the current labels

    Returns
    -------
    str : "merged", "unchanged" or "no labeling"
    """
    import time

    import h5py

    from .h5tools import rewrite_labels
    from .specimen_store import read_labkit_labels

    h5_path = Path(h5_path)
    labeling_path = default_labeling_path(h5_path) if labeling_path is None else Path(labeling_path)
    if labeling_path is None or not labeling_path.exists():
        return "no labeling"

    lab = read_labkit_labels(labeling_path)
    with h5py.File(h5_path, "r") as hf:
        if not force and lab.shape == hf[labels_key].shape and np.array_equal(lab, hf[labels_key][()]):
            return "unchanged"
    rewrite_labels(h5_path, lab, labels_key, backup_key="labels_sam",
                   attrs={"labkit_labeling": str(labeling_path.resolve()),
                          "labkit_merged_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    return "merged"
