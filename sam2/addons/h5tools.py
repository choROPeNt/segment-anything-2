import os
from pathlib import Path

import h5py 
import numpy as np
from PIL import Image

from .labelmap_tools import apply_mask_to_labelmap, iter_sam_masks, get_segmentation


def delete_h5_if_exists(h5_path: str) -> None:
    if os.path.exists(h5_path):
        try:
            os.remove(h5_path)
            print(f"Deleted existing HDF5: {h5_path}")
        except PermissionError as e:
            raise RuntimeError(f"Cannot delete {h5_path} (file may be open elsewhere): {e}")
    else:
        print(f"No existing HDF5 at {h5_path} — nothing to delete.")

def _write_h5_item(parent: h5py.Group, key: str, value) -> None:
    """Recursively write a value into an h5py group under the given key.

    - list of dicts → group of zero-padded sub-groups (keyed by "id" if present)
    - dict          → nested group
    - array/scalar  → dataset (gzip-compressed when ndim >= 2)
    """
    if isinstance(value, list) and value and isinstance(value[0], dict):
        grp = parent.create_group(key)
        for i, record in enumerate(value):
            sub_key = str(record.get("id", i + 1)).zfill(4)
            g = grp.create_group(sub_key)
            for k, v in record.items():
                _write_h5_item(g, k, v)
    elif isinstance(value, dict):
        grp = parent.create_group(key)
        for k, v in value.items():
            _write_h5_item(grp, k, v)
    else:
        arr = np.asarray(value)
        if arr.ndim >= 2:
            parent.create_dataset(key, data=arr, compression="gzip", compression_opts=4)
        else:
            parent.create_dataset(key, data=arr)


def write_h5(path: str, dict_out: dict, overwrite: bool = True):
    """
    Write any dict to an HDF5 file.

    - numpy arrays / scalars → datasets (gzip-compressed when ndim >= 2)
    - list of dicts → group of indexed sub-groups (keyed by zero-padded "id"
      field if present, otherwise by position)
    - nested dicts → nested groups

    Parameters
    ----------
    path : str
        Output HDF5 file path.
    dict_out : dict
        Data to write.
    overwrite : bool
        If True, overwrites existing file.
    """
    if overwrite and os.path.exists(path):
        os.remove(path)

    with h5py.File(path, "w") as h5f:
        for key, value in dict_out.items():
            _write_h5_item(h5f, key, value)

    keys = sorted(dict_out)
    print(f"✅ Saved: {path}")
    for i, k in enumerate(keys):
        prefix = "  └─" if i == len(keys) - 1 else "  ├─"
        v = dict_out[k]
        if isinstance(v, np.ndarray):
            info = str(v.shape)
        elif isinstance(v, list):
            info = f"{len(v)} items"
        else:
            arr = np.asarray(v)
            info = str(arr.shape) if arr.ndim > 0 else repr(v)
        print(f"{prefix} {k:<20}: {info}")


def _h5_scalar_or_array(v):
    arr = np.asarray(v)
    return arr.item() if arr.ndim == 0 else arr


def _load_h5_item(item):
    """Recursively load an h5py Dataset or Group into Python/numpy types.

    Groups whose children are all sub-groups are returned as a list of dicts
    (attrs take priority over same-named datasets within each sub-group).
    All other groups are returned as nested dicts.
    """
    if isinstance(item, h5py.Dataset):
        arr = np.array(item)
        return arr.item() if arr.ndim == 0 else arr

    children = list(item.keys())
    if children and all(isinstance(item[k], h5py.Group) for k in children):
        records = []
        for k in sorted(children):
            g = item[k]
            rec = {a: _h5_scalar_or_array(v) for a, v in g.attrs.items()}
            for ds in g:
                if ds not in rec:
                    rec[ds] = _load_h5_item(g[ds])
            records.append(rec)
        return records

    result = {a: _h5_scalar_or_array(v) for a, v in item.attrs.items()}
    for k in children:
        if k not in result:
            result[k] = _load_h5_item(item[k])
    return result


def read_h5(path: str) -> dict:
    """
    Generically read all datasets and groups from an HDF5 file.

    - Datasets → numpy arrays (0-d arrays unwrapped to Python scalars).
    - Groups whose children are all sub-groups → list of dicts (attrs take
      priority over same-named datasets within each record).
    - Other groups → nested dicts.
    - "label_map" is aliased to "labels" for backward compatibility.

    Returns
    -------
    dict
        Keys mirror the HDF5 root structure.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"HDF5 file not found: {path}")

    _ALIASES = {"label_map": "labels"}

    out = {}
    with h5py.File(path, "r") as h5f:
        for key in h5f:
            key = str(key)
            out[_ALIASES.get(key, key)] = _load_h5_item(h5f[key])

    keys = sorted(out)
    print(f"📂 Loaded: {path}")
    for i, k in enumerate(keys):
        prefix = "  └─" if i == len(keys) - 1 else "  ├─"
        v = out[k]
        if isinstance(v, np.ndarray):
            info = str(v.shape)
        elif isinstance(v, list):
            info = f"{len(v)} items"
        else:
            info = repr(v)
        print(f"{prefix} {k:<20}: {info}")

    return out

PREVIEW_KEYS = ("image", "labels", "label_map", "mask")


def add_previews(h5_path, factor=2, keys=PREVIEW_KEYS):
    """
    Write downscaled ``<key>_preview`` datasets for viewing large images in H5Web (VS Code): its heatmap /
    RGB view draws one WebGL texture, limited to ~16384 px per side.

    * image (H, W, 3) or (H, W): area-averaged, uint8, marked as HDF5 image (``CLASS = IMAGE``,
      ``IMAGE_SUBCLASS = IMAGE_TRUECOLOR`` for RGB) so H5Web offers the RGB view
    * labels / label_map / mask: every *factor*-th pixel (nearest) — instance ids stay valid

    Existing previews are replaced; datasets that are missing or not 2-D/3-D images are skipped.
    Returns the names of the written datasets.
    """
    import cv2

    written = []
    with h5py.File(h5_path, "a") as hf:
        for key in keys:
            if key not in hf or not isinstance(hf[key], h5py.Dataset) or hf[key].ndim not in (2, 3):
                continue
            src = hf[key]
            if key == "image":
                img = src[()]
                h, w = img.shape[:2]
                prev = cv2.resize(img, (max(w // factor, 1), max(h // factor, 1)), interpolation=cv2.INTER_AREA)
            else:                                   # same size as the image preview (floor)
                h, w = src.shape[:2]
                prev = src[: (h // factor) * factor: factor, : (w // factor) * factor: factor]
            name = f"{key}_preview"
            if name in hf:
                del hf[name]
            ds = hf.create_dataset(name, data=prev, compression="gzip", compression_opts=4)
            ds.attrs["preview_of"] = key
            ds.attrs["preview_factor"] = factor
            if key == "image":
                ds.attrs["CLASS"] = np.bytes_("IMAGE")
                ds.attrs["IMAGE_VERSION"] = np.bytes_("1.2")
                if prev.ndim == 3 and prev.shape[2] == 3:
                    ds.attrs["IMAGE_SUBCLASS"] = np.bytes_("IMAGE_TRUECOLOR")
                    ds.attrs["INTERLACE_MODE"] = np.bytes_("INTERLACE_PIXEL")
                else:
                    ds.attrs["IMAGE_SUBCLASS"] = np.bytes_("IMAGE_GRAYSCALE")
            written.append(name)
    return written


def specimen_to_h5(specimen, files, out_dir, pixel_size=None, pixel_unit="µm", preview=2):
    """
    Load image + fixed label map + mask for one specimen,
    apply mask, extract SAM2 instance crops, save to HDF5.

    Parameters
    ----------
    specimen   : str   — specimen name, output is ``out_dir / f"{specimen}.h5"``
    files      : dict  — paths with keys ``"image"``, ``"labels"``, ``"mask"``
    out_dir    : Path
    pixel_size : float, optional — isotropic pixel size; omitted from attrs if None
    pixel_unit : str
    preview    : int  — also write ``<key>_preview`` datasets downscaled by this factor (:func:`add_previews`),
                 0 = none

    HDF5 layout
    -----------
    /   attrs: specimen, pixel_size_x, pixel_size_y, pixel_size_unit,
               image_shape, n_instances
    /image                      (H, W, 3) uint8
    /label_map                  (H, W)    uint16  — masked & reindexed
    /mask                       (H, W)    uint8   — binary ROI mask (0/1)
    /instances/<id>/
        segmentation_crop       (h, w)    bool
        bbox                    (4,)      int32   [x, y, w, h]
        attrs: area, bbox_x, bbox_y, bbox_w, bbox_h
    """
    image     = np.asarray(Image.open(files["image"]))
    label_raw = np.asarray(Image.open(files["labels"]))
    mask      = np.asarray(Image.open(files["mask"])).astype(bool)

    label_map_, _ = apply_mask_to_labelmap(label_raw, mask)

    px_x = px_y = pixel_size
    px_unit = pixel_unit

    out_path = Path(out_dir) / f"{specimen}.h5"
    with h5py.File(out_path, "w") as hf:

        # --- root attributes ---
        hf.attrs["specimen"]        = specimen
        hf.attrs["image_shape"]     = image.shape
        if px_x is not None:
            hf.attrs["pixel_size_x"]    = px_x
            hf.attrs["pixel_size_y"]    = px_y
            hf.attrs["pixel_size_unit"] = px_unit

        # --- datasets ---
        ds_img  = hf.create_dataset("image",     data=image,                 compression="gzip")
        ds_lm   = hf.create_dataset("label_map", data=label_map_,            compression="gzip")
        ds_mask = hf.create_dataset("mask",      data=mask.astype(np.uint8), compression="gzip")

        for ds in (ds_img, ds_lm, ds_mask):
            ds.attrs["axes"] = "YXC" if ds.ndim == 3 else "YX"
            if px_x is not None:
                ds.attrs["pixel_size_x"]    = px_x
                ds.attrs["pixel_size_y"]    = px_y
                ds.attrs["pixel_size_unit"] = px_unit

        grp = hf.create_group("instances")
        instance_list = list(iter_sam_masks(label_map_))
        hf.attrs["n_instances"] = len(instance_list)

        for m in instance_list:
            ig = grp.create_group(f"{m['id']:05d}")
            ig.create_dataset("segmentation_crop",
                              data=get_segmentation(m, label_map_),
                              compression="gzip")
            x, y, w, h = m["bbox"]
            ig.create_dataset("bbox", data=np.array(m["bbox"], dtype=np.int32))
            ig.attrs["area"]   = m["area"]
            ig.attrs["bbox_x"] = x
            ig.attrs["bbox_y"] = y
            ig.attrs["bbox_w"] = w
            ig.attrs["bbox_h"] = h
            if px_x is not None:
                ig.attrs["area_um2"] = m["area"] * px_x * px_y

    if preview:
        add_previews(out_path, preview)
    return out_path


def read_instance_centroids(h5_path):
    """
    Centroids and areas of all instances of a result ``.h5`` — both layouts:

    * specimen files (:func:`specimen_to_h5`): ``/instances/<id>/segmentation_crop`` with ``bbox_x`` /
      ``bbox_y`` attributes, ``/mask``, pixel size in the file attributes
    * raw ``scripts/analyse.py`` output: ``/instances/<id>/{segmentation_crop, bbox [x, y, w, h], area}``,
      no mask, no pixel size

    Returns
    -------
    dict with ``centroids`` (N, 2) [x, y] in px (pixel centres), ``areas`` (N,) px, ``keys``, ``mask``
    ((H, W) bool or None), ``image_shape`` (H, W), ``pixel_size`` (float or None), ``pixel_unit``
    """
    with h5py.File(h5_path, "r") as hf:
        inst = hf["labeling/instances"] if "labeling/instances" in hf else hf["instances"]   # folder layout / flat
        keys = sorted(inst)
        cent = np.zeros((len(keys), 2))
        areas = np.zeros(len(keys))
        for n, key in enumerate(keys):
            g = inst[key]
            seg = g["segmentation_crop"][()].astype(bool)
            if "bbox_x" in g.attrs:
                bx, by = float(g.attrs["bbox_x"]), float(g.attrs["bbox_y"])
            else:
                bx, by = (float(v) for v in g["bbox"][()][:2])
            ys, xs = np.nonzero(seg)
            cent[n] = xs.mean() + int(bx) + 0.5, ys.mean() + int(by) + 0.5
            areas[n] = seg.sum()
        if "image_shape" in hf.attrs:
            shape = tuple(int(s) for s in hf.attrs["image_shape"][:2])
        else:
            shape = tuple(hf["image"].shape[:2])
        mask = hf["mask"][()].astype(bool) if "mask" in hf else None
        px = hf.attrs.get("pixel_size_x")
        unit = hf.attrs.get("pixel_size_unit", "px") if px is not None else "px"
    return {"centroids": cent, "areas": areas, "keys": keys, "mask": mask, "image_shape": shape,
            "pixel_size": None if px is None else float(px), "pixel_unit": str(unit)}


def instances_from_labels(label_map, image=None, bright_threshold=None):
    """
    Instance records of a label map with the fields ``scripts/analyse.py`` writes: id, area,
    bbox [x, y, w, h], segmentation_crop, circularity, axis_ratio and, if *image* and
    *bright_threshold* are given, mean_intensity / bright_fraction.
    """
    from scipy.ndimage import find_objects

    from .labelmap_tools import shape_metrics

    gray = None
    if image is not None and bright_threshold is not None:
        gray = (image.mean(axis=-1) if image.ndim == 3 else image).astype(np.float32)
    instances = []
    for lid, sl in enumerate(find_objects(label_map), start=1):
        if sl is None:
            continue
        seg = label_map[sl] == lid
        y, x = sl[0].start, sl[1].start
        h, w = seg.shape
        circ, ar = shape_metrics(seg)
        inst = {"id": lid, "area": int(seg.sum()), "bbox": np.array([x, y, w, h]),
                "segmentation_crop": seg, "circularity": circ, "axis_ratio": ar}
        if gray is not None:
            vals = gray[sl][seg]
            inst["mean_intensity"] = float(vals.mean())
            inst["bright_fraction"] = float((vals > bright_threshold).mean())
        instances.append(inst)
    return instances


def rewrite_labels(h5_path, label_map, labels_key="labels", backup_key=None, attrs=None):
    """
    Replace the label map of a result ``.h5`` and rebuild ``instances`` and the label preview.

    *backup_key*: copy the current labels there first, once (an existing backup is kept).
    *attrs*: file attributes to set (e.g. provenance of the change).
    """
    with h5py.File(h5_path, "a") as hf:
        old = hf[labels_key]
        if label_map.shape != old.shape:
            raise ValueError(f"{h5_path}: new labels {label_map.shape} do not match {labels_key} {old.shape}")
        label_map = label_map.astype(old.dtype)
        image = hf["image"][()]
        instances = instances_from_labels(label_map, image, hf.attrs.get("bright_threshold"))
        if backup_key and backup_key not in hf:
            hf.copy(labels_key, backup_key)
        del hf[labels_key]
        hf.create_dataset(labels_key, data=label_map, compression="gzip", compression_opts=4)
        if "instances" in hf:
            del hf["instances"]
        _write_h5_item(hf, "instances", instances)
        for k, v in (attrs or {}).items():
            hf.attrs[k] = v
        prev = f"{labels_key}_preview"
        factor = int(hf[prev].attrs.get("preview_factor", 2)) if prev in hf else None
    if factor:
        add_previews(h5_path, factor=factor, keys=(labels_key,))
    return len(instances)
