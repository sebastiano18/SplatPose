"""One evaluation for every method (docs/DATA_CONTRACT.md §5).

SplatPose, single-stream, two-stream and DINOv2 all save raw maps; this module
applies the same post-processing and computes the same metrics, so the tables
compare like with like.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

GAUSS_SIGMA = 4   # as in the original SplatPose evaluation

RESULT_FIELDS = ("class", "setting", "value", "seed", "image_auroc", "pixel_auroc", "aupro")


def postprocess(raw_maps: np.ndarray, sigma: float = GAUSS_SIGMA) -> np.ndarray:
    """Gaussian smoothing of each (N, H, W) map. No min-max normalization:
    AUROC and AUPRO do not need it, and it would use statistics of the test set."""
    raw_maps = np.asarray(raw_maps, dtype=np.float32)
    return np.stack([gaussian_filter(m, sigma=sigma) for m in raw_maps])


def image_scores(maps: np.ndarray, mode: str = "max", top_k: int = 100) -> np.ndarray:
    """Image-level score: maximum of the map (default) or mean of the top-k pixels."""
    flat = np.asarray(maps).reshape(len(maps), -1)
    if mode == "max":
        return flat.max(axis=1)
    if mode == "topk":
        return np.sort(flat, axis=1)[:, -top_k:].mean(axis=1)
    raise ValueError(f"unknown mode {mode!r}")


def _aupro(masks: np.ndarray, maps: np.ndarray) -> float:
    from aupro import calculate_au_pro_au_roc   # original SplatPose implementation (repo root)
    au_pro, *_ = calculate_au_pro_au_roc(masks.astype(np.uint8), maps)
    return float(au_pro)


def _metrics(maps, masks, labels, score_mode, with_aupro):
    out = {
        "image_auroc": float(roc_auc_score(labels, image_scores(maps, score_mode))),
        "pixel_auroc": float(roc_auc_score(masks.ravel(), maps.ravel())),
        "n": int(len(labels)),
    }
    if with_aupro:
        out["aupro"] = _aupro(masks, maps)
    return out


def evaluate(raw_maps, masks, defect_types, score_mode="max", with_aupro=True, smooth=True):
    """Metrics for one class.

    raw_maps:     (N, 224, 224) raw maps, aligned with test_index.csv
    masks:        (N, 224, 224) bool ground truth
    defect_types: N strings from DEFECT_TYPES

    Returns overall metrics plus "per_type": for each defect type, the metrics on
    good images + images of that type only (questions Q1 and Q2).
    """
    maps = postprocess(raw_maps) if smooth else np.asarray(raw_maps, dtype=np.float32)
    masks = np.asarray(masks, dtype=bool)
    types = np.asarray(defect_types)
    labels = (types != "good").astype(int)

    result = _metrics(maps, masks, labels, score_mode, with_aupro)
    result["per_type"] = {}
    for t in sorted(set(types) - {"good"}):
        keep = (types == "good") | (types == t)
        result["per_type"][t] = _metrics(maps[keep], masks[keep], labels[keep], score_mode, False)
    return result


def read_results(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_results(csv_path, cls, setting, value, seed, metrics) -> None:
    """Append one row to results/<part>/<experiment>.csv."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(RESULT_FIELDS))
        if new_file:
            writer.writeheader()
        writer.writerow({"class": cls, "setting": setting, "value": value, "seed": seed,
                         "image_auroc": metrics.get("image_auroc"),
                         "pixel_auroc": metrics.get("pixel_auroc"),
                         "aupro": metrics.get("aupro", "")})
