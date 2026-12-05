"""Classical candidate-object detection: threshold -> morphology -> labels -> filters."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import measure
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .config import Params


@dataclass
class DetectionResult:
    labels: np.ndarray      # int32 label image, 0 = background
    mask: np.ndarray        # bool mask after morphology
    threshold: float


def _circularity(area: float, perimeter: float) -> float:
    if perimeter <= 0:
        return 0.0
    return float(min(4.0 * np.pi * area / perimeter ** 2, 1.0))


def detect_objects(processed: np.ndarray, p: Params) -> DetectionResult:
    if processed.max() == processed.min():  # flat image: a threshold is meaningless
        empty = np.zeros(processed.shape, dtype=bool)
        return DetectionResult(np.zeros(processed.shape, np.int32), empty, 0.0)
    if p.threshold_mode == "manual":
        t = float(p.manual_threshold)
    else:
        t, _ = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (processed > t).astype(np.uint8)

    if p.open_radius > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * p.open_radius + 1, 2 * p.open_radius + 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = mask.astype(bool)

    labels = measure.label(mask, connectivity=2)
    if p.split_touching and labels.max() > 0:
        dist = ndi.distance_transform_edt(mask)
        peaks = peak_local_max(dist, min_distance=max(1, p.split_min_distance), labels=labels)
        markers = np.zeros(mask.shape, dtype=np.int32)
        for i, (r, c) in enumerate(peaks, start=1):
            markers[r, c] = i
        labels = watershed(-dist, markers, mask=mask)

    kept = np.zeros(labels.shape, dtype=np.int32)
    new_id = 1
    for r in measure.regionprops(labels):
        if r.area < p.min_area or r.area > p.max_area:
            continue
        if p.min_circularity > 0 and _circularity(r.area, r.perimeter) < p.min_circularity:
            continue
        kept[r.slice][r.image] = new_id
        new_id += 1
    return DetectionResult(labels=kept, mask=mask, threshold=float(t))