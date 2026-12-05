"""Draw contours, centroids and object IDs on top of an image."""
import cv2
import numpy as np
import pandas as pd
from skimage.segmentation import find_boundaries


def draw_overlay(base_gray8: np.ndarray, labels: np.ndarray, df: pd.DataFrame,
                 show_contours=True, show_centroids=True, show_ids=True) -> np.ndarray:
    rgb = cv2.cvtColor(base_gray8, cv2.COLOR_GRAY2RGB)
    if show_contours and labels.max() > 0:
        rgb[find_boundaries(labels, mode="outer")] = (0, 255, 0)
    scale = max(0.35, min(rgb.shape[:2]) / 1500)
    for row in df.itertuples():
        cx, cy = int(round(row.centroid_x_px)), int(round(row.centroid_y_px))
        if show_centroids:
            cv2.circle(rgb, (cx, cy), 2, (255, 0, 0), -1)
        if show_ids:
            cv2.putText(rgb, str(row.object_id), (cx + 4, cy - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 0), 1, cv2.LINE_AA)
    return rgb


def draw_rect(rgb: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    out = rgb.copy()
    cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), (0, 200, 255), 2)
    return out