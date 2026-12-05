"""Grid-based spatial counts and a manual rectangular ROI.
A grid is a purely geometric division of the image - NOT anatomical regions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def grid_counts(df: pd.DataFrame, shape: tuple, rows: int, cols: int) -> np.ndarray:
    h, w = shape[:2]
    counts = np.zeros((rows, cols), dtype=int)
    if len(df) == 0:
        return counts
    r = np.clip((df["centroid_y_px"].to_numpy() / h * rows).astype(int), 0, rows - 1)
    c = np.clip((df["centroid_x_px"].to_numpy() / w * cols).astype(int), 0, cols - 1)
    np.add.at(counts, (r, c), 1)
    return counts


def rect_roi_stats(df: pd.DataFrame, x0: int, y0: int, x1: int, y1: int) -> dict:
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    inside = df[(df["centroid_x_px"] >= x0) & (df["centroid_x_px"] < x1)
                & (df["centroid_y_px"] >= y0) & (df["centroid_y_px"] < y1)]
    area = max(x1 - x0, 0) * max(y1 - y0, 0)
    return {"roi_area_px": area, "objects_in_roi": int(len(inside)),
            "objects_per_megapixel": len(inside) / (area / 1e6) if area else 0.0}


def heatmap_figure(base_gray8: np.ndarray, counts: np.ndarray):
    h, w = base_gray8.shape[:2]
    fig, ax = plt.subplots(figsize=(7, 7 * h / w if w else 7))
    ax.imshow(base_gray8, cmap="gray", extent=(0, w, h, 0))
    im = ax.imshow(counts, extent=(0, w, h, 0), alpha=0.55,
                   cmap="magma", interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, label="detections per grid cell")
    ax.set_title("Grid-cell detection counts (geometric grid, not anatomy)")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    fig.tight_layout()
    return fig