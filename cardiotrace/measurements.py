"""Per-object measurements and an image-level summary. All units are pixels."""
import numpy as np
import pandas as pd
from skimage import measure

COLUMNS = ["object_id", "area_px", "centroid_x_px", "centroid_y_px",
           "bbox_x_min", "bbox_y_min", "bbox_width_px", "bbox_height_px",
           "perimeter_px", "circularity", "eccentricity",
           "mean_intensity", "max_intensity"]


def measurements_table(labels: np.ndarray, intensity: np.ndarray) -> pd.DataFrame:
    rows = []
    for r in measure.regionprops(labels, intensity_image=intensity):
        r0, c0, r1, c1 = r.bbox
        per = float(r.perimeter)
        circ = min(4 * np.pi * r.area / per ** 2, 1.0) if per > 0 else np.nan
        rows.append({
            "object_id": int(r.label), "area_px": int(r.area),
            "centroid_x_px": float(r.centroid[1]), "centroid_y_px": float(r.centroid[0]),
            "bbox_x_min": int(c0), "bbox_y_min": int(r0),
            "bbox_width_px": int(c1 - c0), "bbox_height_px": int(r1 - r0),
            "perimeter_px": per, "circularity": float(circ),
            "eccentricity": float(r.eccentricity),
            "mean_intensity": float(r.intensity_mean),
            "max_intensity": float(r.intensity_max),
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def summarize(df: pd.DataFrame, shape: tuple, um_per_px: float = 0.0) -> dict:
    h, w = shape[:2]
    img_area = h * w
    total = int(df["area_px"].sum()) if len(df) else 0
    s = {
        "object_count": int(len(df)),
        "image_width_px": int(w), "image_height_px": int(h),
        "total_object_area_px": total,
        "area_fraction": total / img_area if img_area else 0.0,
        "mean_area_px": float(df["area_px"].mean()) if len(df) else 0.0,
        "median_area_px": float(df["area_px"].median()) if len(df) else 0.0,
        "objects_per_megapixel": len(df) / (img_area / 1e6) if img_area else 0.0,
        "calibration": "unknown (pixel units only)",
    }
    if um_per_px and um_per_px > 0:
        area_mm2 = img_area * (um_per_px / 1000.0) ** 2
        s["calibration"] = f"{um_per_px} um/px (user-entered, unverified)"
        s["objects_per_mm2"] = len(df) / area_mm2
    return s