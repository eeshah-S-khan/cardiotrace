"""Preliminary computational image checks. NOT validated microscopy QC metrics."""
import cv2
import numpy as np


def quality_checks(original: np.ndarray, gray8: np.ndarray) -> list:
    warnings = []
    if gray8.mean() < 10:
        warnings.append("Very low overall brightness - objects may be missed.")
    if np.percentile(gray8, 50) > 80:
        warnings.append("High background level (median intensity) - consider background subtraction.")
    if np.percentile(gray8, 99) - np.percentile(gray8, 1) < 30:
        warnings.append("Low contrast - thresholding may be unreliable.")
    if original.dtype in (np.uint8, np.uint16):
        top = np.iinfo(original.dtype).max
        if (original >= top).mean() > 0.01:
            warnings.append("More than 1% of pixels are at the maximum value - possible saturation.")
    blur = cv2.GaussianBlur(gray8, (0, 0), 2)
    noise = float(np.std(gray8.astype(np.float32) - blur.astype(np.float32)))
    if noise > 8:
        warnings.append(f"Noticeable pixel noise (estimate {noise:.1f}) - consider more denoising.")
    return warnings