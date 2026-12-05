"""Channel selection, 8-bit conversion, denoising, background and contrast."""
import cv2
import numpy as np

from .config import Params


def select_channel(arr: np.ndarray, channel: str = "auto") -> np.ndarray:
    if arr.ndim == 2:
        return arr
    idx = {"red": 0, "green": 1, "blue": 2}
    if channel in idx:
        return arr[..., idx[channel]]
    if channel == "gray":
        w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        return (arr[..., :3].astype(np.float32) @ w).astype(arr.dtype)
    means = [float(arr[..., i].mean()) for i in range(arr.shape[-1])]
    return arr[..., int(np.argmax(means))]  # auto: brightest channel


def to_uint8(a: np.ndarray) -> np.ndarray:
    """8-bit images are kept as-is. Deeper images are linearly scaled
    between the 0.1th and 99.95th percentiles (hot pixels are ignored)."""
    if a.dtype == np.uint8:
        return a
    f = a.astype(np.float32)
    lo, hi = np.percentile(f, [0.1, 99.95])
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((f - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def preprocess(gray8: np.ndarray, p: Params) -> np.ndarray:
    g = gray8
    if p.denoise_sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), p.denoise_sigma)
    if p.bg_radius > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * p.bg_radius + 1, 2 * p.bg_radius + 1))
        g = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, k)
    if p.clahe:
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)
    return g