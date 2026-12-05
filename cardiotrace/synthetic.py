"""SYNTHETIC test image generator - for checking software only, never for validation."""
import cv2
import numpy as np


def make_blobs(centers, r=8, size=200) -> np.ndarray:
    """Clean black image with bright discs at (x, y) centres - for unit tests."""
    img = np.zeros((size, size), np.uint8)
    yy, xx = np.mgrid[:size, :size]
    for cx, cy in centers:
        img[(xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2] = 200
    return img


def make_synthetic(h=512, w=512, n=40, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = 15 + 20 * (xx / w)                      # uneven background
    for _ in range(n):
        cx, cy = rng.integers(20, w - 20), rng.integers(20, h - 20)
        r = rng.integers(5, 10)
        img += rng.integers(120, 200) * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 1.6) ** 2)))
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    cv2.imwrite("sample_images/synthetic_blobs.png", make_synthetic())
    print("Wrote sample_images/synthetic_blobs.png (SYNTHETIC)")