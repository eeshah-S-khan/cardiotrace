"""Load PNG / JPG / TIFF files into a NumPy array (H, W) or (H, W, 3)."""
import io
from dataclasses import dataclass, field

import numpy as np
import tifffile
from PIL import Image

SUPPORTED = ["png", "jpg", "jpeg", "tif", "tiff"]


@dataclass
class ImageData:
    array: np.ndarray
    filename: str
    notes: list = field(default_factory=list)

    @property
    def height(self) -> int:
        return self.array.shape[0]

    @property
    def width(self) -> int:
        return self.array.shape[1]

    @property
    def n_channels(self) -> int:
        return 1 if self.array.ndim == 2 else self.array.shape[2]


def load_image(data: bytes, filename: str) -> ImageData:
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '.{ext}'. Use: {', '.join(SUPPORTED)}")
    notes = []
    try:
        if ext in ("tif", "tiff"):
            arr = tifffile.imread(io.BytesIO(data))
        else:
            img = Image.open(io.BytesIO(data))
            if img.mode in ("P", "PA", "1", "CMYK", "LA"):
                img = img.convert("RGB")
            arr = np.array(img)
    except Exception as exc:  # corrupt or unreadable file
        raise ValueError(f"Could not read this image: {exc}") from exc

    arr = np.squeeze(arr)
    if arr.ndim == 3 and arr.shape[0] <= 4 and arr.shape[-1] > 4:
        arr = np.moveaxis(arr, 0, -1)  # channels-first -> channels-last
    while arr.ndim > 3:  # hyperstack: keep the first plane
        arr = arr[0]
        notes.append("Multi-dimensional TIFF: only the first plane is used.")
    if arr.ndim == 3 and arr.shape[-1] > 4:  # z-stack / multi-page (n, H, W)
        arr = arr[0]
        notes.append("Multi-page TIFF: only the first page is used.")
    if arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[..., :3]
        notes.append("Alpha channel discarded.")
    if arr.ndim == 3 and arr.shape[-1] == 2:
        arr = np.concatenate([arr, np.zeros_like(arr[..., :1])], axis=-1)
        notes.append("2-channel image: a blank 3rd channel was added.")
    if arr.ndim not in (2, 3) or arr.size == 0:
        raise ValueError("Image has an unsupported shape.")
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return ImageData(array=arr, filename=filename, notes=notes)