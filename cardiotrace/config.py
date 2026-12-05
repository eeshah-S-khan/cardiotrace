"""Detection settings shared by the UI, the pipeline and the exports."""
from dataclasses import dataclass, asdict


@dataclass
class Params:
    channel: str = "auto"            # auto | gray | red | green | blue
    denoise_sigma: float = 1.0       # Gaussian blur sigma (0 = off)
    bg_radius: int = 0               # top-hat radius in px (0 = off)
    clahe: bool = False              # local contrast enhancement
    threshold_mode: str = "otsu"     # otsu | manual
    manual_threshold: int = 60       # 0-255, used when mode == manual
    open_radius: int = 1             # morphological opening radius (0 = off)
    min_area: int = 30               # px
    max_area: int = 5000             # px
    min_circularity: float = 0.0     # 0 = no shape filter
    split_touching: bool = False     # distance-transform watershed
    split_min_distance: int = 6      # px, min spacing between split seeds
    um_per_px: float = 0.0           # 0 = calibration unknown

    def to_dict(self) -> dict:
        return asdict(self)