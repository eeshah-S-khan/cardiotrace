"""Quick visual check of the pipeline.
Usage (from the repo root):  python scripts/look.py PATH_TO_IMAGE [BACKGROUND_RADIUS]
Writes outputs/look_original.png, look_processed.png, look_overlay.png."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find the package

import cv2

from cardiotrace.config import Params
from cardiotrace.detection import detect_objects
from cardiotrace.io_utils import load_image
from cardiotrace.measurements import measurements_table
from cardiotrace.preprocess import preprocess, select_channel, to_uint8
from cardiotrace.visualization import draw_overlay

if len(sys.argv) < 2:
    sys.exit("Usage: python scripts/look.py PATH_TO_IMAGE [BACKGROUND_RADIUS]")
path = Path(sys.argv[1])
params = Params(bg_radius=int(sys.argv[2]) if len(sys.argv) > 2 else 0)

img = load_image(path.read_bytes(), path.name)
gray = to_uint8(select_channel(img.array, params.channel))
processed = preprocess(gray, params)
result = detect_objects(processed, params)
df = measurements_table(result.labels, gray)

out = Path("outputs")
out.mkdir(exist_ok=True)
cv2.imwrite(str(out / "look_original.png"), gray)
cv2.imwrite(str(out / "look_processed.png"), processed)
overlay = draw_overlay(gray, result.labels, df)
cv2.imwrite(str(out / "look_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
print(f"{path.name}: {img.width}x{img.height}, {img.array.dtype}, "
      f"threshold={result.threshold:.0f}, objects={len(df)}")
if len(df):
    print(df[["object_id", "area_px", "centroid_x_px", "centroid_y_px"]].head().to_string(index=False))