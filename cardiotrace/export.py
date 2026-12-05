"""CSV, PNG and text-summary exports."""
import json
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

DISCLAIMER = ("Experimental computer vision prototype for fluorescent object "
              "detection and spatial image analysis. Detections are candidate "
              "fluorescent objects, not confirmed cells. Not validated; not for "
              "clinical or diagnostic use.")


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def png_bytes(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def summary_text(filename: str, params: dict, summary: dict, notes: list) -> bytes:
    lines = [f"CardioTrace analysis summary", f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
             f"Image: {filename}", "", DISCLAIMER, "", "== Settings ==",
             json.dumps(params, indent=2), "", "== Summary ==", json.dumps(summary, indent=2)]
    if notes:
        lines += ["", "== Notes =="] + [f"- {n}" for n in notes]
    return "\n".join(lines).encode("utf-8")