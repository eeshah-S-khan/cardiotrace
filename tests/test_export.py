import io
import numpy as np
import pandas as pd
from cardiotrace.export import DISCLAIMER, csv_bytes, png_bytes, summary_text
from cardiotrace.measurements import COLUMNS


def test_csv_roundtrip_keeps_columns_even_when_empty():
    df = pd.DataFrame(columns=COLUMNS)
    back = pd.read_csv(io.BytesIO(csv_bytes(df)))
    assert list(back.columns) == COLUMNS and len(back) == 0


def test_png_bytes_has_png_signature():
    rgb = np.zeros((20, 30, 3), np.uint8)
    assert png_bytes(rgb)[:8] == b"\x89PNG\r\n\x1a\n"


def test_summary_contains_disclaimer_and_settings():
    txt = summary_text("a.png", {"min_area": 30}, {"object_count": 3}, ["note"]).decode()
    assert DISCLAIMER in txt and "min_area" in txt and "note" in txt