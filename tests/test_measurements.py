import numpy as np
from cardiotrace.config import Params
from cardiotrace.detection import detect_objects
from cardiotrace.measurements import COLUMNS, measurements_table, summarize
from cardiotrace.preprocess import preprocess
from cardiotrace.synthetic import make_blobs


def table_for(img):
    p = Params()
    res = detect_objects(preprocess(img, p), p)
    return measurements_table(res.labels, img)


def test_empty_table_has_columns_and_zero_summary():
    df = table_for(np.zeros((100, 100), np.uint8))
    assert list(df.columns) == COLUMNS and len(df) == 0
    assert summarize(df, (100, 100))["object_count"] == 0


def test_area_and_centroid_are_sensible():
    df = table_for(make_blobs([(60, 80)], r=8))
    assert len(df) == 1
    assert abs(df.loc[0, "centroid_x_px"] - 60) < 1.5
    assert abs(df.loc[0, "centroid_y_px"] - 80) < 1.5
    assert 150 < df.loc[0, "area_px"] < 250        # pi * 8^2 = 201


def test_calibration_only_when_given():
    df = table_for(make_blobs([(60, 80)]))
    assert "objects_per_mm2" not in summarize(df, (200, 200), 0.0)
    assert "objects_per_mm2" in summarize(df, (200, 200), 0.5)