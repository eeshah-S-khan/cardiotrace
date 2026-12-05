import pandas as pd
from cardiotrace.spatial import grid_counts, heatmap_figure, rect_roi_stats


def fake_df():
    return pd.DataFrame({"centroid_x_px": [10, 20, 150, 190],
                         "centroid_y_px": [10, 30, 150, 190]})


def test_grid_counts_sum_and_shape():
    c = grid_counts(fake_df(), (200, 200), 4, 5)
    assert c.shape == (4, 5) and c.sum() == 4


def test_grid_handles_empty():
    assert grid_counts(pd.DataFrame(columns=["centroid_x_px", "centroid_y_px"]),
                       (200, 200), 3, 3).sum() == 0


def test_rect_roi_counts_inside_only():
    s = rect_roi_stats(fake_df(), 0, 0, 100, 100)
    assert s["objects_in_roi"] == 2 and s["roi_area_px"] == 10000


def test_heatmap_returns_figure():
    import numpy as np
    fig = heatmap_figure(np.zeros((200, 200), np.uint8), grid_counts(fake_df(), (200, 200), 4, 4))
    assert hasattr(fig, "savefig")