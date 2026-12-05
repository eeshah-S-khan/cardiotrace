import numpy as np
from cardiotrace.config import Params
from cardiotrace.preprocess import preprocess, select_channel, to_uint8
from cardiotrace.synthetic import make_synthetic


def test_select_channel_green():
    rgb = np.zeros((10, 10, 3), np.uint8)
    rgb[..., 1] = 200
    assert select_channel(rgb, "green").mean() == 200
    assert select_channel(rgb, "auto").mean() == 200   # brightest channel


def test_to_uint8_16bit_scales_to_full_range():
    a = (np.arange(10000, dtype=np.uint16).reshape(100, 100) * 4)
    out = to_uint8(a)
    assert out.dtype == np.uint8 and out.max() >= 250


def test_preprocess_keeps_shape_and_dtype():
    g = make_synthetic()
    out = preprocess(g, Params(bg_radius=20, clahe=True))
    assert out.shape == g.shape and out.dtype == np.uint8