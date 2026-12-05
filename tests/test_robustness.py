import numpy as np
from cardiotrace.config import Params
from cardiotrace.detection import detect_objects
from cardiotrace.io_utils import load_image
from cardiotrace.preprocess import preprocess, select_channel, to_uint8
from cardiotrace.quality import quality_checks
from cardiotrace.synthetic import make_synthetic
import pytest


def count(img, **kw):
    p = Params(**kw)
    g = to_uint8(select_channel(img, p.channel))
    return detect_objects(preprocess(g, p), p).labels.max()


def test_synthetic_with_uneven_background_is_found():
    assert count(make_synthetic(), bg_radius=15) > 30


def test_16bit_version_gives_same_ballpark():
    img = make_synthetic()
    assert abs(count(img.astype(np.uint16) * 200, bg_radius=15) - count(img, bg_radius=15)) <= 3


def test_threshold_sensitivity_is_monotonic():
    g = make_synthetic()
    counts = [count(g, threshold_mode="manual", manual_threshold=t, bg_radius=15) for t in (30, 60, 120)]
    assert counts[0] >= counts[-1]


def test_dark_and_blank_images_do_not_crash():
    assert count(np.zeros((64, 64), np.uint8)) == 0
    assert count(np.full((64, 64), 5, np.uint8)) == 0


def test_dark_image_warns():
    img = np.full((64, 64), 2, np.uint8)
    assert any("brightness" in w for w in quality_checks(img, img))


def test_bad_file_gives_clear_error():
    with pytest.raises(ValueError):
        load_image(b"not an image", "x.png")
    with pytest.raises(ValueError):
        load_image(b"abc", "x.gif")