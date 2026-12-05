import numpy as np
from cardiotrace.config import Params
from cardiotrace.detection import detect_objects
from cardiotrace.preprocess import preprocess
from cardiotrace.synthetic import make_blobs


def run(img, **kw):
    p = Params(**kw)
    return detect_objects(preprocess(img, p), p)


def test_counts_three_blobs():
    assert run(make_blobs([(40, 40), (100, 100), (160, 50)])).labels.max() == 3


def test_empty_image_gives_zero():
    assert run(np.zeros((100, 100), np.uint8)).labels.max() == 0


def test_size_filter_removes_small_object():
    assert run(make_blobs([(40, 40)], r=3), min_area=100).labels.max() == 0


def test_touching_objects_split():
    img = make_blobs([(90, 100), (106, 100)], r=9)
    assert run(img, split_touching=False).labels.max() == 1
    assert run(img, split_touching=True, split_min_distance=5).labels.max() == 2