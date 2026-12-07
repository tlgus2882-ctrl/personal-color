import random
import numpy as np
from fp.crops import bbox_of, square_with_margin, random_window, window_ok_hair, window_ok_notface


def test_bbox_empty_returns_none():
    assert bbox_of(np.zeros((20, 20), dtype=np.uint8)) is None


def test_bbox_simple():
    m = np.zeros((50, 50), dtype=np.uint8)
    m[5:15, 20:30] = 1
    assert bbox_of(m) == (20, 5, 30, 15)


def test_square_is_square_and_in_bounds():
    size = 512
    boxes = [(0, 0, 40, 30), (472, 482, 512, 512), (0, 200, 60, 260), (100, 100, 300, 160), (0, 0, 512, 512)]
    for seed in range(20):
        rng = random.Random(seed)
        for b in boxes:
            x0, y0, x1, y1 = square_with_margin(b, size, rng)
            assert x1 - x0 == y1 - y0 > 0
            assert 0 <= x0 and 0 <= y0 and x1 <= size and y1 <= size


def test_margin_range():
    # box in the middle: no clipping, so side = longer margin-extended side
    for seed in range(100):
        x0, y0, x1, y1 = square_with_margin((200, 200, 240, 220), 512, random.Random(seed))
        side = x1 - x0
        assert 40 * 1.1 - 1 <= side <= 40 * 1.4 + 1


def test_random_window():
    rng = random.Random(0)
    for _ in range(100):
        x0, y0, x1, y1 = random_window(rng, 512, (64, 200))
        assert x1 - x0 == y1 - y0 and 64 <= x1 - x0 <= 200
        assert 0 <= x0 and 0 <= y0 and x1 <= 512 and y1 <= 512


def _mask(n_on, shape=(10, 10)):
    m = np.zeros(shape, dtype=np.uint8)
    m.flat[:n_on] = 1
    return m


def test_hair_window_threshold():
    box = (0, 0, 10, 10)
    assert window_ok_hair(_mask(69), box) is False
    assert window_ok_hair(_mask(71), box) is True


def test_notface_window_rejects_skin():
    box = (0, 0, 100, 100)
    big = (100, 100)
    nothing = np.zeros(big, dtype=np.uint8)
    assert window_ok_notface([nothing], _mask(600, big), box) is False
    assert window_ok_notface([nothing], _mask(400, big), box) is True
    assert window_ok_notface([_mask(600, big)], nothing, box) is False
