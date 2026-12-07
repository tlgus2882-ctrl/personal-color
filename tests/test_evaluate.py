import numpy as np
import pytest
from PIL import Image

from fp.evaluate import center_square, person_of, report


def test_report_confusion_shape_and_acc():
    y_true = np.array([0, 0, 1, 1, 2, 6])
    y_pred = np.array([0, 1, 1, 1, 0, 6])
    r = report(y_true, y_pred)
    assert r["confusion"].shape == (7, 7)
    assert r["acc"] == pytest.approx(4 / 6)
    assert r["confusion"][0, 0] == 1 and r["confusion"][0, 1] == 1 and r["confusion"][2, 0] == 1
    assert r["per_class"]["eyebrow"]["precision"] == pytest.approx(2 / 3)
    assert r["per_class"]["eyebrow"]["recall"] == 1.0
    assert r["per_class"]["ear"]["precision"] == 0.0  # 예측 0개 -> 0


def test_center_square_crop_rect_image():
    out = center_square(Image.new("RGB", (200, 100)))
    assert out.size == (128, 128)


def test_person_of():
    assert person_of("real_test/nose/p3_nose_01.jpg") == 3
    with pytest.raises(ValueError):
        person_of("nose_01.jpg")


def test_top3_sorted_and_sums_le_1():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from fp.evaluate import top3
    from fp.train import build_model
    model = build_model("scratch")
    res = top3(model, Image.new("RGB", (200, 100), (120, 80, 60)))
    probs = [p for _, p in res]
    assert len(res) == 3 and probs == sorted(probs, reverse=True) and sum(probs) <= 1 + 1e-6
