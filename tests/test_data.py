import pytest

torch = pytest.importorskip("torch")
from PIL import Image

from fp.constants import CLASSES
from fp.data import FaceParts, cap_per_class, class_weights, eval_tf, get_loaders


def make_root(tmp_path, n=5):
    for split in ("train", "val", "test"):
        for i, c in enumerate(CLASSES):
            d = tmp_path / split / c
            d.mkdir(parents=True)
            for k in range(n + i):  # 클래스마다 개수가 다름
                Image.new("RGB", (128, 128), (10 * i, 20 * k % 255, 30)).save(d / f"{k}.png")
    return str(tmp_path)


def test_class_order_matches_CLASSES(tmp_path):
    ds = FaceParts(make_root(tmp_path) + "/train")
    assert ds.classes == CLASSES
    assert ds.class_to_idx == {c: i for i, c in enumerate(CLASSES)}


def test_train_cap(tmp_path):
    loaders = get_loaders(make_root(tmp_path), max_per_class=3)
    targets = [t for _, t in loaders["train"].dataset.samples]
    assert all(targets.count(c) == 3 for c in range(7))
    assert len(loaders["val"].dataset) > len(targets) - 1  # val은 캡 없음


def test_class_weights_inverse_frequency():
    w = class_weights([0] * 10 + [1] * 2 + [2] * 5)  # 3~6번 클래스는 0개
    assert len(w) == 7
    assert torch.isfinite(w).all()
    assert w[1] > w[2] > w[0]
    assert w[3] == 0


def test_val_has_no_random_aug(tmp_path):
    ds = FaceParts(make_root(tmp_path) + "/val", eval_tf)
    assert torch.equal(ds[0][0], ds[0][0])
