import os

import numpy as np
from PIL import Image

from fp.build import build_dataset
from fp.constants import CLASSES


def _fake_data(tmp_path, with_ear):
    hq, masks = tmp_path / "hq", tmp_path / "masks"
    (masks / "0").mkdir(parents=True)
    hq.mkdir()
    rects = {  # part -> (x0, y0, x1, y1) on the 512 mask
        "l_eye": (150, 200, 230, 250), "r_eye": (280, 200, 360, 250),
        "l_brow": (150, 160, 230, 185), "r_brow": (280, 160, 360, 185),
        "nose": (230, 250, 290, 320), "u_lip": (210, 340, 300, 360),
        "l_lip": (210, 360, 300, 385), "hair": (0, 0, 512, 130),
        "skin": (100, 130, 420, 400),
    }
    if with_ear:
        rects["l_ear"] = (100, 220, 140, 300)
    for idx in (0, 1):
        Image.fromarray(np.random.randint(0, 255, (1024, 1024, 3), dtype=np.uint8)).save(hq / f"{idx}.jpg")
        for part, (x0, y0, x1, y1) in rects.items():
            m = np.zeros((512, 512), np.uint8)
            m[y0:y1, x0:x1] = 255
            Image.fromarray(m).save(masks / "0" / f"{idx:05d}_{part}.png")
    return str(hq), str(masks)


def _run(tmp_path, with_ear=True):
    hq, masks = _fake_data(tmp_path, with_ear)
    stl = np.random.randint(0, 255, (50, 96, 96, 3), dtype=np.uint8)
    out = str(tmp_path / "out")
    counts = build_dataset(hq, masks, {"train": [0], "val": [1], "test": []}, out, None, stl_images=stl)
    return out, counts


def test_build_outputs_128px_and_class_dirs(tmp_path):
    out, counts = _run(tmp_path)
    assert counts["train"]["eye"] > 0 and counts["train"]["mouth"] > 0
    for split in ("train", "val"):
        for cls in CLASSES:
            d = os.path.join(out, split, cls)
            n = len(os.listdir(d)) if os.path.isdir(d) else 0
            assert n == counts[split][cls]
            for f in (os.listdir(d) if n else []):
                assert Image.open(os.path.join(d, f)).size == (128, 128)


def test_missing_mask_skipped_without_error(tmp_path):
    _, counts = _run(tmp_path, with_ear=False)
    assert counts["train"]["ear"] == 0 and counts["val"]["ear"] == 0
    assert counts["train"]["eye"] > 0


def test_no_skin_only_crops(tmp_path):
    out, _ = _run(tmp_path)
    for split in os.listdir(out):
        assert set(os.listdir(os.path.join(out, split))) <= set(CLASSES)
