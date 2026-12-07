import os
import re

import numpy as np
from PIL import Image, ImageOps

from fp.constants import CLASSES


def predict(model, loader, device=None):
    """loader 전체를 돌려 (y_true, y_pred) numpy 배열을 반환한다."""
    import torch
    device = device or next(model.parameters()).device
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(model(x.to(device)).argmax(1).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def report(y_true, y_pred, n=7):
    """acc, 혼동행렬(행=실제, 열=예측), 클래스별 precision/recall. 분모가 0이면 0."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    conf = np.zeros((n, n), dtype=int)
    np.add.at(conf, (y_true, y_pred), 1)
    diag = np.diag(conf).astype(float)
    col, row = conf.sum(0), conf.sum(1)
    precision = np.where(col > 0, diag / np.maximum(col, 1), 0.0)
    recall = np.where(row > 0, diag / np.maximum(row, 1), 0.0)
    return {"acc": float((y_true == y_pred).mean()), "confusion": conf,
            "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i])}
                          for i, c in enumerate(CLASSES[:n])}}


def top3(model, pil_img):
    """사진 1장 -> [(클래스, 확률)] 확률 높은 순 3개. 입력은 128 리사이즈(eval_tf)."""
    import torch
    from fp.data import eval_tf
    model.eval()
    device = next(model.parameters()).device
    x = eval_tf(pil_img.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0]
    vals, idx = p.topk(3)
    return [(CLASSES[i], float(v)) for v, i in zip(vals, idx)]


def center_square(img):
    """EXIF 회전 보정 -> 중앙 정사각 crop -> 128x128."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = min(w, h)
    l, t = (w - s) // 2, (h - s) // 2
    return img.crop((l, t, l + s, t + s)).resize((128, 128))


def person_of(path):
    """'.../p3_nose_01.jpg' -> 3"""
    m = re.match(r"p(\d+)_", os.path.basename(path))
    if not m:
        raise ValueError(f"파일명이 p<번호>_ 로 시작하지 않음: {path}")
    return int(m.group(1))


def load_real_test(root):
    """real_test/<클래스>/*.jpg -> FaceParts(ImageFolder) dataset. 샘플 경로로 person_of 사용 가능."""
    from fp.data import FaceParts, eval_tf

    def loader(path):
        return center_square(Image.open(path))

    ds = FaceParts(root, transform=eval_tf)  # eval_tf: 128 리사이즈 + 정규화
    ds.loader = loader
    return ds
