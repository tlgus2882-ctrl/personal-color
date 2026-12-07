import os
import random

import numpy as np
from PIL import Image

from fp.constants import CLASSES, SEED
from fp.crops import (EAR_MIN_AREA, bbox_of, random_window, square_with_margin,
                      window_ok_hair, window_ok_notface)

MASK_PARTS = {
    "eye": ["l_eye", "r_eye"],
    "eyebrow": ["l_brow", "r_brow"],
    "nose": ["nose"],
    "mouth": ["u_lip", "l_lip", "mouth"],  # union of the three
    "ear": ["l_ear", "r_ear"],
    "hair": ["hair"],
}
MASK = 512      # mask size
SCALE = 2       # mask -> original (1024)
MIN_SIDE = 32   # skip crops smaller than this in the original
OUT = 128
TRIES = 20
WINDOW = (64, 160)  # window side range on the 512 grid


def read_mask(mask_root, idx, part):
    """Boolean 512x512 mask; all False if the file is missing."""
    path = os.path.join(mask_root, str(idx // 2000), f"{idx:05d}_{part}.png")
    if not os.path.exists(path):
        return np.zeros((MASK, MASK), bool)
    return np.array(Image.open(path).convert("L").resize((MASK, MASK))) > 0


def save_crop(img, box, out_dir, name):
    """box is on the 512 grid. Returns False (nothing saved) if the crop is too small."""
    x0, y0, x1, y1 = [v * SCALE for v in box]
    if min(x1 - x0, y1 - y0) < MIN_SIDE:
        return False
    os.makedirs(out_dir, exist_ok=True)
    img.crop((x0, y0, x1, y1)).resize((OUT, OUT), Image.BILINEAR).save(os.path.join(out_dir, name))
    return True


def load_stl(stl_root):
    """All STL-10 train+test images as (N, 96, 96, 3) uint8. torchvision is imported only here."""
    from torchvision.datasets import STL10
    parts = [STL10(stl_root, split=s, download=True).data for s in ("train", "test")]  # (N,3,96,96)
    return np.concatenate(parts).transpose(0, 2, 3, 1)


def build_dataset(hq_root, mask_root, splits, out_root, stl_root, seed=SEED, stl_images=None):
    rng = random.Random(seed)
    counts = {s: {c: 0 for c in CLASSES} for s in splits}
    all_parts = [p for ps in MASK_PARTS.values() for p in ps]

    for split, idxs in splits.items():
        def out_dir(cls):
            return os.path.join(out_root, split, cls)

        for idx in idxs:
            img = Image.open(os.path.join(hq_root, f"{idx}.jpg")).convert("RGB")
            masks = {p: read_mask(mask_root, idx, p) for p in all_parts}
            k = 0

            # part crops: mouth is one union box, the others one crop per mask file
            for cls in ["eye", "eyebrow", "nose", "mouth", "ear"]:
                names = MASK_PARTS[cls]
                groups = [names] if cls == "mouth" else [[n] for n in names]
                for g in groups:
                    m = np.any([masks[n] for n in g], axis=0)
                    box = bbox_of(m)
                    if box is None or (cls == "ear" and np.count_nonzero(m) < EAR_MIN_AREA):
                        continue
                    box = square_with_margin(box, MASK, rng)
                    if save_crop(img, box, out_dir(cls), f"{idx}_{k}.png"):
                        counts[split][cls] += 1
                        k += 1

            # hair: 1-2 windows that are mostly hair
            hair, got = masks["hair"], 0
            for _ in range(TRIES):
                if got == 2 or not hair.any():
                    break
                box = random_window(rng, MASK, WINDOW)
                if window_ok_hair(hair, box) and save_crop(img, box, out_dir("hair"), f"{idx}_{k}.png"):
                    counts[split]["hair"] += 1
                    k += 1
                    got += 1

            # not_face: one window with no face part and no skin (background, cloth, ...)
            skin = read_mask(mask_root, idx, "skin")
            for _ in range(TRIES):
                box = random_window(rng, MASK, WINDOW)
                if window_ok_notface(list(masks.values()), skin, box):
                    if save_crop(img, box, out_dir("not_face"), f"{idx}_{k}.png"):
                        counts[split]["not_face"] += 1
                        k += 1
                        break

    # STL-10: as many as CelebA not_face crops in each split (so the split ratios match)
    stl = stl_images if stl_images is not None else load_stl(stl_root)
    order = list(range(len(stl)))
    rng.shuffle(order)
    pos = 0
    for split in splits:
        n = min(counts[split]["not_face"], len(order) - pos)  # fewer if STL runs out
        for j in order[pos:pos + n]:
            d = os.path.join(out_root, split, "not_face")
            os.makedirs(d, exist_ok=True)
            Image.fromarray(stl[j]).resize((OUT, OUT), Image.BILINEAR).save(os.path.join(d, f"stl{j}.png"))
        counts[split]["not_face"] += n
        pos += n
    return counts
