import numpy as np

EAR_MIN_AREA = 400  # pixels on the 512 mask


def bbox_of(mask):
    """Box (x0, y0, x1, y1), end exclusive, of all nonzero pixels; None if empty."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def square_with_margin(box, img_size, rng):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    # margin 5~20% of width / height on each side, then square on the longer side
    side = max(w * (1 + 2 * rng.uniform(0.05, 0.20)), h * (1 + 2 * rng.uniform(0.05, 0.20)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    nx0 = max(0, round(cx - side / 2))
    ny0 = max(0, round(cy - side / 2))
    nx1 = min(img_size, round(cx + side / 2))
    ny1 = min(img_size, round(cy + side / 2))
    # clipping may break the square: shrink the longer side around its center
    s = min(nx1 - nx0, ny1 - ny0)
    mx, my = (nx0 + nx1) // 2, (ny0 + ny1) // 2
    nx0, ny0 = mx - s // 2, my - s // 2
    return nx0, ny0, nx0 + s, ny0 + s


def random_window(rng, size, side_range):
    side = rng.randint(side_range[0], side_range[1])
    x0 = rng.randint(0, size - side)
    y0 = rng.randint(0, size - side)
    return x0, y0, x0 + side, y0 + side


def _ratio(mask, box):
    x0, y0, x1, y1 = box
    return np.count_nonzero(mask[y0:y1, x0:x1]) / ((x1 - x0) * (y1 - y0))


def window_ok_hair(hair_mask, box):
    return _ratio(hair_mask, box) >= 0.70


def window_ok_notface(part_masks, skin_mask, box):
    return all(_ratio(m, box) < 0.05 for m in list(part_masks) + [skin_mask])
