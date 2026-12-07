import random

import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

from fp.constants import CLASSES, SEED

NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

train_tf = T.Compose([
    T.RandomResizedCrop(128, scale=(0.6, 1.0)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(20),
    T.ColorJitter(0.3, 0.3, 0.3),
    T.RandomApply([T.GaussianBlur(3)], p=0.3),
    T.ToTensor(),
    NORM,
])
eval_tf = T.Compose([T.Resize((128, 128)), T.ToTensor(), NORM])


class FaceParts(ImageFolder):
    # 폴더명 알파벳 순서 대신 CLASSES 순서(0~6)를 강제한다
    def find_classes(self, directory):
        return list(CLASSES), {c: i for i, c in enumerate(CLASSES)}

    def __init__(self, root, transform=None):
        try:
            super().__init__(root, transform=transform, allow_empty=True)  # 빈 클래스 허용(torchvision>=0.18)
        except TypeError:
            super().__init__(root, transform=transform)


def cap_per_class(ds, max_per_class, seed):
    """클래스당 최대 max_per_class개만 무작위(시드 고정)로 남긴다. ds.samples를 제자리에서 줄임."""
    rng = random.Random(seed)
    keep = []
    for c in range(len(CLASSES)):
        items = [s for s in ds.samples if s[1] == c]
        rng.shuffle(items)
        keep += items[:max_per_class]
    ds.samples = keep
    ds.imgs = keep
    ds.targets = [t for _, t in keep]


def class_weights(targets, n_classes=7):
    """weight = (클래스당 평균 개수) / (그 클래스 개수). 개수가 0인 클래스는 inf 방지를 위해 가중치 0."""
    counts = torch.bincount(torch.tensor(targets, dtype=torch.long), minlength=n_classes).float()
    mean = counts.mean()
    return torch.where(counts > 0, mean / counts.clamp(min=1), torch.zeros_like(counts))


def get_loaders(root, batch_size=64, max_per_class=4000, seed=SEED, num_workers=2):
    train = FaceParts(f"{root}/train", train_tf)
    cap_per_class(train, max_per_class, seed)
    g = torch.Generator()
    g.manual_seed(seed)
    loaders = {"train": DataLoader(train, batch_size, shuffle=True, generator=g, num_workers=num_workers)}
    for split in ("val", "test"):
        loaders[split] = DataLoader(FaceParts(f"{root}/{split}", eval_tf), batch_size, num_workers=num_workers)
    return loaders
