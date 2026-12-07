import copy
import time

import torch
from torch import nn
from torchvision.models import resnet18


def build_model(mode, pretrained_weights="IMAGENET1K_V1"):
    """mode: scratch(처음부터) / feature(백본 고정, fc만) / finetune(전체 미세조정).
    pretrained_weights=None 이면 다운로드 없이 구조만 만든다(테스트용)."""
    if mode not in ("scratch", "feature", "finetune"):
        raise ValueError(f"unknown mode: {mode}")
    model = resnet18(weights=None if mode == "scratch" else pretrained_weights)
    model.fc = nn.Linear(model.fc.in_features, 7)
    if mode == "feature":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("fc.")
    return model


def make_optimizer(model, mode, lr, backbone_lr_ratio=0.1, name="sgd"):
    if mode == "finetune":
        backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
        groups = [{"params": backbone, "lr": lr * backbone_lr_ratio},
                  {"params": model.fc.parameters(), "lr": lr}]
    else:  # scratch는 전부, feature는 requires_grad인 fc만
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=0.9)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr)
    raise ValueError(f"unknown optimizer: {name}")


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """optimizer가 있으면 학습, 없으면 평가. (평균 loss, 정확도) 반환."""
    model.train(optimizer is not None)
    for m in model.modules():  # feature 조건: 고정된 백본의 BatchNorm 통계도 갱신하지 않는다
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def run_experiment(mode, loaders, weights, epochs, lr, name="sgd", device=None,
                   pretrained_weights="IMAGENET1K_V1"):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(mode, pretrained_weights).to(device)
    optimizer = make_optimizer(model, mode, lr, name=name)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device))
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_state = -1.0, None
    start = time.time()
    for _ in range(epochs):
        tl, ta = run_epoch(model, loaders["train"], loss_fn, device, optimizer)
        vl, va = run_epoch(model, loaders["val"], loss_fn, device)
        for k, v in zip(history, (tl, ta, vl, va)):
            history[k].append(v)
        if va > best_acc:  # val 정확도가 가장 높은 epoch의 가중치를 기억
            best_acc, best_state = va, copy.deepcopy(model.state_dict())
    return {"history": history, "val_acc_best": best_acc,
            "seconds": time.time() - start, "state_dict": best_state}
