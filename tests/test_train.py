import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from fp.train import build_model, make_optimizer, run_experiment  # noqa: E402


def fake_loaders():
    x = torch.randn(16, 3, 32, 32)
    y = torch.arange(16) % 7
    dl = DataLoader(TensorDataset(x, y), batch_size=8)
    return {"train": dl, "val": dl}


def test_feature_mode_freezes_backbone():
    m = build_model("feature", pretrained_weights=None)
    for n, p in m.named_parameters():
        assert p.requires_grad == n.startswith("fc.")
    assert m.fc.out_features == 7


def test_finetune_backbone_lr_smaller():
    m = build_model("finetune", pretrained_weights=None)
    opt = make_optimizer(m, "finetune", lr=1e-2, backbone_lr_ratio=0.1)
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-3)
    assert opt.param_groups[1]["lr"] == pytest.approx(1e-2)


def test_scratch_has_no_pretrained():
    # scratch는 weights=None 경로라 다운로드 없이 만들어지고 전부 학습 대상이다
    m = build_model("scratch")
    assert all(p.requires_grad for p in m.parameters())
    assert m.fc.out_features == 7


def test_run_experiment_returns_history():
    res = run_experiment("scratch", fake_loaders(), torch.ones(7), epochs=2,
                         lr=1e-3, device="cpu")
    for k in ("train_loss", "train_acc", "val_loss", "val_acc"):
        assert len(res["history"][k]) == 2
    assert {"val_acc_best", "seconds", "state_dict"} <= res.keys()


def test_feature_mode_keeps_backbone_bn_stats():
    m = build_model("feature", pretrained_weights=None)
    before = m.bn1.running_mean.clone()
    run_experiment("feature", fake_loaders(), torch.ones(7), 1, 1e-2, pretrained_weights=None, device="cpu")
    # run_experiment builds its own model; check run_epoch on m directly
    from fp.train import run_epoch
    run_epoch(m, fake_loaders()["train"], torch.nn.CrossEntropyLoss(), "cpu", make_optimizer(m, "feature", 1e-2))
    assert torch.equal(m.bn1.running_mean, before)
