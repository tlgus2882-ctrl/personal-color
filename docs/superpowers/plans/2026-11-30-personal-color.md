# 퍼스널 컬러 진단 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 얼굴 사진 한 장 → 7클래스 분할 → 부위별 LAB 대표색 → 특징 4개 → 규칙 판정(4계절 + 근거 + 확신도 + 팔레트). 분할 모델의 세 가지 학습 조건 비교 실험까지 포함한다.

**Architecture:** 순수 함수 위주의 작은 파이썬 패키지 `pc/`가 모든 로직을 담고, pytest로 CPU에서 테스트한다. Colab 노트북 3개는 `pc/`를 import해서 데이터 준비, 학습 비교, 임계값·데모만 수행한다. 노트북에는 로직을 두지 않는다.

**Tech Stack:** Python 3.10+, PyTorch, torchvision (`lraspp_mobilenet_v3_large`), OpenCV (Haar 얼굴 검출, LAB 변환, 침식), scikit-learn (KMeans), Pillow, matplotlib, pytest

**Spec:** `docs/2026-11-30-personal-color-design.md` 와 `docs/adr/0001`~`0006` (경로는 `personal_color/` 기준). 둘 다 읽는다. 충돌하면 ADR이 이긴다 (아래 첫 줄).

## Global Constraints

- **ADR 우선:** 설계 문서 §5의 "평가용 사진으로 한 번 조정"과 §6의 "정답 사진 20~50장 정확도·혼동행렬"은 ADR-0004/0006으로 대체되었다. 임계값은 테스트셋 중앙값 그대로 쓰고, 진단 정확도는 측정하지 않는다. 정량 평가는 분할(mIoU)에만 한다.
- 클래스: `0 배경 / 1 피부(skin+nose) / 2 머리카락 / 3 눈 / 4 눈썹 / 5 입술 / 6 기타`. 칠하는 순서: 기타 → 피부 → 머리 → 눈썹 → 눈 → 입술.
- 기타(6) = `eye_g, l_ear, r_ear, mouth, hat, ear_r, neck_l, neck, cloth`. 피부(1) = `skin, nose`. 눈(3) = `l_eye, r_eye`. 눈썹(4) = `l_brow, r_brow`. 입술(5) = `u_lip, l_lip`. 머리(2) = `hair`.
- 입력 크기 256×256. 마스크는 nearest 보간.
- 분할: 학습 5,000 / 검증 1,000 / 테스트 1,000. `np.random.default_rng(42).permutation(30000)`의 앞 7,000개를 순서대로 자른다.
- 모델: `torchvision.models.segmentation.lraspp_mobilenet_v3_large(weights=None, weights_backbone=..., num_classes=7)`. MobileNet은 T4에서 학습을 5회 이상 돌리기 위해 고른다.
- 세 조건 `scratch` / `feature` / `finetune`. 같은 데이터, 같은 epoch(`EPOCHS=15`), 배치 16, CrossEntropyLoss. 기본 optimizer는 Adam lr 1e-3. finetune에서는 백본 lr을 head lr의 0.1배로 둔다.
- 추가 튜닝(최고 조건에서): `adam 1e-3`(기본), `adam 3e-4`, `sgd 1e-2 momentum 0.9`.
- mIoU = 배경을 포함한 7클래스 IoU의 nanmean. 클래스별 IoU도 함께 보고한다.
- LAB은 실제 단위로 쓴다 (L* 0~100, a*/b* 대략 −128~127). 변환은 반드시 float32 [0,1] RGB 입력으로 `cv2.cvtColor(..., cv2.COLOR_RGB2LAB)`를 쓴다. uint8 입력은 스케일된 값이 나오므로 금지한다.
- 대표색: 침식 후 LAB 픽셀에 `KMeans(n_clusters=3, n_init=3, random_state=0)`을 돌리고 가장 큰 군집의 중심을 쓴다. 부위별 (침식 px, 최소 픽셀): 피부 (3, 500), 머리 (3, 300), 눈 (1, 20). 눈은 침식 후 L* 하위 50% 픽셀만 쓴다. 최소 미만이면 `None`("측정 불가")이다.
- 특징: `b=피부 b*`, `L=피부 L*`, `C=√(a*²+b*²)`, `h=atan2(b*,a*)`(도, 보조), `contrast = 피부 L* − min(머리 L*, 눈 L*)`. 둘 중 하나만 있으면 그 값을 쓰고, 둘 다 없으면 `None`이다.
- **`s`의 해석 (작성자 판단, 사용자 확인 필요):** ADR의 `/s`는 특징별 강건 척도 `s_x = max(IQR(x)/1.349, 1e-3)`로 둔다 (0으로 나누기 방지). 공통 `s` 하나면 L*(범위가 넓음)이 C*를 압도한다. 이 선택은 판정 결과를 바꾼다.
- 규칙: `b ≥ T_warm` → 웜. 웜 점수 = `(L−T_L)/s_L + (C−T_C)/s_C`, 0 이상이면 봄 아니면 가을. 쿨 점수 = `(contrast−T_D)/s_D + (C−T_C)/s_C`, 0 이상이면 겨울 아니면 여름. contrast가 None이면 쿨 점수는 C 항만 쓰고, 근거에 "측정 불가"를 적는다.
- 확신도: `margin = min(|b−T_warm|/s_b, |점수|)`. `margin ≥ 1.0` 높음, `≥ 0.4` 보통, 그 외 낮음.
- 임계값은 **테스트셋 1,000장에 최고 모델의 예측 마스크**로 특징을 뽑아 중앙값을 낸다. 보정 on/off마다 따로 저장한다 (`thresholds_wb_on.json`, `thresholds_wb_off.json`). 파이프라인은 자기 모드에 맞는 파일을 쓴다. CelebA-HQ 이미지는 배경이 포함된 원본이므로 gray-world 계수를 그 이미지 전체에서 추정한다.
- 보정 순서 (ADR-0005): 검출 → 원본 전체에서 gray-world 계수 → 크롭 → 크롭에 계수 적용. 계수는 `[0.5, 2.0]`으로 자르고, 적용 결과는 `[0,255]`로 자른다.
- 계절 키: `spring / summer / autumn / winter`. 표시명: `봄 웜 / 여름 쿨 / 가을 웜 / 겨울 쿨`. 팔레트는 계절당 hex 6~8개 하드코딩이며 색 선택은 빌더 재량이다.
- 근거 문장: 판정에 쓴 축마다 1줄이고, 각 줄에 측정값과 기준값을 소수 1자리로 넣는다. 문구는 빌더 재량이다.
- CelebAMask-HQ는 비상업 연구 용도다. 데이터와 가중치를 저장소에 커밋하지 않는다 (`.gitignore`).

## Review Focus

1. **얼굴이 없거나 여러 명인 사진.** 한 명인데 Haar가 중복 박스를 낼 때는 정상 진행해야 한다. 0명이거나 실제로 여러 명이면 `FaceError`와 한국어 메시지를 낸다. (Task 7)
2. **머리를 모자로 가렸거나 눈이 작게 찍힌 사진.** 해당 대표색이 `None`이 되고, 크래시 없이 contrast를 대체 계산하거나 "측정 불가" 근거를 낸다. 피부까지 없으면 계절 대신 `season=None`과 사유를 낸다. (Task 5, 6)
3. **휴대폰 사진의 EXIF 회전, RGBA PNG, 흑백 이미지.** `load_image`가 회전을 바로잡고 3채널 RGB uint8로 바꾼다. (Task 5)
4. **한 가지 색으로 치우친 배경 (예: 노란 벽).** gray-world 계수가 폭주하지 않고(클립) uint8이 넘치지 않는다. (Task 5)
5. **얼굴이 이미지 가장자리에 붙은 사진.** 여백 포함 정사각 크롭이 이미지 밖으로 나가면 패딩해서 정사각을 유지한다. (Task 7)

---

## File Structure

```
personal_color/
  requirements.txt  .gitignore  README.md
  pc/__init__.py
  pc/labels.py     # 부위 마스크 → 클래스 맵
  pc/data.py       # 분할 id, 전처리, Dataset
  pc/model.py      # 모델 생성, 모드별 동결, optimizer
  pc/train.py      # 학습 루프, IoU 지표
  pc/color.py      # 이미지 로드, gray-world, LAB, 대표색
  pc/rules.py      # 특징, 임계값, 판정, 팔레트, 근거
  pc/face.py       # 얼굴 검출 + 정사각 크롭
  pc/pipeline.py   # 전체 파이프라인, 결과 그림
  tests/test_*.py  # 모듈별 1파일
  notebooks/01_prepare_data.ipynb  02_train_compare.ipynb  03_diagnose_demo.ipynb
  samples/         # 본인·지인 사진 (gitignore)
```

---

### Task 1: 프로젝트 뼈대 + 라벨 변환

**Files:**
- Create: `requirements.txt`, `.gitignore`, `pc/__init__.py`, `pc/labels.py`, `tests/test_labels.py`

**Interfaces:**
- Produces: `CLASS_NAMES: list[str]` (7개, 인덱스 순), `PART_TO_CLASS: dict[str,int]`, `PAINT_ORDER: list[int] = [6,1,2,4,3,5]`, `merge_masks(part_masks: dict[str, np.ndarray]) -> np.ndarray` (HxW uint8. 입력은 부위명 → bool/0·255 배열. 없는 부위는 키가 없다.)

- [ ] **Step 1: 환경 준비**

`git init`. `requirements.txt`: `torch>=2.1 torchvision>=0.16 opencv-python-headless>=4.8 scikit-learn>=1.3 numpy pillow matplotlib pytest`. `.gitignore`: `data/ weights/ samples/ outputs/ .venv/ __pycache__/ *.pt`.
Run: `python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python -c "import torch, torchvision, cv2, sklearn; print('ok')"`
Expected: `ok`. 로컬 Python 3.9에는 패키지가 없다. `python3.11`이 없으면 `brew install python@3.11`으로 설치한다. 로컬 설치가 막히면 같은 테스트를 Colab에서 `!pytest`로 돌린다.

- [ ] **Step 2: 실패하는 테스트 작성** (`tests/test_labels.py`)

```python
def m(*cells, shape=(4,4)):
    a = np.zeros(shape, bool)
    for r, c in cells: a[r, c] = True
    return a

def test_nose_is_skin_and_neck_is_other():
    out = merge_masks({"nose": m((0,0)), "neck": m((1,1))})
    assert out[0,0] == 1 and out[1,1] == 6 and out[3,3] == 0

def test_small_parts_painted_over_large():
    # 눈·입술이 피부 위에, 머리가 기타(모자) 위에 남아야 한다
    full = np.ones((4,4), bool)
    out = merge_masks({"skin": full, "l_eye": m((0,0)), "u_lip": m((0,1)),
                       "hat": m((2,2)), "hair": m((2,2))})
    assert out[0,0] == 3 and out[0,1] == 5 and out[2,2] == 2 and out[3,3] == 1

def test_missing_parts_and_255_masks():
    out = merge_masks({"hair": m((0,0)).astype(np.uint8) * 255})
    assert out.dtype == np.uint8 and out[0,0] == 2 and out.sum() == 2

def test_class_tables():
    assert CLASS_NAMES[3] == "eye" and len(CLASS_NAMES) == 7
    assert len(PART_TO_CLASS) == 18
```

- [ ] **Step 3: 실패 확인**: `.venv/bin/pytest tests/test_labels.py -v` → FAIL (import error)
- [ ] **Step 4: `pc/labels.py` 구현.** PAINT_ORDER 순서대로 해당 클래스 부위의 `mask > 0`을 덮어쓴다.
- [ ] **Step 5: 통과 확인**: 같은 명령 → 4 passed
- [ ] **Step 6: Commit**: `git add -A && git commit -m "feat: project scaffold and 7-class label merge"`

---

### Task 2: 데이터 분할·전처리·Dataset

**Files:**
- Create: `pc/data.py`, `tests/test_data.py`, `notebooks/01_prepare_data.ipynb`

**Interfaces:**
- Consumes: `merge_masks`, `PART_TO_CLASS` (Task 1)
- Produces:
  - `split_ids(n_total=30000, seed=42, sizes=(5000,1000,1000)) -> dict[str, list[int]]` (키 `train/val/test`)
  - `part_paths(root: Path, idx: int) -> dict[str, Path]`: 존재하는 파일만 담는다. 레이아웃은 `root/CelebAMask-HQ-mask-anno/{idx//2000}/{idx:05d}_{part}.png`, 이미지는 `root/CelebA-HQ-img/{idx}.jpg`.
  - `preprocess_one(root: Path, idx: int, out_dir: Path, split: str) -> None`: `out_dir/{split}/img/{idx}.png`(256, area 보간)와 `out_dir/{split}/mask/{idx}.png`(256, nearest)를 쓴다.
  - `FaceSegDataset(dir: Path, split: str, augment: bool=False)`: `__getitem__` → `(float32 tensor 3×256×256, ImageNet mean/std 정규화; int64 tensor 256×256)`. augment면 p=0.5 좌우 반전만 한다. 클래스가 좌우를 합쳤으므로 라벨 교환은 필요 없다.
  - `IMAGENET_MEAN`, `IMAGENET_STD` 상수 (pipeline에서도 사용)

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_split_is_disjoint_fixed_and_sized():
    a, b = split_ids(), split_ids()
    assert a == b and [len(a[k]) for k in ("train","val","test")] == [5000,1000,1000]
    assert not set(a["train"]) & set(a["test"])

def test_preprocess_and_dataset_roundtrip(tmp_path):
    # 가짜 CelebAMask-HQ: 1024 이미지 1장, 512 마스크 hair + skin (nose 파일 없음)
    # make_fake_celeba(root, idx): 이 테스트 파일에 정의하는 헬퍼. 1024 RGB jpg 1장과
    # 512 hair/skin 마스크 PNG를 실제 레이아웃(폴더 idx//2000)으로 쓴다.
    make_fake_celeba(tmp_path / "raw", idx=2001)
    preprocess_one(tmp_path / "raw", 2001, tmp_path / "proc", "train")
    ds = FaceSegDataset(tmp_path / "proc", "train")
    x, y = ds[0]
    assert x.shape == (3,256,256) and x.dtype == torch.float32
    assert y.shape == (256,256) and y.dtype == torch.int64
    assert set(y.unique().tolist()) <= {0,1,2}

def test_part_paths_skips_missing(tmp_path):
    make_fake_celeba(tmp_path, idx=5)
    assert set(part_paths(tmp_path, 5)) == {"hair", "skin"}
```

- [ ] **Step 2: 실패 확인**: `.venv/bin/pytest tests/test_data.py -v` → FAIL
- [ ] **Step 3: `pc/data.py` 구현** (위 시그니처대로)
- [ ] **Step 4: 통과 확인** → 3 passed
- [ ] **Step 5: `notebooks/01_prepare_data.ipynb` 작성.** 셀 순서는 다음과 같다.
  1. Drive 마운트, `sys.path.insert(0, "/content/drive/MyDrive/personal_color")`, `pip install -r requirements.txt`
  2. CelebAMask-HQ 압축 해제 (Drive → `/content/raw`)
  3. **레이아웃 확인:** `assert (root/"CelebA-HQ-img/0.jpg").exists()`, `assert (root/"CelebAMask-HQ-mask-anno/0/00000_skin.png").exists()`. 깨지면 `part_paths`를 실제 레이아웃에 맞게 고친다.
  4. `split_ids()`의 7,000장에 `preprocess_one` → `/content/drive/MyDrive/pc_data/processed`
  5. 확인용 그림: 이미지 4장 + 클래스 맵 컬러 오버레이
- [ ] **Step 6: 노트북 실행 확인 (Colab).** 각 split의 img/mask 수가 5000/1000/1000이고, 오버레이에서 눈·입술이 피부 위에 보인다.
- [ ] **Step 7: Commit**: `git commit -am "feat: CelebAMask-HQ split, preprocessing, dataset"` (새 파일은 `git add` 먼저)

---

### Task 3: 모델 생성 + 모드별 동결 + optimizer

**Files:**
- Create: `pc/model.py`, `tests/test_model.py`

**Interfaces:**
- Produces:
  - `MODES = ("scratch", "feature", "finetune")`
  - `build_model(mode: str) -> nn.Module`: scratch는 `weights_backbone=None`, 나머지는 `MobileNet_V3_Large_Weights.IMAGENET1K_V1`. feature면 `model.backbone`의 모든 파라미터를 `requires_grad=False`로 둔다. 모드를 모르면 `ValueError`.
  - `set_train_mode(model, mode: str) -> None`: `model.train()`을 호출하고, feature면 이어서 `model.backbone.eval()`을 호출한다 (BN running stats 고정).
  - `make_optimizer(model, mode: str, name: str="adam", lr: float=1e-3) -> torch.optim.Optimizer`: `requires_grad`인 파라미터만 넣는다. finetune이면 그룹 2개(`backbone: lr*0.1`, `classifier: lr`)를 만든다. `name ∈ {"adam","sgd"}`이고, sgd는 `momentum=0.9`.
  - `predict_mask(model, x: Tensor[B,3,H,W]) -> Tensor[B,H,W] int64`: eval + no_grad + `out["out"].argmax(1)`

- [ ] **Step 1: 실패하는 테스트 작성** (백본 가중치 다운로드 약 20MB 필요)

```python
def test_output_shape():
    m = build_model("scratch").eval()
    assert m(torch.randn(2,3,256,256))["out"].shape == (2,7,256,256)

def test_feature_mode_freezes_backbone_and_bn():
    m = build_model("feature")
    assert not any(p.requires_grad for p in m.backbone.parameters())
    bn = next(x for x in m.backbone.modules() if isinstance(x, nn.BatchNorm2d))
    before = bn.running_mean.clone()
    opt = make_optimizer(m, "feature")
    set_train_mode(m, "feature")
    loss = m(torch.randn(2,3,64,64))["out"].mean(); loss.backward(); opt.step()
    assert torch.equal(bn.running_mean, before)

def test_finetune_param_groups():
    opt = make_optimizer(build_model("finetune"), "finetune", "adam", 1e-3)
    assert sorted(g["lr"] for g in opt.param_groups) == pytest.approx([1e-4, 1e-3])

def test_sgd_momentum_and_bad_mode():
    opt = make_optimizer(build_model("scratch"), "scratch", "sgd", 1e-2)
    assert opt.param_groups[0]["momentum"] == 0.9
    with pytest.raises(ValueError): build_model("nope")
```

- [ ] **Step 2: 실패 확인**: `.venv/bin/pytest tests/test_model.py -v` → FAIL
- [ ] **Step 3: `pc/model.py` 구현**
- [ ] **Step 4: 통과 확인** → 4 passed
- [ ] **Step 5: Commit**: `feat: segmentation model with scratch/feature/finetune modes`

---

### Task 4: 학습 루프 + IoU 지표

**Files:**
- Create: `pc/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: `set_train_mode`, `predict_mask` (Task 3)
- Produces:
  - `confusion(pred: Tensor, target: Tensor, n: int=7) -> np.ndarray[n,n]` (행=정답, 열=예측)
  - `iou_from_confusion(conf: np.ndarray) -> np.ndarray[n]`: 정답과 예측 모두에 없는 클래스는 NaN
  - `evaluate(model, loader, device) -> dict`: `{"loss": float, "iou": list[float], "miou": float}` (miou = nanmean)
  - `train_model(model, mode, train_loader, val_loader, optimizer, epochs, device) -> dict`: `{"train_loss": [..], "val_loss": [..], "val_miou": [..], "seconds": float, "test": None}`. epoch마다 `set_train_mode`를 호출한다.

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_iou_known_case():
    pred = torch.tensor([[0,0,1,1]]); tgt = torch.tensor([[0,1,1,1]])
    iou = iou_from_confusion(confusion(pred, tgt, n=3))
    assert iou[0] == pytest.approx(1/2) and iou[1] == pytest.approx(2/3)
    assert np.isnan(iou[2])

def test_train_model_runs_and_records(tmp_path):
    x = torch.randn(4,3,64,64); y = torch.randint(0,7,(4,64,64))
    dl = DataLoader(TensorDataset(x, y), batch_size=2)
    m = build_model("scratch"); opt = make_optimizer(m, "scratch")
    h = train_model(m, "scratch", dl, dl, opt, epochs=2, device="cpu")
    assert len(h["train_loss"]) == len(h["val_miou"]) == 2 and h["seconds"] > 0
```

- [ ] **Step 2: 실패 확인**: `.venv/bin/pytest tests/test_train.py -v` → FAIL
- [ ] **Step 3: `pc/train.py` 구현.** loss는 `nn.CrossEntropyLoss()`이고 `model(x)["out"]`에 건다.
- [ ] **Step 4: 통과 확인** → 2 passed
- [ ] **Step 5: Commit**: `feat: training loop and IoU metrics`

---

### Task 5: 이미지 로드·gray-world·LAB·대표색

**Files:**
- Create: `pc/color.py`, `tests/test_color.py`

**Interfaces:**
- Produces:
  - `load_image(path) -> np.ndarray` (HxWx3 uint8 RGB): `ImageOps.exif_transpose` 후 `.convert("RGB")`
  - `gray_world_gains(img: uint8 RGB) -> np.ndarray[3]`: `mean(all)/mean(channel)`, `[0.5, 2.0]`로 클립
  - `apply_gains(img: uint8, gains) -> uint8`: 곱한 뒤 `[0,255]`로 클립
  - `to_lab(img: uint8 RGB) -> np.ndarray float32 HxWx3` (실제 단위, Global Constraints 참고)
  - `PART_PARAMS = {"skin": (1, 3, 500), "hair": (2, 3, 300), "eye": (3, 1, 20)}` (클래스, 침식 px, 최소 픽셀)
  - `representative_color(lab: HxWx3, mask: HxW uint8 클래스맵, part: str) -> np.ndarray[3] | None`: `cv2.erode`(3×3 커널, 반복 = 침식 px) → 픽셀 수 확인 → eye면 L* 하위 50% → KMeans → 최대 군집 중심

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_lab_units():
    assert to_lab(np.full((1,1,3),255,np.uint8))[0,0] == pytest.approx([100,0,0], abs=0.5)
    assert to_lab(np.array([[[255,0,0]]],np.uint8))[0,0] == pytest.approx([53.2,80.1,67.2], abs=1)

def test_load_image_rgba_gray_exif(tmp_path):
    Image.new("RGBA",(4,2),(10,20,30,0)).save(tmp_path/"a.png")
    Image.new("L",(4,2),128).save(tmp_path/"g.png")
    im = Image.new("RGB",(4,2)); exif = im.getexif(); exif[0x0112] = 6   # 90° 회전
    im.save(tmp_path/"r.jpg", exif=exif)
    assert load_image(tmp_path/"a.png").shape == (2,4,3)
    assert load_image(tmp_path/"g.png").shape == (2,4,3)
    assert load_image(tmp_path/"r.jpg").shape == (4,2,3)

def test_gray_world_clipped_on_single_color_background():
    yellow = np.zeros((10,10,3),np.uint8); yellow[...,0] = yellow[...,1] = 250; yellow[...,2] = 5
    g = gray_world_gains(yellow)
    assert g.min() >= 0.5 and g.max() <= 2.0
    out = apply_gains(yellow, g)
    assert out.dtype == np.uint8 and out.max() <= 255

def test_representative_ignores_shadow_and_none_when_small():
    lab = np.zeros((64,64,3),np.float32); lab[...] = [70,10,20]
    lab[:8] = [20,5,5]                          # 그림자 소수 군집
    mask = np.ones((64,64),np.uint8)            # 전부 피부
    assert representative_color(lab, mask, "skin") == pytest.approx([70,10,20], abs=0.5)
    tiny = np.zeros((64,64),np.uint8); tiny[:3,:3] = 2
    assert representative_color(lab, tiny, "hair") is None

def test_eye_uses_dark_half():
    lab = np.zeros((20,20,3),np.float32); lab[...,0] = 90   # 흰자
    lab[:, :10, 0] = 30                                       # 눈동자
    mask = np.full((20,20),3,np.uint8)
    assert representative_color(lab, mask, "eye")[0] == pytest.approx(30, abs=1)
```

- [ ] **Step 2: 실패 확인**: `.venv/bin/pytest tests/test_color.py -v` → FAIL
- [ ] **Step 3: `pc/color.py` 구현**
- [ ] **Step 4: 통과 확인** → 5 passed
- [ ] **Step 5: Commit**: `feat: image loading, gray-world, LAB, representative color`

---

### Task 6: 특징·임계값·판정 규칙

**Files:**
- Create: `pc/rules.py`, `tests/test_rules.py`

**Interfaces:**
- Produces:
  - `@dataclass Features: b, L, C, h: float; contrast: float | None`
  - `compute_features(skin, hair, eye: np.ndarray[3] | None) -> Features | None` (피부가 None이면 None)
  - `@dataclass Thresholds: T_warm, T_L, T_C, T_D, s_b, s_L, s_C, s_D: float`, `.to_json(path)`, `Thresholds.from_json(path)`
  - `fit_thresholds(feats: list[Features]) -> Thresholds`: 중앙값과 `IQR/1.349`. contrast는 None을 빼고 계산한다.
  - `@dataclass Diagnosis: season: str | None; label: str; undertone: str | None; confidence: str | None; score: float | None; reasons: list[str]; palette: list[str]`
  - `diagnose(f: Features | None, th: Thresholds) -> Diagnosis`: f가 None이면 `season=None`, `reasons=["피부 영역이 부족해 측정 불가"]`
  - `SEASON_LABEL: dict[str,str]`, `PALETTES: dict[str, list[str]]`

- [ ] **Step 1: 실패하는 테스트 작성**

```python
TH = Thresholds(T_warm=15, T_L=65, T_C=20, T_D=35, s_b=3, s_L=5, s_C=3, s_D=10)
def F(b=18, L=70, C=22, contrast=40): return Features(b=b, L=L, C=C, h=60, contrast=contrast)

@pytest.mark.parametrize("f,season", [
    (F(), "spring"), (F(L=55, C=17), "autumn"),
    (F(b=10, contrast=50, C=22), "winter"), (F(b=10, contrast=20, C=17), "summer")])
def test_four_seasons(f, season):
    d = diagnose(f, TH)
    assert d.season == season and d.label == SEASON_LABEL[season]
    assert 6 <= len(d.palette) <= 8 and len(d.reasons) >= 2

def test_boundary_is_warm_and_low_confidence():
    d = diagnose(F(b=15), TH)
    assert d.undertone == "warm" and d.confidence == "낮음"

def test_confidence_high_far_from_boundaries():
    assert diagnose(F(b=30, L=90, C=30), TH).confidence == "높음"

def test_contrast_unmeasurable_cool():
    d = diagnose(F(b=10, contrast=None, C=25), TH)
    assert d.season == "winter" and any("측정 불가" in r for r in d.reasons)

def test_no_skin():
    assert compute_features(None, None, None) is None
    d = diagnose(None, TH); assert d.season is None and "측정 불가" in d.reasons[0]

def test_contrast_fallback():
    f = compute_features(np.array([70,10,20.]), None, np.array([30,0,0.]))
    assert f.contrast == pytest.approx(40) and f.C == pytest.approx(22.36, abs=0.01)
    assert compute_features(np.array([70,10,20.]), None, None).contrast is None

def test_fit_thresholds_medians(tmp_path):
    th = fit_thresholds([F(b=b, contrast=None if b == 3 else 30) for b in (1,2,3,4,5)])
    assert th.T_warm == 3 and th.T_D == 30
    th.to_json(tmp_path/"t.json"); assert Thresholds.from_json(tmp_path/"t.json") == th
```

- [ ] **Step 2: 실패 확인**: `.venv/bin/pytest tests/test_rules.py -v` → FAIL
- [ ] **Step 3: `pc/rules.py` 구현.** 규칙과 확신도는 Global Constraints 그대로 구현한다. 근거는 웜/쿨 1줄과 판정에 쓴 축(봄·가을은 명도·채도, 겨울·여름은 대비·채도)마다 1줄씩이다.
- [ ] **Step 4: 통과 확인** → 10 passed
- [ ] **Step 5: Commit**: `feat: color features, median thresholds, season rules`

---

### Task 7: 얼굴 검출·크롭 + 전체 파이프라인

**Files:**
- Create: `pc/face.py`, `pc/pipeline.py`, `tests/test_face.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: Task 2 `IMAGENET_MEAN/STD`, Task 3 `predict_mask`, Task 5 전부, Task 6 `compute_features`, `diagnose`, `Thresholds`
- Produces:
  - `class FaceError(Exception)`
  - `filter_boxes(boxes: list[tuple[int,int,int,int]]) -> list[...]` (x,y,w,h): 가장 큰 박스를 남긴다. 나머지는 넓이가 최대의 25% 이상이고 남긴 박스와 겹치지 않을 때만 남긴다.
  - `detect_face(img: uint8 RGB) -> tuple[int,int,int,int]`: Haar `haarcascade_frontalface_default.xml`, `scaleFactor=1.1, minNeighbors=5, minSize=10% of min(H,W)` → `filter_boxes`. 0개면 `FaceError("얼굴을 찾지 못했습니다")`, 2개 이상이면 `FaceError("얼굴이 여러 개입니다")`.
  - `square_crop(img, box, margin=0.4) -> np.ndarray`: 박스 중심, 한 변 = `max(w,h)*(1+2*margin)`. 이미지 밖은 `cv2.BORDER_REPLICATE`로 패딩한다. 정사각 출력.
  - `@dataclass Extraction: mask: np.ndarray; colors: dict[str, np.ndarray | None]; features: Features | None`
  - `extract(crop: uint8 RGB, model, device="cpu") -> Extraction`: 256 리사이즈 → 정규화 → `predict_mask` → `to_lab` → `representative_color` ×3 → `compute_features`
  - `@dataclass Result: crop: np.ndarray; extraction: Extraction; diagnosis: Diagnosis`
  - `run(img: uint8 RGB, model, th: Thresholds, white_balance=True, device="cpu") -> Result`: 순서는 ADR-0005대로 detect → gains(원본) → crop → apply
  - `show_result(r: Result, title="") -> matplotlib Figure`: 원본 크롭 | 마스크 오버레이 | 대표색 칩 3개 | 계절·확신도·근거·팔레트

- [ ] **Step 1: 실패하는 테스트 작성**

```python
def test_filter_boxes_drops_duplicates_and_tiny():
    assert filter_boxes([(10,10,100,100), (20,20,90,90), (300,0,20,20)]) == [(10,10,100,100)]
    assert len(filter_boxes([(0,0,100,100), (200,0,90,90)])) == 2

def test_detect_face_errors(monkeypatch):
    with pytest.raises(FaceError): detect_face(np.zeros((200,200,3),np.uint8))
    monkeypatch.setattr(face, "_raw_boxes", lambda img: [(0,0,50,50),(100,0,50,50)])
    with pytest.raises(FaceError, match="여러"): detect_face(np.zeros((200,200,3),np.uint8))

def test_square_crop_at_edge_pads():
    img = np.random.randint(0,255,(100,200,3),np.uint8)
    c = square_crop(img, (0,0,60,60))
    assert c.shape[0] == c.shape[1] == 108

def test_run_calls_gains_on_full_image(monkeypatch):     # tests/test_pipeline.py
    img = np.random.randint(0,255,(300,300,3),np.uint8)
    seen = {}
    monkeypatch.setattr(pipeline, "detect_face", lambda im: (100,100,80,80))
    monkeypatch.setattr(pipeline, "gray_world_gains", lambda im: seen.setdefault("shape", im.shape) and np.ones(3))
    r = run(img, build_model("scratch").eval(), TH)
    assert seen["shape"] == (300,300,3) and r.extraction.mask.shape == (256,256)
    assert isinstance(r.diagnosis, Diagnosis)              # 마스크가 엉망이어도 크래시 없음
```

`_raw_boxes(img) -> list[box]`는 Haar 호출만 감싼 내부 함수다. 테스트에서 바꿔 끼우기 위해 둔다.

- [ ] **Step 2: 실패 확인**: `.venv/bin/pytest tests/test_face.py tests/test_pipeline.py -v` → FAIL
- [ ] **Step 3: `pc/face.py`, `pc/pipeline.py` 구현**
- [ ] **Step 4: 통과 확인** → 4 passed. 전체 `.venv/bin/pytest -q`도 통과해야 한다.
- [ ] **Step 5: 수동 확인.** 본인 사진 1장으로 `show_result(run(load_image(p), build_model("scratch").eval(), TH))`을 돌려 그림이 뜨는지 본다. 학습 전이라 결과 내용은 무의미하다.
- [ ] **Step 6: Commit**: `feat: face detection, crop, full diagnosis pipeline`

---

### Task 8: 학습 비교 실험 노트북 (Colab)

**Files:**
- Create: `notebooks/02_train_compare.ipynb`

**Interfaces:**
- Consumes: `FaceSegDataset`, `build_model`, `make_optimizer`, `train_model`, `evaluate`, `MODES`
- Produces (Drive `pc_data/`): `weights/{run}.pt` (state_dict), `results/{run}.json` (history + `test` 결과), `results/best.txt` (최고 run 이름). run 이름은 `scratch`, `feature`, `finetune`, `{best_mode}_adam3e-4`, `{best_mode}_sgd1e-2`.

- [ ] **Step 1: 셀 작성.** Task 2의 마운트 셀 → processed 데이터를 `/content`로 복사(속도) → DataLoader(train은 augment=True, `batch_size=16, num_workers=2, shuffle=True`) → `for mode in MODES:` 학습(`EPOCHS=15`, Adam 1e-3) → 테스트셋 `evaluate` → 저장. run 하나가 끝날 때마다 저장해서 Colab 끊김에 대비하고, 결과 json이 이미 있는 run은 건너뛴다.
- [ ] **Step 2: 추가 튜닝 셀.** 테스트 mIoU 최고 모드에서 `adam 3e-4`, `sgd 1e-2`를 같은 EPOCHS로 돌린다. 기본 `adam 1e-3`은 이미 있으므로 재사용한다.
- [ ] **Step 3: 발표용 산출물 셀** (`outputs/`에 png 저장)
  - 세 조건 학습/검증 loss 곡선 1장, 검증 mIoU 곡선 1장
  - 비교표: run × (7개 클래스 IoU, mIoU, 학습 시간 분) → `outputs/compare.csv` + 표시
  - optimizer 비교표 (최고 모드 3개 run)
  - 테스트 이미지 4장 × (정답 | scratch | feature | finetune) 마스크 그리드
- [ ] **Step 4: 실행 확인.** 5개 run의 json과 pt가 있고, 비교표에 NaN 없이 7개 IoU가 나온다. 결과가 기대(finetune > feature > scratch)와 달라도 그대로 기록한다.
- [ ] **Step 5: Commit** (노트북만, 출력은 지움): `feat: transfer learning comparison notebook`

---

### Task 9: 임계값·분포·진단 데모 노트북 (Colab)

**Files:**
- Create: `notebooks/03_diagnose_demo.ipynb`, `README.md`

**Interfaces:**
- Consumes: `results/best.txt`, `weights/*.pt`, Task 5~7 전부, `fit_thresholds`, `Thresholds.from_json`
- Produces: `pc_data/thresholds_wb_on.json`, `pc_data/thresholds_wb_off.json`, `outputs/*.png`

- [ ] **Step 1: 임계값 셀.** best 모델로 테스트셋 1,000장(256 전처리본)을 처리한다. `wb in (True, False)` 각각에 대해, 켜면 `apply_gains(img, gray_world_gains(img))`(이미지 전체 기준)를 적용하고 `extract` → `fit_thresholds` → json 저장. `features is None`인 장 수도 출력한다.
- [ ] **Step 2: 분포 셀.** 특징 4개 히스토그램 + 중앙값 세로선(WB on 기준) 1장, 테스트셋 `diagnose` 결과 계절 분포 막대 1장.
- [ ] **Step 3: 데모 셀.** `samples/`의 본인·지인 사진 5~10장을 `run(..., white_balance=True)` → `show_result` → `outputs/demo_{name}.png`로 저장한다. `FaceError`는 사진 이름과 메시지를 출력하고 넘어간다.
- [ ] **Step 4: 마스크 정성 점검 셀.** 같은 샘플의 마스크 오버레이만 그리드로 모아 한국인 얼굴 분할 품질을 눈으로 확인하는 그림 1장.
- [ ] **Step 5: 보정 비교 셀.** 샘플 각각을 WB on(on 임계값)과 off(off 임계값)로 돌린 계절/확신도 표 + 크롭 전후 그림 1장. off가 더 그럴듯하면 데모 기본값을 off로 바꾸고 README에 적는다 (ADR-0005).
- [ ] **Step 6: 세 모델 진단 비교 셀.** 샘플 3장 × (scratch | feature | finetune): 마스크, 대표색 칩, 진단을 나란히 그린 그림 1장 (ADR-0003).
- [ ] **Step 7 (선택): 안정성 셀.** 같은 사람의 다른 조명 사진이 `samples/stability/`에 있으면 WB on/off별 계절 일치 여부 표.
- [ ] **Step 8: README.md.** Colab 실행 순서(Drive에 `personal_color/` 폴더 업로드 → 01 → 02 → 03), 로컬 테스트 명령, 한계를 적는다. 한계: 진단 정확도는 측정하지 않았고(ADR-0006), 중앙값 기준이라 웜/쿨이 반반으로 나뉘며 서양인 기준선이다. 단색 배경이면 보정이 틀릴 수 있다. `s`는 특징별 IQR로 해석했다.
- [ ] **Step 9: 실행 확인.** json 2개와 outputs png들이 있고, 데모 그림마다 근거 2줄 이상과 팔레트가 보인다.
- [ ] **Step 10: Commit**: `feat: thresholds, distributions, diagnosis demo`
