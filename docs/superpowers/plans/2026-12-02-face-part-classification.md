# 얼굴 부위 분류 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 얼굴 부위 클로즈업 사진을 7클래스로 분류하는 ResNet18 전이학습 실험(세 조건 비교)을 만든다.

**Architecture:** 로직은 `face_part/fp/*.py` 모듈에 두고 pytest로 검증한다. 노트북 3개는 모듈을 부르는 얇은 껍데기다(수업용이라 설명하기 쉽게). 데이터 생성은 Colab에서 Drive에 128px 조각을 저장하고, 학습/평가는 그 폴더를 `ImageFolder`로 읽는다.

**Tech Stack:** Python, PyTorch, torchvision, numpy, Pillow, scikit-learn(혼동행렬), matplotlib, pytest. Colab T4.

**Spec:** `docs/2026-11-30-face-part-classification-design.md` (기준).

## Global Constraints

- 클래스 순서 고정: `["eye","eyebrow","nose","mouth","ear","hair","not_face"]` (번호 0~6)
- 조각은 128×128 저장, bbox 여백은 가로·세로 각각 15~40% 무작위 후 정사각형, 이미지 밖은 경계에서 자름
- 마스크 512 → 원본 1024: 좌표 ×2
- 분할 먼저, 조각은 나중. 원본 얼굴 train 5000 / val 1000 / test 1000, 시드 고정(`SEED=42`). identity 단위 분할 우선, 파일 없으면 사진 단위 + 한계 명시
- hair 창: 머리 픽셀 ≥70%. not_face 창: 0~5번 부위 픽셀과 `skin` 픽셀이 각각 <5%. not_face는 CelebA 창 : STL-10 ≈ 1 : 1
- 맨 피부 조각은 어느 클래스에도 넣지 않는다. 손·팔 사진은 학습 금지
- 학습셋 클래스당 최대 4000조각, 부족분은 CrossEntropy 클래스 가중치
- 모델 `resnet18(weights="IMAGENET1K_V1")`, `fc`→7. 증강은 학습셋만: RandomResizedCrop(scale 0.6~1.0), HorizontalFlip, Rotation ±20, ColorJitter, GaussianBlur. ImageNet 정규화
- 세 조건은 같은 데이터·epoch·증강. 테스트셋은 마지막에 한 번만. 최종 모델은 val 정확도로 선택
- 코드는 단순하게(수업 수준). 디렉터리가 git 저장소가 아니므로 커밋 단계 없음

## Review Focus

- 같은 사람의 사진이 train/test 양쪽에 들어감(누수) → `test_split_no_identity_overlap`
- 마스크가 비었거나 없는 부위(귀가 머리카락에 가려짐, 한쪽 눈만 보임) → 조각 0개를 에러 없이 건너뜀
- bbox가 이미지 가장자리라 여백이 밖으로 나감 → 잘라서 정사각형 유지
- 클래스 불균형(ear 부족)으로 가중치 길이/순서가 클래스 순서와 어긋남
- 실제 사진이 직사각형·EXIF 회전 → 중앙 정사각 crop 전 `exif_transpose`

## File Structure

```
face_part/
├─ fp/
│  ├─ __init__.py
│  ├─ constants.py     # CLASSES, SEED, 경로 상수
│  ├─ split.py         # 사람 단위 분할
│  ├─ crops.py         # 마스크 → 조각 좌표/창 (순수 함수)
│  ├─ build.py         # 분할된 원본 → 조각 PNG 저장, STL-10 추가
│  ├─ data.py          # transforms, DataLoader, 클래스 가중치
│  ├─ train.py         # build_model, run_experiment
│  └─ evaluate.py      # predict, 혼동행렬, top3, real_test 로더
├─ tests/  test_split.py test_crops.py test_data.py test_train.py test_evaluate.py
├─ 01_make_data.ipynb  02_train_compare.ipynb  03_eval_demo.ipynb
└─ requirements.txt
```

---

### Task 1: 프로젝트 골격과 사람 단위 분할

**Files:** Create `fp/__init__.py`, `fp/constants.py`, `fp/split.py`, `requirements.txt`, `tests/test_split.py`

**Interfaces:**
- Produces: `CLASSES: list[str]`, `SEED=42`; `split_images(idx_to_person: dict[int,int], n=(5000,1000,1000), seed=SEED) -> dict[str, list[int]]` (키 `train/val/test`, 값은 CelebAMask-HQ 사진 번호); `load_identity_map(mapping_txt: str, identity_txt: str) -> dict[int,int]` (HQ 번호 → person id)

- [ ] **Step 1: 테스트** `test_split.py`: 가짜 map(사람 3000명, 사람당 1~5장; 7000장 이상 필요)으로 `test_split_sizes`(5000/1000/1000과 모든 번호 유일), `test_split_no_identity_overlap`(세 split의 person 집합이 서로소), `test_split_deterministic`(같은 seed 같은 결과)
- [ ] **Step 2:** `pytest tests/test_split.py -v` → FAIL(모듈 없음)
- [ ] **Step 3:** `split_images` 구현: 사람 목록을 seed로 섞고 사람 단위로 train→val→test 순서로 채우되 목표 장수에 도달하면 다음 split으로. 마지막 사람이 목표를 넘기면 초과분 사진은 버려 정확히 n장 맞춤(버린 사진은 어느 split에도 없음). `load_identity_map`: mapping 파일은 공백 구분 `idx orig_idx orig_file`(헤더 1줄), identity 파일은 `<file> <id>`
- [ ] **Step 4:** 테스트 PASS
- [ ] **Step 5 (identity 파일 확보 확인):** Colab에서 `identity_CelebA.txt`를 구할 수 있는지 확인. 없으면 `idx_to_person = {i: i}`로 호출하고 발표 한계 메모에 기록

### Task 2: 조각 좌표 계산 (순수 함수)

**Files:** Create `fp/crops.py`, `tests/test_crops.py`

**Interfaces:**
- Produces:
  - `bbox_of(mask: np.ndarray) -> tuple[int,int,int,int] | None` (연결 영역 중 **가장 큰 것** 하나가 아니라 마스크 전체의 bbox; 비면 None). 좌우 부위는 파일이 분리돼 있어 호출자가 각각 호출
  - `square_with_margin(box, img_size, rng) -> tuple[int,int,int,int]` (여백 15~40% 후 정사각, 경계 clip)
  - `random_window(rng, size, side_range) -> box`
  - `window_ok_hair(hair_mask, box) -> bool` (≥70%)
  - `window_ok_notface(part_masks: list[np.ndarray], skin_mask, box) -> bool` (각각 <5%)
  - `EAR_MIN_AREA = 400` (512 마스크 기준 픽셀, 빌더 재량)

- [ ] **Step 1: 테스트** `test_crops.py`: `test_bbox_empty_returns_none`, `test_bbox_simple`(10×10 사각형 → 정확한 좌표), `test_square_is_square_and_in_bounds`(여러 seed로 가장자리 bbox 포함 100회: w==h, 0≤좌표≤size), `test_margin_range`(여백 비율이 15~40%), `test_hair_window_threshold`(69%→False, 71%→True), `test_notface_window_rejects_skin`(skin 6%→False, 4%→True)
- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현. 정사각형은 여백 적용 후 긴 변에 맞춰 중심 기준 확장, 이후 clip(clip 후 정사각이 깨지면 짧아진 쪽에 맞춰 중심 유지하며 축소)
- [ ] **Step 4:** PASS

### Task 3: 조각 데이터셋 생성

**Files:** Create `fp/build.py`, `tests/test_build.py`

**Interfaces:**
- Consumes: Task 1 `split_images`, Task 2 전 함수
- Produces: `build_dataset(hq_root, mask_root, splits, out_root, stl_root, seed=SEED) -> dict[str,dict[str,int]]` (split→클래스→조각 수). 출력 `out_root/<split>/<class>/<id>_<k>.png` (128px). `MASK_PARTS: dict[str,list[str]]` (클래스→마스크 이름: eye `l_eye,r_eye`, eyebrow `l_brow,r_brow`, nose `nose`, mouth `u_lip+l_lip+mouth` 합집합, ear `l_ear,r_ear`, hair `hair`)
- 마스크 경로: `mask_root/{idx//2000}/{idx:05d}_{part}.png`(없으면 빈 마스크). 원본: `hq_root/{idx}.jpg`

- [ ] **Step 1: 테스트** 합성 이미지 2장(+가짜 마스크 PNG, 가짜 STL 배열)로 `test_build_outputs_128px_and_class_dirs`, `test_missing_mask_skipped_without_error`(귀 마스크 파일 없음 → ear 0개, 예외 없음), `test_no_skin_only_crops`(출력 폴더에 7개 클래스 외 폴더 없음)
- [ ] **Step 2:** FAIL 확인
- [ ] **Step 3:** 구현. 부위별로 마스크 읽기 → `bbox_of` → `square_with_margin`(좌표 ×2는 마스크 좌표를 원본 좌표로 바꾸는 단계에서) → 원본 crop → 128 resize → 저장. ear는 `EAR_MIN_AREA` 미만이면 건너뜀. hair/not_face는 사진당 창 최대 시도 20회, 성공한 것만 저장(hair 사진당 1~2개, not_face는 배경·cloth·neck·hat 영역과 겹치는 창). STL-10은 `torchvision.datasets.STL10`(train/test 분할을 우리 train/val/test로 재분할)을 not_face 조각 수와 1:1이 되도록 샘플링해 128px로 resize 저장
- [ ] **Step 4:** PASS
- [ ] **Step 5 (눈으로 확인, 필수):** `01_make_data.ipynb` 작성·실행: Drive 마운트 → 다운로드/경로 설정 → `load_identity_map` → `split_images` → `build_dataset` → 클래스당 8장 샘플 그리드 출력. 그리드에서 눈 조각에 눈썹이 섞이거나 not_face에 얼굴 일부가 들어가면 여백/임계값 조정. 클래스·split별 조각 수 표 출력

### Task 4: Dataset, 증강, 클래스 가중치

**Files:** Create `fp/data.py`, `tests/test_data.py`

**Interfaces:**
- Consumes: Task 3 출력 폴더
- Produces: `get_loaders(root, batch_size=64, max_per_class=4000, seed=SEED) -> dict[str, DataLoader]`(train/val/test, train만 증강·셔플·클래스당 캡); `class_weights(targets: list[int], n_classes=7) -> torch.Tensor`(길이 7, 클래스 순서=`CLASSES`; weight = 평균수/클래스수); `eval_tf` (Resize128→ToTensor→ImageNet Normalize)

- [ ] **Step 1: 테스트** 임시 폴더에 클래스당 소량 가짜 PNG: `test_class_order_matches_CLASSES`(ImageFolder의 class_to_idx가 CLASSES와 일치 — 폴더명 알파벳 순서와 다르므로 `class_to_idx`를 CLASSES로 강제), `test_train_cap`, `test_class_weights_inverse_frequency`(적은 클래스일수록 큼, 길이 7, 샘플 0개 클래스도 inf 없이 처리), `test_val_has_no_random_aug`(같은 이미지 두 번 로드 시 텐서 동일)
- [ ] **Step 2:** FAIL → **Step 3:** 구현(`ImageFolder` 서브클래스에서 `find_classes` 오버라이드) → **Step 4:** PASS

### Task 5: 모델과 세 조건 학습

**Files:** Create `fp/train.py`, `tests/test_train.py`

**Interfaces:**
- Consumes: Task 4 `get_loaders`, `class_weights`
- Produces:
  - `build_model(mode: str) -> nn.Module`, mode ∈ `{"scratch","feature","finetune"}` (scratch: `weights=None`; feature: 사전학습 + 백본 `requires_grad=False`; finetune: 사전학습 전체 학습). 모두 `fc`는 7출력
  - `make_optimizer(model, mode, lr, backbone_lr_ratio=0.1, name="sgd") -> Optimizer` (finetune만 백본 lr = lr×ratio, 나머지 lr; feature는 `fc`만; name ∈ `sgd`(momentum 0.9)/`adam`)
  - `run_experiment(mode, loaders, weights, epochs, lr, name="sgd", device=...) -> dict` (`history`: epoch별 train/val loss·acc 리스트, `val_acc_best`, `seconds`, `state_dict` 저장은 호출자가 `torch.save`; best val epoch의 가중치를 반환 dict에 포함)

- [ ] **Step 1: 테스트**(작은 가짜 loader, CPU): `test_feature_mode_freezes_backbone`(fc 외 파라미터 `requires_grad` 전부 False), `test_finetune_backbone_lr_smaller`(param group lr 비교), `test_scratch_has_no_pretrained`(가중치가 pretrained와 다름 — 모델 호출 시 다운로드 없이 `weights=None` 경로만 확인), `test_run_experiment_returns_history`(epochs=2에서 history 길이 2, 키 존재)
- [ ] **Step 2:** FAIL → **Step 3:** 구현(표준 루프, CrossEntropyLoss(weight=…), 에폭마다 val) → **Step 4:** PASS
- [ ] **Step 5:** `02_train_compare.ipynb`: 세 조건을 같은 `epochs`(시작값 10), 같은 loaders로 실행 → 학습/검증 곡선 그림, 조건별 val 정확도·시간 표 → 가장 좋은 조건에서 `lr` 2~3값 및 `sgd` vs `adam` 비교 → val 기준 최종 모델 `best.pt` 저장. 테스트셋은 이 노트북에서 건드리지 않는다

### Task 6: 평가와 데모

**Files:** Create `fp/evaluate.py`, `tests/test_evaluate.py`

**Interfaces:**
- Consumes: Task 4 `eval_tf`, Task 5 `build_model`
- Produces: `predict(model, loader) -> tuple[np.ndarray, np.ndarray]`(y_true, y_pred); `report(y_true, y_pred) -> dict`(`acc`, `confusion`(7×7), `per_class`(precision/recall)); `top3(model, pil_img) -> list[tuple[str,float]]`; `load_real_test(root) -> ImageFolder`-호환 dataset (`real_test/<클래스>/*.jpg`, `exif_transpose` → 중앙 정사각 crop → 128px, 파일명 `p<n>_`에서 사람 번호 파싱 `person_of(path) -> int`)

- [ ] **Step 1: 테스트**: `test_report_confusion_shape_and_acc`(알려진 y로 acc·행렬 값), `test_top3_sorted_and_sums_le_1`, `test_center_square_crop_rect_image`(200×100 입력 → 정사각 128), `test_person_of`(`p3_nose_01.jpg`→3)
- [ ] **Step 2:** FAIL → **Step 3:** 구현 → **Step 4:** PASS
- [ ] **Step 5:** `03_eval_demo.ipynb`: 세 조건 × CelebA 테스트셋(마지막에 한 번) 정확도 표, 최종 모델 혼동행렬·precision/recall, 오답 예시 그림(실제↔예측 표기), 데모(사진 1장 → top3 막대). **선택(5.4):** `real_test/`가 있으면 같은 평가 + 사람별 정확도 + 비교표의 실제 사진 열 추가, 없으면 열을 생략하고 한계 문구 출력

### Task 7: 선택·마무리 (일정 여유 시)

- [ ] 증강 on/off 비교(실제 사진이 있을 때만 의미 있음), 확신도 기준 "모르겠음"은 `top3` 확률 임계값 한 줄로 시도
- [ ] 발표 그림 모으기: 샘플 그리드, 학습 곡선, 비교표, 혼동행렬, 오답 예시. 한계 슬라이드(비상업 데이터, identity 분할 여부, 실제 사진 5명·약 100장)

---

## Self-Review 메모

- 스펙 커버: 5.1~5.3 → T1~T3, 6 → T4~T5, 7·8 → T6~T7, 5.4 → T6(선택). 일정 3~4일 촬영은 사용자 진행(코드 불필요).
- 타입 일치: `CLASSES`/`SEED` 전 Task 공통, `get_loaders`→`run_experiment`→`predict` 흐름 확인.
- 알려진 불확실: `bbox_of`는 마스크 전체 bbox이므로 좌우 합쳐진 마스크가 있으면 호출자가 좌우 파일을 따로 호출해야 함(T3에 명시). 귀 면적·epoch·lr 값은 빌더 재량으로 표시.
