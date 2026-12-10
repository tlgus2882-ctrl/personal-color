# 얼굴 부위 분류 (7클래스)

얼굴 부위를 가까이 찍은 사진 한 장이 **눈 / 눈썹 / 코 / 입 / 귀 / 머리카락 / 얼굴 부위 아님** 중 무엇인지 맞히는 컴퓨터비전응용 과제.
ResNet18의 학습 조건 세 가지(처음부터 / 백본 고정 / 전체 미세조정)를 비교한다.

> 저장소 이름이 `personal-color`인 이유: 처음 주제는 퍼스널 컬러 진단이었으나, 정답이 주관적이라 정확도를 잴 수 없어 주제를 바꿨다 ([ADR-0007](docs/adr/0007-pivot-to-face-part-classification.md)).

## 가설과 현재 결과

| 가설 | 내용 | 결과 |
|---|---|---|
| 1 | ImageNet 사전학습 ResNet18을 전체 미세조정하면 처음부터 학습한 것보다 정확하다 | test 0.970 vs 0.956 (둘 다 SGD, fc 학습률 1e-3. finetune의 백본은 1e-4). 조건당 1회 실행 |
| 2 | 직접 찍은 실제 사진에서는 CelebA 조각 test보다 정확도가 낮아진다 | 맞았다: 0.983 → 0.770 (4명 61장, −21.3%p). 오차는 약 ±11%p |

### CelebA 조각 (val 9,349 / test 9,317)

| 조건 | 시작 가중치 | 학습 범위 | optimizer, 학습률 | val 최고 | test |
|---|---|---|---|---|---|
| scratch | 무작위 | 전체 | SGD 1e-3 | 0.960 | 0.956 |
| feature | ImageNet | 출력층(fc)만 | SGD 1e-3 | 0.922 | 0.921 |
| finetune | ImageNet | 전체 | SGD fc 1e-3 / 백본 1e-4 | 0.976 | 0.970 |
| finetune | ImageNet | 전체 | SGD fc 3e-3 / 백본 3e-4 | 0.981 | - |
| **finetune (최종)** | ImageNet | 전체 | **Adam fc 3e-4 / 백본 3e-5** | **0.989** | **0.983** |

- 최종 모델의 약한 클래스: hair 재현율 0.940 (not_face, ear, eyebrow로 틀림), not_face 정밀도 0.951
- 확률 0.9 미만을 "모르겠음"으로 두면 약 3%를 보류하고 정확도 0.983 → 0.994 (임계값은 val로 선택)
- Colab T4에서 전체 학습 약 1시간 54분

### 직접 찍은 사진 (4명 61장)

- top-1 **47/61 (0.770)**, top-3 58/61
- 사람별: 9/17, 12/13, 15/17, 11/14
- 클래스별: ear 9/9, mouth 10/10, eyebrow 7/9, hair 8/11, nose 7/11, eye 6/11
- 오답 14장 중 눈을 눈썹으로 틀린 것이 4장으로 가장 많다. 사진에 같이 찍힌 다른 부위를 답한 경우도 있었다.
- 확률 0.9 이상만 답하면 39장에 답해 35장이 맞는다.
- 한 장이 약 1.6%p이고 95% 오차가 약 ±11%p라 대략적인 수치로만 본다. not_face 사진은 없다.
- 1번 사람의 사진은 파일명에 부위가 없어 사진을 보고 라벨을 붙인 뒤 확인했다 (나머지는 폴더 이름이나 파일명이 정답).

사진은 개인정보라서 저장소에 올리지 않는다.

## 진행 과정

| 날짜 | 한 일 |
|---|---|
| 11-30 | 처음 주제는 퍼스널 컬러 진단(얼굴 부위 분할 + 색 규칙)으로 설계 (ADR-0001~0006) |
| 11-30 | 정답이 주관적이라 정확도를 잴 수 없어, 부위 클로즈업 7클래스 분류로 변경 (ADR-0007~0011) |
| 12-02 | 구현 계획 작성, 데이터 분할·조각 생성·로더·학습·평가 코드 작성 |
| 12-02~03 | Colab에서 데이터 생성 → 세 조건 학습 → 튜닝 → test 평가 |
| 12-03 이후 | 로컬 웹 데모(휴대폰 접속 포함)와 발표 자료 제작 |
| 12-07~10 | 직접 찍은 사진 4명분(61장) 평가 |

### 중간에 막힌 것과 바꾼 것

| 문제 | 대응 | 결과 |
|---|---|---|
| CelebAMask-HQ 공식 다운로드 링크가 열리지 않음 (404) | 제3자 Kaggle 미러 사용 | 원본과의 일치는 검증하지 못함 (한계로 남김) |
| identity 파일이 없음 | 사람 단위 대신 사진 단위로 분할 | test 정확도가 낙관적일 수 있음 |
| 여백 15~40%로 자르니 눈썹 조각에 눈이, 코 조각에 눈·입이 많이 들어옴 (샘플 그리드로 확인) | 여백을 5~20%로 줄임 | 부위 하나가 중심인 조각이 됨 |
| 백본을 고정해도 BatchNorm 통계는 계속 갱신됨 | 고정한 백본의 BatchNorm을 평가 모드로 두고 feature 조건만 재학습 | val 0.906 → 0.922 |
| 데이터 로딩 때문에 학습이 느림 | 로더에 `num_workers=2` | 학습 시간 단축 |

## 데이터

- **CelebAMask-HQ** 7,000장: train 5,000 / val 1,000 / test 1,000 (고정 시드 42)
  - 비상업 연구용. 원본과 조각 이미지는 저장소에 없다.
  - 이 과제에서는 제3자 Kaggle 미러(`ipythonx/celebamaskhq`)를 썼고, 공식 원본과 같은지는 검증하지 못했다.
- **STL-10**: not_face용 사물 사진

| 클래스 | 만드는 법 |
|---|---|
| eye, eyebrow, ear | 좌우 각각 마스크의 bounding box (귀는 일정 면적 이상만) |
| nose, mouth | 마스크의 bounding box (mouth는 윗입술·아랫입술·입 안의 합집합) |
| hair | 머리카락 픽셀이 70% 이상인 무작위 정사각 창 |
| not_face | 부위·피부 픽셀이 각각 5% 미만인 창 + STL-10 |

bounding box에 한쪽당 5~20% 여백을 더해 정사각형으로 자르고 128px로 저장한다. 학습 조각은 클래스당 최대 4,000개(총 28,000), 부족한 클래스는 손실 가중치로 보정한다.

## 학습 설정

- 모델: torchvision `resnet18`, 출력층을 7개로 교체 (사전학습 가중치는 `IMAGENET1K_V1`)
- 10 epoch, 배치 64, CrossEntropy, val 정확도가 가장 높은 epoch의 가중치를 저장
- 증강(학습셋만): RandomResizedCrop(0.6~1.0), 좌우 뒤집기, 회전 ±20°, ColorJitter, 가우시안 블러
- feature 조건은 백본의 BatchNorm 통계까지 고정한다 (고정하지 않았을 때 val 0.906 → 고정 후 0.922)

## 실행

### 테스트 (로컬)

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python -m pytest tests -q
```

### 학습 (Google Colab, GPU)

1. Drive `MyDrive/face_part/`에 `fp/`를, `MyDrive/CelebAMask-HQ/`에 이미지·마스크·mapping txt를 둔다. 노트북의 경로를 본인 것으로 고친다.
2. [01_make_data.ipynb](01_make_data.ipynb): 조각 데이터 생성, 샘플 눈으로 확인
3. [02_train_compare.ipynb](02_train_compare.ipynb): 세 조건 학습, 튜닝, `best.pt` 저장
4. [03_eval_demo.ipynb](03_eval_demo.ipynb): test 평가, 혼동행렬, 오답 예시

주의
- 02는 가중치를 Colab 작업 폴더에 저장한다. 런타임이 끊기면 사라지므로 Drive에 복사한다.
- 03은 feature 가중치 파일 이름을 `feature_bnfrozen.pt`로 읽는다. 02를 새로 돌리면 `feature.pt`로 저장되므로 `CKPTS`를 고친다.

### 웹 데모

`best.pt`는 저장소에 없다. 02에서 만든 파일을 저장소 루트에 둔 뒤 실행한다.

```bash
.venv/bin/python web/app.py
```

브라우저에서 `http://localhost:8000`을 열고 사진을 올리면 상위 3개 클래스와 확률이 나온다. 업로드한 사진은 서버에 저장하지 않는다.

**웹캠 모드**: `웹캠 켜기`를 누르고 네모 안에 부위 하나가 꽉 차게 맞추면, 네모 안만 잘라 약 0.5초 간격으로 분류한다. 브라우저 제한 때문에 서버를 켠 컴퓨터의 `localhost`에서만 되고, 휴대폰은 사진 업로드를 쓴다. 화면 아래에는 사용한 모델과 가중치 정보가 표시된다.

같은 Wi-Fi의 휴대폰에서 접속하려면 아래처럼 켠다. 같은 네트워크의 누구나 접속할 수 있으므로 시연할 때만 쓴다.

```bash
.venv/bin/python web/app.py --host 0.0.0.0
```

### 직접 찍은 사진 평가

[eval_real.py](eval_real.py)는 `testdata/<사람번호>/`의 사진을 `real_test/<클래스>/`로 복사해 평가한다. 평가 전처리는 웹 데모와 같다(EXIF 회전 보정 → 중앙 정사각형 → 128px). 1번(코드에 직접 적은 라벨), 2번(파일명), 3번 이후(`testdata/<사람>/<부위 한글 이름>/` 폴더)의 라벨 규칙이 코드에 있어서, 사람을 더하려면 `for p in (3, 4)` 부분을 고치면 된다.

## 폴더 구조

```
fp/                    데이터 생성, 학습, 평가 코드
tests/                 단위 테스트
web/                   로컬 웹 데모 (표준 라이브러리 서버)
01~03_*.ipynb          Colab 노트북
eval_real.py           직접 찍은 사진 평가
presentation_notes.md  발표용 결과·한계 정리
docs/                  설계 문서, 결정 기록(ADR), 구현 계획
```

## 한계

1. identity 파일이 없어 **사진 단위로 분할**했다. 같은 사람이 train과 test에 섞였을 수 있어 test 정확도가 낙관적일 수 있다.
2. 조건당 한 번씩만 학습했고, 튜닝은 세 가지 설정만 비교했다. SGD와 Adam은 학습률도 달라서 optimizer만의 효과로 볼 수 없다.
3. 실제 사진 결과는 표본이 작고(61장), not_face가 없고, 최종 모델만 평가했다.
4. 증강을 켰을 때와 껐을 때를 비교하지 않았다.
5. not_face 라벨에는 피부가 섞인 조각 같은 노이즈가 있는 것으로 보인다.

## 문서

- 현재 설계: [docs/2026-11-30-face-part-classification-design.md](docs/2026-11-30-face-part-classification-design.md)
- 결정 기록: [docs/adr/](docs/adr/README.md) (0007~0011 현재 유효, 0001~0006은 이전 주제)
- 구현 계획: [docs/superpowers/plans/2026-12-02-face-part-classification.md](docs/superpowers/plans/2026-12-02-face-part-classification.md)
- 설계와 달라진 점: 여백 15~40% → 5~20%, 사람 단위 분할 → 사진 단위 분할, 노트북 데모에 더해 로컬 웹 데모 추가
