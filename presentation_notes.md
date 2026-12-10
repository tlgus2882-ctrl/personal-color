# 발표 정리: 얼굴 부위 7클래스 분류

## 결과 (CelebA 조각 test, n≈9,300)
| 조건 | val 최고 | test |
|---|---|---|
| scratch | 0.960 | 0.956 |
| feature (백본 고정, BN 통계도 고정) | 0.922 | 0.921 |
| finetune (SGD 1e-3) | 0.976 | 0.970 |
| **최종: finetune + Adam 3e-4** | 0.989 | **0.983** |

- 튜닝(finetune 기준): SGD 1e-3 0.976, SGD 3e-3 0.981, Adam 3e-4 0.989
- 약한 클래스: hair 재현율 0.940 (not_face 38, ear 29, eyebrow 18로 오분류), not_face 정밀도 0.951
- "모르겠음" 임계값 0.9: 약 3% 보류, 정확도 0.983 → 0.994 (임계값은 val로 선택)

## 한계 (발표에 적을 것)
1. identity 파일이 없어 **사진 단위로 분할**: 같은 사람이 train/test에 섞였을 수 있어 test 정확도가 낙관적일 수 있음
2. 데이터: 비상업 연구용 CelebAMask-HQ, 제3자 Kaggle 미러(ipythonx/celebamaskhq) 사용, 공식 원본과의 일치는 검증 못 함
3. 튜닝은 3가지(SGD 1e-3, SGD 3e-3, Adam 3e-4)만 비교
4. 실제 사진 평가: 4명 61장, top-1 47/61(0.770), top-3 58/61. 오차 약 ±11%p, not_face 사진 없음, 1번 사람 라벨은 직접 붙임, 세 모델 비교는 아래 표
5. 증강 on/off: 증강만 끄고 1회 재학습. CelebA test 0.9825(증강 있음 0.983), 실제 사진 0.820(50/61) vs 0.770(47/61). 서로 다르게 맞힌 15장 중 증강 없음만 맞음 9, 증강 있음만 맞음 6이라 오차 안(±11%p), 증강 효과는 확인 못 함
6. not_face는 부위·skin 5% 미만 창 + STL-10: 오답 그림에서 not_face가 eyebrow/nose로 틀린 조각은 피부가 섞인 것으로 보여 일부 라벨 노이즈 있음. hair와 어두운 배경도 경계가 모호
7. 조각 여백을 15~40%에서 5~20%로 줄임 (눈썹 조각에 눈, 코 조각에 눈·입이 많이 들어와서)

## 그림 (Drive face_part/figs/)
curves_val.png(세 조건 val 정확도, feature는 BN 고정), confusion.png, wrong.png, demo.png, 그리고 face_part/sample_grid.png
(figs/curves.png는 옛 feature 곡선이라 발표에 쓰지 않음)

## 실제 사진 모델별 정확도 (4명 61장)
| 조건 | CelebA test | 실제 사진 | 차이 |
|---|---|---|---|
| scratch | 0.956 | 0.656 (40/61) | −30.0%p |
| feature (BN 고정) | 0.921 | 0.689 (42/61) | −23.2%p |
| finetune SGD 1e-3 | 0.970 | 0.787 (48/61) | −18.3%p |
| 최종 finetune Adam | 0.983 | 0.770 (47/61) | −21.3%p |
사전학습 모델이 scratch보다 높다. finetune 두 모델의 차이는 1장이라 오차 안(±11%p). 모델 선택은 val 기준이라 실제 사진으로 바꾸지 않음.
