# 아키텍처 결정 기록 (ADR)

현재 설계: [얼굴 부위 분류 설계](../2026-11-30-face-part-classification-design.md)

## 현재 유효한 결정

| 번호 | 결정 | 상태 |
|---|---|---|
| [0007](0007-pivot-to-face-part-classification.md) | 주제를 얼굴 부위 분류로 변경 | 채택됨 |
| [0008](0008-single-7-class-classifier.md) | "아님" 포함 7클래스 분류기 하나 | 채택됨 |
| [0009](0009-patch-dataset-from-celebamask.md) | CelebAMask-HQ로 부위 조각 데이터 자동 생성 | 채택됨 |
| [0010](0010-resnet18-transfer-learning-comparison.md) | ResNet18 세 조건 비교 | 채택됨 |
| [0011](0011-real-photo-test-set.md) | 직접 찍은 사진으로 실제 환경 평가 | 채택됨 |

## 대체된 결정 (퍼스널 컬러 주제)

| 번호 | 결정 | 상태 |
|---|---|---|
| [0001](0001-explainable-pipeline-approach.md) | 분할 모델 + 규칙 기반 판정 | 대체됨 (0007) |
| [0002](0002-segmentation-data-and-classes.md) | CelebAMask-HQ 7클래스 분할 | 대체됨 (0007) |
| [0003](0003-transfer-learning-experiment.md) | 분할 모델 세 조건 비교 | 대체됨 (0007) |
| [0004](0004-color-features-and-rules.md) | LAB 특징 + 판정 규칙 | 대체됨 (0007) |
| [0005](0005-white-balance-order.md) | 색 보정 순서 | 대체됨 (0007) |
| [0006](0006-scope-proof-of-concept.md) | 개념 증명 범위 | 대체됨 (0007) |

새 결정은 다음 번호로 추가한다. 기존 결정을 바꿀 때는 원래 파일을 고치지 않는다. 새 ADR을 만들고, 원래 ADR의 상태를 "대체됨 (ADR-XXXX)"으로 바꾼다.
