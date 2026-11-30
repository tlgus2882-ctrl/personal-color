# 아키텍처 결정 기록 (ADR)

퍼스널 컬러 진단 프로젝트의 주요 결정 목록이다. 전체 설계는 [설계 문서](../2026-11-30-personal-color-design.md)를 참고한다.

| 번호 | 결정 | 상태 |
|---|---|---|
| [0001](0001-explainable-pipeline-approach.md) | 분할 모델 + 규칙 기반 판정 구조 | 채택됨 |
| [0002](0002-segmentation-data-and-classes.md) | CelebAMask-HQ를 7개 클래스로 재구성 | 채택됨 |
| [0003](0003-transfer-learning-experiment.md) | 세 가지 학습 조건 비교 실험 | 채택됨 |
| [0004](0004-color-features-and-rules.md) | LAB 특징 4개 + 중앙값 기준 규칙 | 채택됨 |
| [0005](0005-white-balance-order.md) | 색 보정은 원본 전체에서 추정 | 채택됨 |
| [0006](0006-scope-proof-of-concept.md) | 범위는 개념 증명으로 한정 | 채택됨 |

새 결정은 다음 번호로 추가한다. 기존 결정을 바꿀 때는 원래 파일을 고치지 않는다. 새 ADR을 만들고, 원래 ADR의 상태를 "대체됨 (ADR-XXXX)"으로 바꾼다.
