# 퍼스널 컬러 진단

얼굴 사진 한 장에서 4계절 퍼스널 컬러를 근거와 함께 추정하는 컴퓨터비전응용 과제.

## 시작 설정 (내 하네스 구조 v1)

- 수준: **PoC** (개념 증명. [ADR-0006](docs/adr/0006-scope-proof-of-concept.md))
- 저장소: **개인 공개**
- 머지 방식: 브랜치 보호 (PR 체크 통과 필수 + 최신 상태 필수)
- 테스트 보호: 계획의 테스트를 먼저 모두 작성해 커밋한 뒤, `.claude/settings.json`의 deny에 `Edit(tests/**)`를 추가 (아직 추가 전)
- 설계 문서: [docs/2026-11-30-personal-color-design.md](docs/2026-11-30-personal-color-design.md), 결정 기록: [docs/adr/](docs/adr/README.md) (저장소 안의 사본이 기준)
- 구현 계획: [docs/superpowers/plans/2026-11-30-personal-color.md](docs/superpowers/plans/2026-11-30-personal-color.md)

## 하네스 단계 적용

웹 화면과 백엔드가 없는 노트북 데모라서 다음과 같이 맞춘다.

- 작업 1~7: TDD로 구현
- UI 프로토타입: `notebooks/03_diagnose_demo.ipynb`를 화면으로 본다
- 백엔드, beta1 브랜치: 생략
- 페르소나 테스트: 페르소나 리뷰어가 데모 결과를 읽고 문제를 이슈로 낸다
