# 문서 안내

## 현재 과제와 운영

| 목적 | 문서 |
|---|---|
| 대목적·세부 동작·코드 위치 | [프로젝트 README](../README.md) |
| 최신 사용자 결정·운영 권한 | [AGENTS.md](../AGENTS.md) |
| 완료 경계 수치·영상 심사 절차 | [Q-Harness](../.claude/skills/q-harness/SKILL.md) |
| 실행·산출물 경로 | [ARTIFACT_PATHS.md](ARTIFACT_PATHS.md) |
| 수치·영상의 불일치 처리 | [GATE_ADJUDICATION.md](GATE_ADJUDICATION.md) |
| 영상 검토 범위와 기록 | [VIDEO_REVIEW_WORKFLOW.md](VIDEO_REVIEW_WORKFLOW.md) |
| PC 환경 준비 | [LOCAL_SETUP.md](LOCAL_SETUP.md) |
| 2026-10-26 프로젝트·학습 방향 검토 | [Ponytail 보고서](verification/ponytail-audit-20261026/report.md) |

설계 문서는 작성 시점의 제안과 구현을 포함한다. [goal-reach 초기 설계](GOAL_REACH_DESIGN_20261011.md)와 [센서 학생 설계안](SENSOR_STUDENT_DESIGN_20261023.md)을 현재 구현 완료의 증거로 사용하지 않는다. 실제 변경은 [trainlog](trainlog/), 실행값은 runtime의 `manifest.json`으로 확인한다.

## 결과와 변경 이력

- [학습 게시본](../training/README.md): 체크포인트, 미션 영상, 판정 근거.
- [학습 변경 기록](trainlog/): 정책·설정·보상·제어·물리 변경과 적용 지점.
- [개발 기록](devlog/): 구현·문서·검증의 근거.
- [검증 자료](verification/): 개별 진단·재현 자료. CPU 시험과 실제 GPU 결과를 구분한다.

## 과거 자료

[legacy](legacy/)의 설계, 구현 상태, 500/10000 경계, GUI·하트비트 운영 문서는 당시의 기록이다. 현재 운영 절차로 사용하지 않는다. 외부 설계를 인용한 문서도 원출처와 작성 시점을 함께 읽는다.
