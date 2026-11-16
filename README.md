# LoadShift-Q

무게중심이 움직이는 짐을 싣고, 센서로 험지를 파악해 목적지까지 안전하고 효율적으로 운송하는 4족 로봇 연구 프로젝트다.

## 현재 목표와 완료 범위

현재 과제는 `goal-reach-v1`이다. 이동 정책이 지형을 극복하고 목적지에 지지 정지하면, 별도의 학습된 도킹 정책이 하강과 배 유지 동작을 수행한다. 현재 운송 경로는 Isaac Lab 3.0 EA의 Newton/MJWarp, ANYmal C, RSL-RL PPO를 사용한다. 화물은 고정 상자 안의 독립 6-DoF 강체다.

| 구분 | 확인할 동작 |
|---|---|
| 대목적 | 센서 정보를 사용한 경로·보행 선택, 험지 극복, 동적 화물 보존, 효율적인 목적지 도달 |
| 지지 정지 | 몸 중심이 반경 0.25 m 원 안, 수평 속도 0.05 m/s 미만, 발 3개 이상 지지, 기울기 12.5° 이내를 0.5초 유지 |
| 전달 마무리 | 정책이 다리를 굽혀 하강하고, 원 안에서 배바닥 지면 간격 −0.005~0.10 m와 안정 자세를 1초 유지 |
| 단계 승급 | 지지 정지와 안전을 우선 평가한다. 도킹은 별도 측정하며, 최종 9단계의 목표는 배 유지 성공률 85%다 |

발 각각이 원 안에 있을 필요는 없다. 화물 질량 범위는 5~25 kg이다. 낙상·화물 손실은 허용하지 않는다. 실행 수치는 [criteria.json](src/loadshift_q/criteria.json)과 [goal_reach.py](src/loadshift_q/goal_reach.py), 운영 권한과 최신 사용자 결정은 [AGENTS.md](AGENTS.md)를 확인한다.

단계 번호와 완료 업데이트 수는 능력의 증명이 아니다. 시뮬레이션 통과도 실물 운송 완료를 뜻하지 않는다.

## 2026-10-26 검토 시점

- 실행 기록은 7단계다. 현재 코드의 관측 구조는 `goal-reach-1114-onboard-v1`, 지형 기본값은 `mixed-natural-obstacles-v11`이다. v12 지형은 후보이며 기본값이 아니다.
- 온보드 지도는 가림·잡음·누적을 모형화했다. 센서 전용 입력과 실물 적용은 아직 검증이 끝나지 않았다.
- 2000 업데이트 증거에는 관측 순서 결함이 있다. 기존 706 입력 정책의 성능과 새 정책의 성능을 합쳐 해석하지 않는다.
- 상세 결과와 운영 상태의 확인 시점은 [Ponytail 검토 보고서](docs/verification/ponytail-audit-20261026/report.md)에 있다. 이 문단은 실시간 상태가 아니다.

## 학습 결과와 원본

1. [training/README.md](training/README.md)에서 과제를 찾는다.
2. [02-goal-reach](training/02-goal-reach/README.md)에서 체크포인트를 선택한다.
3. 체크포인트의 `summary.md`, `data/operator-review/manager-decision.json`, 영상과 원본 기록을 함께 읽는다. 요약의 전달 성공 수와 승급용 지지 정지 성공 수를 구분한다.

`training/`은 사람이 보는 게시본이다. `runs/`와 `logs/`는 실행 원본이다. 과거 계약·롤백·실패 증거도 보존한다. 경로 해석은 [ARTIFACT_PATHS.md](docs/ARTIFACT_PATHS.md)를 따른다.

## 실행 원칙

학습은 GUI 없는 백그라운드 GPU에서 실행한다. 진입점은 [delivery_workflow.py](scripts/delivery_workflow.py)와 [gui_learning.ps1](scripts/gui_learning.ps1)이다. 새 실행·재개 전에 active-run, 실제 프로세스, 사용자 중단, 운영 담당자를 확인한다. 재개 권한 없이 실행하지 않는다.

완료 PPO 업데이트 200회마다 동결 정책으로 1단계부터 현재 단계까지 두 순회의 증거를 만든다. READY 뒤 [Q-Harness](.claude/skills/q-harness/SKILL.md)가 수치·영상을 검토하고 운영자가 유지·교정·승급을 결정한다. 현재 사용하지 않는 500/10000 경계·30분 하트비트·하드코딩 도킹 안내는 [과거 문서](docs/legacy/BELLY_DOCKING_WORKFLOW.md)에 보존한다.

현재 goal-reach의 환경 수는 [goal_reach.py](src/loadshift_q/goal_reach.py)의 `NUM_ENVS`가 프로필을 덮어쓴다. 전원 모드의 작업자 설정은 [power-modes.json](configs/power-modes.json), 실제 실행값은 해당 runtime의 `manifest.json`을 확인한다.

로컬 설치와 환경 활성화는 [LOCAL_SETUP.md](docs/LOCAL_SETUP.md)를 따른다. CPU 시험은 코드 규칙을 확인한다. 실제 GPU 동작과 센서·실물 검증은 별도 근거가 필요하다.

## 코드와 기록의 위치

| 위치 | 역할 |
|---|---|
| `scripts/delivery_workflow.py` | 학습, 정책 로드, 검증 배치, 동결·녹화, 재개·승급 연결 |
| `src/loadshift_q/goal_reach.py` | 현재 과제 설정, 관측 호환성, 결과 판정 |
| `src/loadshift_q/isaac/goal_reach.py` | 관측, 보상, 종료, 화물 무작위화, 시뮬레이터 연결 |
| `src/loadshift_q/onboard_map.py` | 센서 모형과 누적 높이 지도 |
| `src/loadshift_q/goal_terrain.py`, `crossings.py` | 지형과 후보 횡단 장애물 |
| `src/loadshift_q/docking.py`, `dock_skill.py` | 정지·하강·유지 판정과 도킹 기술 지원 |
| `src/loadshift_q/training_gate.py`, `promotion_rule.py`, `gate_calibration.py` | 증거 무결성, 승급 통계, 영상·수치 불일치 처리 |
| `tests/` | CPU 단위·계약 시험 |
| `docs/trainlog/`, `docs/devlog/` | 실제 학습 변경과 개발·검증 이력 |
| `docs/legacy/`, `runs/_archive/`, `training/01-delivery-bellydock/` | 과거 설계·실행·정책의 보존 기록 |

문서 전체 진입점은 [docs/README.md](docs/README.md)다. 초기 rail·추정기 비교군과 현재 goal-reach 실행의 구현 범위를 혼동하지 않는다.
