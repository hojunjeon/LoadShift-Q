# LoadShift-Q

동적 적재물의 무게중심 변화에 적응하는 4족 로봇의 험지 운송 연구 프로젝트.

## 기술 스택과 현재 범위
- Framework: Isaac Lab 3.0 EA, kit-less
- Physics: Newton / MJWarp (`newton_mjwarp`)
- Robot: ANYmal C
- RL: RSL-RL PPO
- Payload: 새 운송 실행기는 고정 상자 + 내부 독립 6-DoF 강체. 기존 rail 태스크는 명시적인 legacy 진단 경로로 보존
- Estimator: 최근 센서 이력 기반 causal temporal estimator
- Compute: 로컬 PC 단독 사용, Core Ultra 9 185H / RAM 64 GB / VRAM 8 GB
- Remote GPU server: 사용하지 않음

이 저장소는 standalone MuJoCo/SB3 프로젝트가 아니다. MuJoCo-Warp는 Newton backend의 solver로만 사용한다.

## 로컬 설정
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1   # 최초 1회
. .\scripts\env.ps1                                                # 매 세션
```
Isaac Lab은 `vendor/IsaacLab`에 `v3.0.0-EA`로 고정된다. 상세 내용과 검증 결과는 [docs/LOCAL_SETUP.md](docs/LOCAL_SETUP.md).

## 학습 결과 보는 법

**`training/`만 보면 된다.** 원본(`runs/`, `logs/`)은 학습 프로그램 전용이다.

1. [training/README.md](training/README.md): run 목록. 현재 과제는 `02-goal-reach`다.
2. `training/<run>/README.md`: 체크포인트 표(정식 미션 결과, 결정)와 학습 버전 표.
3. `training/<run>/stage<S>/u<업데이트>-v<버전>/`: `summary.md`부터 읽고 `mission-1.mp4`…를 재생한다. `model.pt`는 정책, `data/`는 세부 증거다.

버전 `v058`은 trainlog #058 이후의 학습 방법이라는 뜻이다([docs/trainlog](docs/trainlog)). 경로 규칙은 [docs/ARTIFACT_PATHS.md](docs/ARTIFACT_PATHS.md)에 있다.

## 운송 학습

**현재 과제 (2026-10-11): `goal-reach-v1`.** 무게중심이 움직이는 짐을 지고 험지를 극복해 목적지에 도착한다. 성공은 제한 시간 안의 도착(몸 중심이 반경 0.25 m 원 안, 수평 속도 0.3 m/s 미만)과 도착까지의 낙상·화물 손실 없음이다. 도착 뒤 도킹은 하드코딩 동작이며 진단으로만 기록한다. 설계 정본은 [docs/GOAL_REACH_DESIGN_20261011.md](docs/GOAL_REACH_DESIGN_20261011.md), 운영 규칙은 [AGENTS.md](AGENTS.md)다. 학습은 GUI 없이 백그라운드 GPU에서 실행한다(`delivery_workflow.py train --task goal-reach-v1`, 재개는 `scripts/gui_learning.ps1 -Mode Detach`). 아래의 배 접촉 성공 기준과 2026-10-01 상태는 이전 과제(`delivery`)의 기록이다.

학습은 중단 없이 이어지는 **하나의 GUI 파이프라인**이다. 공식 ANYmal C 보행 정책에서 시작해 사용자 단계 **1..9**(정적 지형 level 0..8)를 차례로 학습하며, 500·10000 경계에서 끝나거나 하트비트·승인을 기다리지 않는다. 완료 PPO 업데이트는 **단계별(stage-local)** 로만 센다. 전체 누적 카운터는 없고, 승급하면 새 단계의 카운터가 0에서 시작한다. 한 업데이트는 고정 프로필의 8192 환경 × 32 전이이며 GUI에는 환경 1개만 보인다. 최신 실행 계약은 [GUI 학습과 배 접촉 도착 심사](docs/legacy/BELLY_DOCKING_WORKFLOW.md)다.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Install
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Start
```

직접 실행은 `python scripts/delivery_workflow.py train --gui --run runs/delivery/my-run --stage 1`이다. `python scripts/checkpoint_workflow.py train --gui`도 같은 실행기로 전달된다.

- **증거는 파이프라인이 만들고 판정하지 않는다.** 단계별 완료 업데이트가 500의 배수일 때마다 정확한 동결 `model_<N>.pt`와 그 정책의 현재 단계 새 시드 전체 2m 미션 2개(전체 영상·시계열·수치)를 남긴다. 10000의 배수에는 같은 pt로 단계 1..현재를 두 번씩 평가한 증거를 더한다. 평가는 새 시드와 랜덤 맵이며 평가 중 가중치를 학습하지 않는다.
- **판정은 외부 30분 하트비트가 한다.** 가장 최근 *완료된* 500 증거는 현재 단계의 유지(maintain)/교정(repair)에만 쓴다. 가장 최근 *완료된* 10000 증거만 유지/교정/승급(promote)에 쓰며, 승급에는 단계 1..현재 두 순회의 전 미션이 영상과 수치를 모두 통과해야 한다. 실패·보류·불확실이면 같은 단계에서 계속 학습한다. 승급 뒤 파이프라인이 `awaiting_stage_change`로 핸드오프하면 `resume --gui`로 새 단계를 시작하고, 단계 9에서는 승급 없이 교육과정 완료로 보고하며 학습을 이어 간다.
- **성공 기준(이전 과제 `delivery`):** 목표 원 안에서 발 3개 이상 지지로 0.5초 정지, 다리 굽힘, 원 안의 실제 부드러운 배 패드 지면 접촉, 화물 보존 1초 안정 유지.
- **중단은 사용자만 한다.** 낙상·정체·실패·심사 보류·교정 횟수·게시 오류는 수정 후 재시작할 사유이며 교정 횟수 제한은 없다.

**이전 과제 상태 (2026-10-01 기록, 현재 상태가 아님):** 사용자 stop이 활성이다(`runs/delivery/active-run.json`이 가리키는 마지막 run의 `state.json`: `user_stopped=true`, 2026-10-01 08:15 기록). 명시적 사용자 재개 요청 전까지 학습을 재시작하지 않는다. 이 계약으로 학습한 배 접촉 도착의 성공은 아직 확인하지 못했다(UNVERIFIED). 이전 계약("누적 500·1000·1500 경계에서 저장·평가 후 정지, 단일 환경")의 절차와 실행 근거는 [과거 문서](docs/legacy/DELIVERY_WORKFLOW.md)에 그대로 보존한다. 과거 실행은 모두 단계 1이었으므로 그 누적 수는 단계 1의 단계별 카운터와 같다. 배 접촉 정지 반경(.15m→.075m), 지면 기준 높이 잠재값, 보정된 상대 속도 보상, 트레이 마찰(1.0→.08) 같은 코드·자산 수정과 험지 동기 reset은 계약으로 정리됐지만 production run이 이 수정으로 학습한 결과는 없다(효과 UNVERIFIED, Trainlog는 적용 시점에 기록).

## 연구 비교군

2026-09-30 사용자 정정으로 주 운송 모델은 상자 내부 자유 화물, 지형은 경사·돌·단차·계단·틈 등으로 재정의했다. 현재 GPU 정지·초기 영상 결과는 기존 rail과 작은 요철 조건이다. 새 정의와 레퍼런스 검증은 [상자·험지 조사](docs/legacy/TERRAIN_AND_CARGO_RESEARCH.md)를 따른다.
- B0: empty/static nominal locomotion
- B1-D: dynamic payload domain randomization, payload state 미제공
- B1-H: history latent adaptation baseline
- B2 Oracle: true payload state 제공
- Proposed: sensor-history payload estimator + conditioned PPO actor

## 로컬 전략
초기 계획이며 1~3번의 환경 수 확장 순서는 현재 GUI 학습에 적용하지 않는다. 현재 GUI 학습은 `configs/gui_learning.json`의 고정 8192 환경 프로필이다. 사용자가 승인한 자원 측정 도구는 평지 단계 1에서 8192와 12288을 비교하는 `scripts/resource_probe.py`이다(유휴·독점 GPU가 아니면 거부하고, 외부 compute 프로세스·사람 stop·코드 드리프트에서는 추천하지 않는다). 실제 GPU 측정 결과는 아직 없고 추천은 root의 최종 측정을 기다린다. 험지 단계의 처리량과 VRAM 최대치는 측정하지 않았다(UNVERIFIED).

1. 1 env physics smoke test
2. 8/16/32 env benchmark
3. VRAM/throughput 기반으로 64/128 env 확장
4. 한 번에 한 학습 run만 수행
5. seed는 순차 실행
6. 기본 학습은 렌더링 비활성화. `train --gui`로 표시하고 전체·추적·화물·자유 시점을 선택한다

## 구조
```
src/loadshift_q/
  config.py
  physics.py
  estimator.py
  isaac/
    env_cfg.py
    mdp.py
    registry.py
    rsl_rl_cfg.py
scripts/
  preflight.py
  train.py
tests/
docs/
```

현재 코드의 CPU 단위 테스트는 물리식/추정기/설정 계약을 검증한다. 실제 Newton GPU 실행은 로컬 장비에서 별도 smoke test가 필요하다.

## 설계 문서

- [문서 목차](docs/README.md): 현재 운영·설계·리서치·학습 기록의 진입점.
- [현재 설계](docs/legacy/DESIGN.md)
- [ChatGPT 프로젝트의 설계 선택과 근거](docs/legacy/DESIGN_RATIONALE.md): 선택 이유, 변경 이력, 원출처, 현재 코드와의 차이.
- [구현 상태와 남은 검증](docs/legacy/IMPLEMENTATION_STATUS.md)
- [단계별 지형·적재 균형 실험](docs/legacy/BALANCE_EXPERIMENTS.md): 새 랜덤 험지 생성, GPU 정지 균형 기준 실험, 실제 결과와 재현 명령.
- [초기 체크포인트 미션·영상](docs/legacy/INITIAL_MISSION.md): 8kg 적재·전방 2m 목표, 평지·랜덤 요철의 실제 GPU 재생 결과.
- [GUI 학습·체크포인트 실행](docs/legacy/CHECKPOINT_WORKFLOW.md): 실시간 PPO 학습, 화면 없는 학습, 저장 정책 재생·녹화 명령과 확인 결과.
- [GUI 학습과 배 접촉 도착 심사](docs/legacy/BELLY_DOCKING_WORKFLOW.md): **최신 실행 계약.** 지속 파이프라인, 단계별 카운터, 500·10000 증거, 30분 하트비트 판정, 사용자 전용 중단, 배 접촉 성공 기준.
- [상자 운송·500 경계 평가 (과거 계약)](docs/legacy/DELIVERY_WORKFLOW.md): 이전 500 경계 정지·3-trial 계약과 2026-09-30 실행 근거를 보존한 문서. 사전학습 이식, 자유 화물, 목적지 설명 포함. 현재 성공·승급 규칙이 아니다.
- [상자 내부 화물·험지 조사](docs/legacy/TERRAIN_AND_CARGO_RESEARCH.md): 사용자 정정에 따른 주 물리 모델, 논문·공식 구현 근거와 geometry/contact 검증.
- [난이도 통과 기반 학습 설계 (초기 연구 설계)](docs/legacy/CURRICULUM_DESIGN.md): 지정 YouTube 레퍼런스, L0–L8 구성, 랜덤 맵·화물·재난 조건과 초기 승급 gate 초안. 현재 승급 규칙은 최신 실행 계약이 우선한다.

현재 GUI·속도·상자 수정 결과: [수정 보고](docs/legacy/CONTINUOUS_PIPELINE_CHANGE_REPORT.md). 실제 산출물 위치: [경로](docs/ARTIFACT_PATHS.md). 한 run의 원본은 `runs/delivery/<session_id>/stage_S/model_N/`, 실행 정보는 `runtime/<순번>-<작업>-s<S>-u<시작>/`, 로그는 `logs/learning/<session_id>/<실행 이름>/`에 둔다(프로그램 전용). 사람이 보는 게시본은 `training/<run>/stage<S>/u<NNNN>-v<버전>/`이다.
