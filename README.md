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

## 운송 학습
```powershell
python scripts/checkpoint_workflow.py train --gui
```
공식 ANYmal C 보행 정책에서 시작해 누적 500·1000·1500 경계마다 저장·영상·수치 평가를 진행한다. 매 에피소드 scene 재생성을 위한 현재 기본은 단일 환경이다. [중단·재개·자동 교정과 검증 범위](docs/DELIVERY_WORKFLOW.md).

최신 승급은 **1→…→현재 단계**를 새 맵으로 두 번 순회하고, 원 안에 정지한 뒤 다리를 굽혀 배를 지면에 1초 안정적으로 대야 통과한다. `$loadshift-gui-learning`과 GPT 6.1 Sol high 기본 속도 컨트롤러는 [새 실행 계약](docs/BELLY_DOCKING_WORKFLOW.md)을 따른다.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Install
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Start
```

## 연구 비교군

2026-09-30 사용자 정정으로 주 운송 모델은 상자 내부 자유 화물, 지형은 경사·돌·단차·계단·틈 등으로 재정의했다. 현재 GPU 정지·초기 영상 결과는 기존 rail과 작은 요철 조건이다. 새 정의와 레퍼런스 검증은 [상자·험지 조사](docs/TERRAIN_AND_CARGO_RESEARCH.md)를 따른다.
- B0: empty/static nominal locomotion
- B1-D: dynamic payload domain randomization, payload state 미제공
- B1-H: history latent adaptation baseline
- B2 Oracle: true payload state 제공
- Proposed: sensor-history payload estimator + conditioned PPO actor

## 로컬 전략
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

- [현재 설계](docs/DESIGN.md)
- [ChatGPT 프로젝트의 설계 선택과 근거](docs/DESIGN_RATIONALE.md): 선택 이유, 변경 이력, 원출처, 현재 코드와의 차이.
- [구현 상태와 남은 검증](docs/IMPLEMENTATION_STATUS.md)
- [단계별 지형·적재 균형 실험](docs/BALANCE_EXPERIMENTS.md): 새 랜덤 험지 생성, GPU 정지 균형 기준 실험, 실제 결과와 재현 명령.
- [초기 체크포인트 미션·영상](docs/INITIAL_MISSION.md): 8kg 적재·전방 2m 목표, 평지·랜덤 요철의 실제 GPU 재생 결과.
- [GUI 학습·체크포인트 실행](docs/CHECKPOINT_WORKFLOW.md): 실시간 PPO 학습, 화면 없는 학습, 저장 정책 재생·녹화 명령과 확인 결과.
- [상자 운송·500 경계 평가](docs/DELIVERY_WORKFLOW.md): 새 기본 경로, 사전학습 이식, 자유 화물, 목적지, 영상·수치 gate와 자동 개입.
- [상자 내부 화물·험지 조사](docs/TERRAIN_AND_CARGO_RESEARCH.md): 사용자 정정에 따른 주 물리 모델, 논문·공식 구현 근거와 geometry/contact 검증.
- [난이도 통과 기반 학습 설계](docs/CURRICULUM_DESIGN.md): 지정 YouTube 레퍼런스, L0–L8 구성, 랜덤 맵·화물·재난 조건과 승급 gate.
