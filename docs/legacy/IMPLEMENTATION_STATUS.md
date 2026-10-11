# 구현 상태

## 사용자 정정과 최신 목표

- 최신 실행 계약(2026-10-01): [GUI 학습과 배 접촉 도착 심사](BELLY_DOCKING_WORKFLOW.md). 학습은 하나의 지속 파이프라인이고 PPO 완료 업데이트는 **단계별(stage-local)** 로만 센다. 전체 누적 카운터는 없고 승급하면 새 단계가 0에서 시작한다. 단계별 500의 배수마다 동결 `model_<N>.pt`와 그 정책의 현재 단계 새 시드 전체 2m 미션 2개를, 10000의 배수에는 같은 pt의 단계 1..현재 두 순회를 더해 만든다. 파이프라인은 pass/fail 판정과 승급을 하지 않는다. 외부 30분 하트비트가 500 증거로는 현재 단계의 유지/교정만, 10000 증거로는 유지/교정/승급을 결정한다. 교정 횟수 제한은 없고 학습 중단 권한은 사용자에게만 있다.
- **사용자 stop이 현재 활성이다.** `runs/delivery/active-run.json`이 가리키는 마지막 run의 `state.json`이 `user_stopped=true`(2026-10-01 08:15 기록, 사유: 모든 학습·컨트롤러·하트비트 정지 요청)이며, 명시적 사용자 재개 요청 전까지 학습을 재시작하지 않는다.
- 이 계약의 코드 구현과 검사 결과는 이 문서가 아니라 devlog의 새 번호가 기록한다. 새 계약으로 학습한 배 접촉 도착의 성공은 확인하지 못했다(UNVERIFIED). devlog에 기록된 가장 최근 심사(이전 계약의 1000 경계 두 순회)는 0/2 실패다([261001.md](devlog/261001.md) 036).
- 구현된 지형은 정적 단계 9개(level 0..8)다. 동적 장애물·재난, 고난도 지각, Proposed 센서 이력 추정기, 통계적 최종 인증은 보류(미구현)이며 잠금 상태다. 정적 단계 통과를 이들의 성능으로 보고하지 않는다. 현재 잠금 해제된 단계는 1뿐이다(`runs/delivery/curriculum-state.json`의 `unlocked_level=0`).
- 자원: 평지 단계 1의 8192 환경 한 점 관측(NVIDIA 전체 VRAM 약 4.45GB, 약 40.9k transitions/s)이 전부다. 최대 효율과 험지 처리량은 주장하지 않는다(UNVERIFIED). `configs/gui_learning.json`은 실제 측정이 정당화하고 root가 선택하기 전에는 바꾸지 않는다. 8192와 12288을 비교하는 `scripts/resource_probe.py`는 유휴·독점 GPU(외부 compute 프로세스 없음)를 요구하고, 외부 compute PID·사람 stop·코드/자산 드리프트에서는 부분 보고서만 남기고 추천하지 않는다. 실제 GPU 측정 결과는 아직 없고 추천은 root의 최종 측정을 기다린다.
- 승급 경로(계약): `promote`는 정식 경로 `<run>/model_<N>/full-sweep`의 통과한 10000 증거에만, 단계 9 미만에서만 쓴다. 파이프라인이 `awaiting_stage_change`로 핸드오프하면 `resume --gui --run <resume_run>`으로 새 단계를 0부터 시작하고 핸드오프는 한 번만 소비된다. 단계 9의 통과한 10000 증거는 교육과정 완료 보고와 유지이며 `promote`도 stop도 하지 않는다. 구현·검증은 devlog의 새 번호를 따른다.
- 물리·제어 수정(코드·자산, production 미적용): 트레이 마찰 1.0→.08(자산 v2), 제동 진입·정지 반경 .15→.075m, 지면 기준 높이 잠재값(최댓값은 실제 패드 접촉), 보정된 상대 속도 보상. 49입력, 성공 원 반경 .25m와 물리 유지 기준은 불변이다. 적용된 학습 수정은 production run이 실제로 쓸 때 Trainlog에 기록하며 효과는 UNVERIFIED다.
- 험지 reset: 훈련용 험지는 모든 세계가 종료된 뒤 새 batch 지도를 만든다(진행 중 미션을 timeout으로 자르지 않음). 전역 geometry 재구성 비용과 메모리 상한은 측정하지 않았다(UNVERIFIED). 목표 지면 높이 조회는 색인 일괄 질의(`terrain_lookup`)를 쓴다.
- 이전 실행 경로: [상자 운송·500 경계](DELIVERY_WORKFLOW.md)는 **과거 계약**(누적 500에서 저장·평가 후 정지, 3-trial gate, 단일 환경, 같은 경계 최대 2회 교정)과 2026-09-30 실행 근거를 보존한 문서다. 상자·자유 화물·목적지·시점 전환, 공식 보행 이식은 현재 실행기에도 이어진다. Proposed 추정기·고난도 재난을 완성한 결과는 아니다.
- 난이도 구성: 현재 승급은 위 계약(10000 증거, 하트비트 판정)을 따른다. [초기 연구 설계](CURRICULUM_DESIGN.md)의 L0–L8 과제 단계와 3×100·95% gate 초안은 초기 계획으로 보존하며 runtime 단계 1..9와 번호가 다르다.
- 새 운송 실행기에 고정 상자·독립 자유 화물을 연결. 기존 등록 task의 rail은 `--legacy` 진단 경로에 남음
- 험지는 경사·돌·단차·계단·틈 등으로 구분. 기존 작은 요철 정지 실험은 전체 험지 운송 결과가 아님
- [조사·실행 검증](TERRAIN_AND_CARGO_RESEARCH.md): 8종×2 seed의 native geometry 재현 검사와 실제 Newton/MJWarp GPU 상자 접촉 시험 완료. 로봇 운송·관성·새 지형 주파는 미검증

## 구현됨
- 로컬 전용 하드웨어 프로파일
- passive rail force model
- payload state 정의
- causal temporal estimator
- Isaac Lab task registration
- ANYmal C rough config 상속
- 12-leg-action contract
- generated USD payload composition script
- RSL-RL PPO config
- CPU 단위 테스트와 GitHub Actions

## 로컬에서 확인됨 (2026-09-30, [LOCAL_SETUP.md](../LOCAL_SETUP.md))
- GPU: RTX 4070 Laptop 8 GB, torch 2.11.0+cu128, CUDA runtime 12.8
- Isaac Lab 3.0 EA(`v3.0.0-EA`) kit-less 설치, Cartpole·ANYmal-C rough Newton 스모크 학습
- generated USD가 Newton에서 13관절 articulation으로 로드됨(`payload_slide` 포함). 초기 배치 오류는 이후 균형 실험 작업에서 xform 순서를 수정함

## 단계별 균형 실험에서 확인됨 (2026-09-30)
- [BALANCE_EXPERIMENTS.md](BALANCE_EXPERIMENTS.md): 7단계×3회, 실제 Newton/MJWarp GPU 정지 균형 실험 완료
- 새로 생성한 험지 12개의 collision geometry 해시가 모두 다르고, 2개는 seed 재생으로 원본 geometry와 일치
- 기본 자세 PD(kp=80, kd=5)에서 19/21회가 10초 유지 기준을 완료. 큰 요철+고정 하중 1회와 큰 요철+이동 하중 1회는 기준 미달
- fixed tray와 empty/fixed/sliding 화물 자산, 12다리 관측 whitelist, 매 물리 step의 레일 힘 경로와 EA effort API 사용
- CPU 테스트 17건 통과. 이 결과는 정지 균형 기준 측정이며 적재 적응 보행 학습 성능이 아님

## 로컬 실행 후 검증 필요
- 추정기와 조건부 actor의 학습·추론 연결 및 이력 버퍼 누적
- 1/8/16/32 env throughput와 peak VRAM (초기 계획 규모. 현재 GUI 학습 프로필은 8192 환경 고정이며 자원 상태는 위 "자원" 항목을 따른다)
- RSL-RL smoke training
- estimator observation-history 실시간 연결

CPU 테스트 통과와 Newton 학습 성공은 다른 조건이다. 둘을 혼동하지 않는다.
