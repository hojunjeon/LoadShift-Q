# 구현 상태

## 사용자 정정과 최신 목표

- 최신 사용자 변경: [49입력 배 접촉 도착·두 순회 심사](BELLY_DOCKING_WORKFLOW.md)를 500 업데이트 경계에 연결. GUI 스킬, GPT 6.1 Sol high 기본 속도 실행기, 같은 단계 보완/롤백 최대 2회 교정 경로 구현. 실제 성공 학습·승급 여부는 devlog 실행 근거를 따른다.

- 새 기본 실행 경로: [상자 운송·500 경계](DELIVERY_WORKFLOW.md). 상자·자유 화물·목적지·시점 전환, 공식 보행 이식, 절대 업데이트 경계 저장·영상/수치 gate·stop/resume/correct 구현. 단일 환경이며 Proposed 추정기·고난도 재난을 완성한 결과는 아님

- 최신 학습 방식은 [난이도 통과 기반 설계](CURRICULUM_DESIGN.md). L0–L8과 전역 승급 gate는 계획이며 runtime 연결·실제 통과는 아직 미검증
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

## 로컬에서 확인됨 (2026-09-30, [LOCAL_SETUP.md](LOCAL_SETUP.md))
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
- 1/8/16/32 env throughput와 peak VRAM
- RSL-RL smoke training
- estimator observation-history 실시간 연결

CPU 테스트 통과와 Newton 학습 성공은 다른 조건이다. 둘을 혼동하지 않는다.
