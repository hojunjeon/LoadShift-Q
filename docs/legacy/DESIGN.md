# LoadShift-Q 상세 설계

> 2026-09-30 사용자 정정: 이 문서의 1축 rail MVP는 현재 코드의 초기 모델이다. 주 연구 목표는 **상자 내부의 독립 자유 강체와 복합 험지**로 바뀌었다. 최신 요구·구현법·레퍼런스·검증 범위는 [상자·험지 조사](TERRAIN_AND_CARGO_RESEARCH.md)를 따른다. 아래 기존 모델의 실행 결과를 새 목표의 운송 성능으로 적용하지 않는다.

> 최신 운영 계약(2026-10-01): 학습은 [GUI 학습과 배 접촉 도착 심사](BELLY_DOCKING_WORKFLOW.md)의 지속 파이프라인(단계별 카운터, 500·10000 증거, 외부 30분 하트비트 판정)을 따른다. 2026-09-30에 적용 목표로 지정한 "현재 난이도의 반복 미션 검증을 통과해야 다음 level을 여는" [난이도 통과 기반 설계](CURRICULUM_DESIGN.md)는 초기 연구 설계로 보존하며 현재 승급은 위 계약을 따른다. 기존 아래 학습 단계와 native 거리 기반 curriculum은 새 승급 gate의 구현 완료를 뜻하지 않는다. 아래 6절의 8→16→32 env 측정과 64/128 확장 계획은 초기 설계이며, 현재 GUI 학습의 환경 수는 `configs/gui_learning.json`의 고정 프로필이 정한다.

## 1. 문제 정의와 MVP
험지에서 4족 로봇이 무거운 화물을 운반할 때 화물이 몸체 위에서 이동해 시스템 CoM이 시간에 따라 바뀌어도 낙상 없이 속도 명령을 추종하는 것이 목표다.

MVP는 ANYmal C, body-x 방향 1축 rail, rigid payload, rough terrain, proprioceptive sensing, PPO 보행 정책으로 제한한다. 2축 payload, pendulum load, 계단, 실물 로봇은 MVP 제외다.

## 2. 최소 구성과 아키텍처
- Isaac Lab 3.0 EA kit-less
- Newton backend / MJWarp solver
- ANYmal C
- RSL-RL PPO
- passive prismatic payload joint
- temporal payload estimator
- 12-DoF leg action

데이터 흐름은 센서 → 1초 history → estimator → payload latent → actor → 12 joint targets 이다.

## 3. Payload physics
Payload는 base 질량을 숫자로 바꾸는 가상 모델이 아니라 실제 rigid body다. rail joint는 ±0.15 m이며 damping, smoothed Coulomb friction, soft bumper만 갖는 수동 자유도다. 정책 action에는 rail actuator가 없다.

Estimator target은 `[rho, dx, d_dx]`이며 rho는 payload/robot mass ratio, dx는 payload 이동으로 생긴 전체 시스템 x-CoM 상대 shift다.

## 4. Observation / Action
Actor 입력에서 simulator root linear velocity, terrain height scan, rail joint position/velocity, true payload mass/CoM을 제외한다. 사용 가능한 정보는 IMU 계열 신호, leg q/dq, previous action, velocity command, estimator output이다.

Physics dt는 5 ms, decimation 4, control dt는 20 ms(50 Hz)를 기본으로 한다. history는 약 1초를 목표로 한다.

## 5. 학습 구조
Estimator는 sensor history로 payload state를 지도학습한다. Proposed actor는 estimator output으로 condition된다. Oracle만 true payload state를 받는다. PPO gradient가 estimator target 정의를 훼손하지 않도록 estimator는 별도 supervised objective로 관리한다.

## 6. Training stages
1. 1-env physics smoke test
2. empty/static B0
3. dynamic payload robust baseline
4. Oracle
5. estimator dataset collection/fit
6. Proposed conditioned PPO
7. held-out evaluation

로컬 PC에서는 8→16→32 env 순서로 throughput/VRAM을 측정하고 안정적이면 64/128로 확장한다. 한 번에 한 run만 수행한다.

## 7. 비교 공정성
B0/B1-D/B1-H/B2/Proposed는 동일 ANYmal, terrain family, control rate, leg action limits, PPO budget을 공유한다. Oracle만 true payload state를 받는다. Proposed inference path에는 true rail state가 들어가지 않는다.

Train/test는 terrain와 payload 조건을 조합 단위로 분리하고 unseen combination test를 둔다.

## 8. 지표
- delivery success / fall rate
- commanded velocity RMSE
- roll/pitch RMS
- foot slip distance
- torque RMS
- positive mechanical work / CoT
- payload rail excursion/RMS velocity
- estimator MAE: rho, dx, d_dx
- payload disturbance 후 recovery time

성공 기준 수치는 실험 전 pilot 분포를 본 뒤 고정하고, 평가 데이터를 본 뒤 바꾸지 않는다.

## 9. 구현 순서와 완료 조건
- asset composition 생성
- passive rail physics 검증
- task registration
- RSL-RL smoke train
- estimator integration
- baseline/proposed 실험
- reproducible manifests
- final evaluation

현재 저장소는 코드 구조와 CPU core tests까지 포함한다. 실제 Newton/CUDA 통합 실행은 로컬에서 확인해야 완료다.

## 10. 리스크와 미결 사항
VRAM 8 GB는 full Isaac Sim 사용 여부를 결정하는 기준이 아니라, kit-less Newton에서 env 수를 결정하는 자원 제약으로 취급한다. GPU 모델/OS/CUDA가 아직 미확인일 경우 preflight 결과를 기록한다. Newton EA API 변경 가능성이 있으므로 Isaac Lab 버전을 commit/tag로 고정해야 한다.
