# 난이도 통과 기반 적재 운송 학습 설계

> 최신 사용자 계약: runtime 정적 지형 단계 1..9에서 **매 500 PPO 업데이트마다 1→현재를 새 시드로 두 번 순회**, 전 미션의 영상+수치 통과 시 승급한다. 도착 후 다리를 굽혀 원 안의 지면에 배를 1초 안정적으로 접촉해야 성공한다. 아래 3×100/95%/L0–L8 과제 묶음은 초기 연구 설계이며 [최신 운영 계약](BELLY_DOCKING_WORKFLOW.md)이 우선한다. 정적 9단계와 지각·재난 과제 완성을 구분한다.

설계일: 2026-09-30. 상태: **planned 수정 설계**. 학습 실행기·승급 판정·새 상자 주 환경을 구현하거나 이 설계의 난이도를 실제 통과시킨 결과는 아니다.

후속 구현: [상자 운송·500 경계 실행기](DELIVERY_WORKFLOW.md)를 추가했다. 상자·기본 보행 이식·목적지·매 episode 재생성·gate/개입 경로가 있으며 runtime terrain difficulty 0–4와 이 문서의 L0–L8 과제 단계는 구분한다. 고난도 지각·동적 재난은 잠금 상태다. 아래 설계안의 숫자와 구현·실행 증거를 섞지 않는다.

사용자 결정은 난이도에 따라 험난함을 구현하고, 현재 난이도를 통과해야 다음 난이도를 여는 것이다. 장애물과 재난 상황도 난이도에 포함할 수 있다. 상자 안의 독립 자유 화물이 움직이는 운송 목표를 유지한다.

## 1. 지정 영상에서 확인한 것

사용자 레퍼런스: AI Warehouse의 [AI Learns to Walk (deep reinforcement learning)](https://www.youtube.com/watch?v=L_4BPjLBF4E), 2023-04-23 공개, 8분 39초.

영상 설명, 제작자 [고정 댓글](https://www.youtube.com/watch?v=L_4BPjLBF4E&lc=UgyLpFkFyQKWQN7YH6F4AaABAg), 브라우저의 0:00·1:02·2:00·4:00·7:00·7:30·8:00 화면을 확인했다. 전체 영상의 연속 재생·전문 자막 분석은 수행하지 않았다.

| 제작자 설명의 단계 | 확인한 학습 변화 | LoadShift-Q에 적용할 원칙 |
|---|---|---|
| Room 1 | 목표 쪽 이동을 보상했더니 기어가는 행동이 생김 | 이동 거리만으로 성공을 판정하지 않음 |
| Room 2 | 자세·접촉·힘 사용 조건 추가 | 몸체가 지면에 닿는 이동과 유효한 보행을 구분 |
| Room 3 | 자세와 방향 전환 개선 | 직진 다음에 회전·경로 추종을 분리 학습 |
| Room 4 | 발 사용·걸음·움직임 부드러움 개선 | 4족의 허용 gait와 행동 변화·에너지를 평가 |
| Room 5와 시험 | 보행 보상 수정, 후반의 장애물 시험 | 운송 능력을 익힌 뒤 장애물 대응을 검증 |

제작자는 Unity ML-Agents/PPO, 200개 병렬 에이전트, 보상 추가·수정을 설명하며 일부 학습 초기화와 마지막 의사결정 빈도 변경도 밝힌다. 영상은 자동 승급 규칙을 공개하지 않는다. **아래 승급 기준은 우리 설계안**이며 영상의 구현을 확인한 값이 아니다. Unity로 프레임워크를 바꿀 이유는 없고 Isaac Lab·Newton·RSL-RL PPO를 유지한다. [지정 영상과 제작자 설명](https://www.youtube.com/watch?v=L_4BPjLBF4E)

가져올 원칙은 쉬운 과제부터 시작하고, 나쁜 보상 해법을 점검하고, 배운 능력을 다음 과제에 활용하는 것이다. 휴머노이드의 앞발·뒷발 교대나 최대 몸체 높이 보상을 ANYmal에 그대로 적용하지 않는다. 물리 200Hz·제어 50Hz도 비교 실험 동안 유지한다.

## 2. 난이도는 형상과 임무 조건을 함께 정한다

```text
LevelSpec
  terrain: 경사, 단차, 돌 크기/밀도, 틈 폭, 마찰
  obstacles: 통로 폭, 고정 장애물, 움직이는 장애물
  payload: 화물 질량, 마찰, 초기 위치, fixed/free 조건
  mission: 거리, 회전, 목표 속도, 제한 시간
  hazards: 사건 종류, 시점, 강도, 위치
  sensing: 필요한 센서, 노이즈/가림, 유효성 조건
```

레벨은 허용 범위를 고정하고, seed는 그 범위 안의 구체적인 맵·하중·사건을 결정한다. **학습·검증 모두 매 에피소드 재시작마다 같은 레벨 범위에서 새 시나리오와 지형 geometry를 생성한다.** 시작 위치만 바꾸거나 한 고정 맵을 계속 재사용하지 않는다. 이미지 장식만 달라지는 것도 난이도 변화로 판정하지 않는다.

### 에피소드 재시작 계약

```text
level N, episode k 종료
  → level N 유지
  → episode counter 증가, 새 terrain/payload/obstacle/event seed 산출
  → N의 허용 범위에서 새 맵·초기 상태·임무 생성
  → 동일 신경망·optimizer·정규화 상태로 episode k+1 학습
  → 여러 새 맵의 통과 증거가 쌓인 뒤에만 level N+1 unlock
```

- 돌·블록·장애물의 배치·크기·회전, 경사 방향, 계단 형상, 시작·목표 위치, 화물 초기 위치·질량·마찰, 재난 사건 시점은 해당 레벨의 규격 안에서 표본화한다. 규격 밖으로 난이도를 무작위 상승시키지 않는다.
- 학습 네트워크를 초기화하는 것이 아니라 **환경 에피소드만 재시작**한다. 한 맵에서 만든 적응 상태·이력 버퍼는 리셋하고, 학습한 가중치와 학습 진행 상태는 유지한다.
- 고정 master seed도 고정 맵을 뜻하지 않는다. `(split, run_seed, level, env_slot, episode_index)`에서 별도 seed를 산출하고 counter를 보존한다. 같은 episode ID를 명시적으로 replay하는 경우에만 동일 시나리오를 재사용한다.
- L0/L1의 순수 평지는 plane geometry가 같을 수 있다. 이때는 정의된 초기 자세·목표·명령 등으로 변동을 준다. 평지의 해시가 같다는 이유로 임의의 험지를 추가하지 않는다.
- 장애물과 지형이 있는 레벨은 geometry hash와 시나리오 파라미터로 실제 변화를 확인한다. 기본 운용에서 고정된 소수 맵 목록을 순환하는 방식으로 대체하지 않는다.
- 다른 정책을 공정하게 비교하거나 동일 실패를 재생할 때는 같은 검증 시나리오를 의도적으로 사용한다. 이 재사용과 학습 에피소드의 새 샘플링을 구분한다.
- validation/final Test의 seed·시나리오는 학습에 넣지 않는다. 승급은 처음 본 맵들에서 유지되는 능력으로 판정한다.

하나의 난이도 숫자는 학습 순서를 나타내고, 실제 구성은 위 파라미터로 기록한다. 각 지형 family의 난이도 0–1과 전체 미션 level은 별개다. 이후 레벨에서 모든 파라미터를 동시에 키우기보다 새 요인을 하나씩 추가한다.

## 3. 레벨 구성 초안

아래 숫자는 **초기 planned 값**이다. 물리·구동기·처리량 pilot에서 조정한 뒤 해당 gate 평가 전에 버전을 고정한다. 높은 레벨의 수행 가능성을 보장하지 않는다.

| 레벨 | 환경·임무 | 적재 조건 | 새로 배울 능력 |
|---|---|---|---|
| P0 사전 검증 | 상자 바닥·벽·자유 화물, 낙하·기울기·가감속·제동·회전·dt 수렴 | 여러 질량·마찰 | 물리 검증. 학습 난이도 통과로 계산하지 않음 |
| L0 자세 유지 | 평지, 10초 기립·작은 초기 자세 차이 | 빈 상자 | 학습한 정책의 지지·기립 |
| L1 기본 이동 | 평지 3m, 0.15–0.3m/s, 출발·정지·완만한 회전 | 빈 상자 | 기어가기 없이 보행·속도·정지 |
| L2 평지 적재 | 3m 운송, 가속·제동·90° 방향 전환 | fixed 2kg 진단 후 **free 2–4kg** | 관성에 따른 상자 내부 운동에 대응 |
| L3 낮은 험지 | 5–10° 경사·횡경사, 3–5cm 작은 돌·단차 | free 2–4kg | 지면과 화물 변화의 결합 |
| L4 보통 험지 | 10–15° 경사, 5–10cm 돌·블록, 돌 사이 간격·마찰 변화 | free 2–6kg | 불규칙 지지와 작은 미끄러짐 |
| L5 계단·통로 | 5–12cm 계단, 단 깊이 25–40cm, 오르내리기·고정 장애물·회전 통로 | free 2–6kg | 발 높이 조절과 상자 공간 확보 |
| L6 재난 후 잔해 | 고정 slab·돌 8–15cm, 5–10cm 홈/틈, 막힌 통로의 우회 가능한 경로 | free 2–8kg | 복합 장애물 운송. 정적 붕괴 후 환경 |
| L7 변화하는 장애물 | 저속 이동 장애물, 경로에 발생하는 소규모 낙하 강체 | L6 범위 유지 | 관찰·감속·대기·재진행. 감지 능력이 전제 |
| L8 복합 재난 | 잔해+마찰 변화+연속 진동 발판, 구현된 센서의 가림/노이즈를 각각 검증 후 조합 | 검증된 하중 범위 | 재난 proxy에서의 운송·회복·중단 판단 |

계단 높이 등은 앞선 [terrain 조사](TERRAIN_AND_CARGO_RESEARCH.md)를 출발점으로 한다. 한 레벨 안에 쉬운·중간·상한 조건을 포함하며 평가를 평균으로만 합치지 않는다. fixed cargo는 P0/L2의 진단이고 이후 주 실험은 free cargo다.

통로 폭은 로봇·상자의 실제 swept volume보다 여유 있게 생성한다. 목표까지 보행 가능한 경로가 없는 맵, 로봇의 도달 범위 밖의 틈, 경고·회피 기회가 없는 직접 낙석은 학습 과제로 섞지 않는다. 이런 조건은 별도 실패·중단 stress test로 구분한다. 지형의 실제 통과 가능성은 unloaded baseline과 물리 검사에서 확인한다.

### 재난을 실제 효과로 연결한다

- **붕괴 후 잔해:** 고정된 충돌 형상과 경로 차단을 사용한다. 실제 구조 붕괴 해석을 했다고 주장하지 않는다.
- **낙하물:** 생성 시점·초기 상태를 고정한 실제 강체가 중력·접촉으로 움직인다. cargo pose나 mass를 임의 변경해 대신하지 않는다.
- **지면 진동:** 연속 위치·속도를 갖는 kinematic 발판의 진동으로 정의한다. 지면을 순간이동시키지 않으며 지진 구조 응답 자체는 아니다.
- **연기·먼지·비:** 시각 효과만 그리면 정책 난이도가 올라간 것이 아니다. 실제 관측에 가림·노이즈가 반영되는 경우에만 sensor challenge로 계산한다.
- **움직이는 자갈·진흙:** granular/deformable 물리를 검증하기 전에는 L8의 구현된 항목으로 넣지 않는다.

## 4. 학습과 승급 판정

PPO의 기본 학습 루프를 활용하고, 별도 level 상태가 생성기와 평가기를 제어한다.

```text
P0 물리 통과
    ↓
L0 학습 → checkpoint 동결 → 새 validation 시나리오 평가
    ├─ 기준 미달: L0 학습 계속
    └─ 통과: checkpoint·증거 저장, L1 잠금 해제
L1 학습 → 같은 방식으로 평가 → ... → L8
```

권고 학습 비중은 **현재 level 80%, 이미 통과한 level 20%**다. L0에서는 100% L0다. 잠긴 미래 level은 0%이고 generator도 잠긴 범위의 조건을 샘플링하지 않는다. 이전 과제는 망각을 줄이기 위한 복습이다.

### 승급 gate 초안

| 조건 | planned 판정 |
|---|---|
| 후보 생성 | 후속 사용자 결정: 누적 완료 업데이트 500·1000·1500 경계마다 저장·영상 평가. 모든 저장 파일을 통과로 간주하지 않음 |
| 평가 모드 | PPO·정규화 통계·추정기 가중치 업데이트를 멈춘 동일 checkpoint로 평가 |
| 표본 | 현재 레벨의 새로운 validation 시나리오 100개. 요구 지형 family별 최소 20개, 부족하면 총수 증가 |
| 반복 | 서로 다른 시나리오 묶음 **3회 연속** 통과 |
| 현재 레벨 성공 | 각 묶음에서 미션 성공률 ≥95%, 각 요구 family ≥90% |
| 실패 제한 | 각 묶음에서 전복/몸체 지면 충돌·화물 이탈 0건. 성공률 미달의 다른 원인은 정체·시간 초과 등으로 별도 집계 |
| 이전 레벨 유지 | 이미 통과한 레벨별 별도 20개 복습 평가에서 성공률 ≥90%, 치명 실패 0건 |
| 물리·데이터 | NaN, contact overflow, 부정한 pose/mass 변경, 누락된 필수 시나리오가 있으면 gate 무효 |
| unlock | 증거가 모두 저장된 뒤에만 현재 level+1을 허용. 여러 level 건너뛰기 금지 |

100회와 95% 등은 영상·논문의 값이 아니라 초기 운영 기준이다. pilot 후 사전에 조정할 수 있지만 평가 실패를 보고 같은 결과를 통과시키도록 문턱을 낮추지 않는다. 이 표본으로 실물 안전성이나 95%의 모집단 성능을 인증하는 것도 아니다.

### 한 trial의 성공 정의

L0는 지정 시간 동안 지지·자세·구동기 조건을 만족해야 한다. L1 이후는 **목표 구역에 들어가 속도 0.05m/s 이하로 1초 정착**, 시간 내 도달, 허용 경로·구동기·몸체·화물 조건 만족을 요구한다. 목표 구역 반경 0.25m는 초기 후보이며 맵 scale에 맞춰 고정한다.

- 뒤집히거나 배로 기어 목표에 닿으면 실패다.
- 움직이지 않고 cargo 흔들림만 줄이면 시간·거리 조건에서 실패한다.
- 물체가 상자 안에서 움직이거나 벽에 닿는 것 자체는 실패가 아니다. 이탈·전도/뚜껑 위반·허용 충격 초과를 별도로 판정한다.
- 발의 정상적인 지면·계단 접촉과 몸체/상자의 금지 충돌을 구분한다.
- 높이 기준은 local terrain과의 clearance로 정의한다. 계단에 오른 로봇을 초기 origin 높이 하나와 비교해 판정하지 않는다.
- 더 낮은 실패 시간을 숨기는 자동 리셋과 성공 episode만의 집계를 사용하지 않는다.

각 gate는 해당 **checkpoint hash, 관측 스키마, reward 버전, physics/asset/level 설정**에 묶는다. 같은 level의 이전 checkpoint가 통과했어도 최신 checkpoint의 통과를 자동 승계하지 않는다. 학습·승급용 validation과 최종 Test 세트는 분리한다.

### 정체와 회복

같은 level에서 진전이 없으면 먼저 데이터·물리·미션 가능성·보상 악용을 확인한다. 이전 정상 checkpoint로 돌아갈 수 있지만 어떤 모델로 재개했는지 기록한다. 원인 없이 매 level마다 신경망을 초기화하거나 자동으로 보상·물리를 바꾸지 않는다.

새 level의 정책이 이전 level을 잊으면 승급을 멈추고 복습 비중을 높여 재검증한다. 과거 통과 기록은 해당 과거 checkpoint의 이력으로 보존한다.

## 5. 보상과 입력 변경

### 보상

L0의 기립 목표에서 L1의 이동 목표로 넘어가는 변화는 명시한다. L1 이후의 core 운송 보상은 level마다 의미를 바꾸지 않는다.

```text
reward = 목표 방향 진행 + 속도/방향 추종 + 유효 도착
         - 몸체 금지 접촉/과도한 자세 - 행동 급변 - 구동기 부담
         - 화물 상대 운동/충격 비용 - 정체/시간 초과
```

계수는 구현 전 pilot에서 고정하고 시간·질량을 정규화한다. 가속·제동에 따른 정상적인 화물 이동까지 없애려 하지 않는다. 외란 후 회복·충격·이탈·운송 결과를 함께 평가한다. 불필요한 특정 gait의 모양을 강제하지 않는다.

hard failure는 종료·실패 집계에서 판정한다. 큰 음의 보상 하나만 넣고 그 대신 더 큰 이동 보상으로 보상받을 수 있게 두지 않는다. 학습 과정에서 reward를 수정하면 새 버전으로 기록하고 해당 gate를 다시 평가한다.

### 관측과 능력 전제

화물은 fixed box에 결합된 독립 6-DoF rigid object다. XYZ 상대 CoM 상태와 변화율을 재정의하고 추정기 출력·actor 입력을 함께 수정한다. 실제 cargo 상태와 미래 재난 시점은 actor에 주지 않는다.

L5 이후의 경로·발 디딤 판단과 L7의 다가오는 장애물 감지는 현재 센서 이력만으로 충분하다고 가정하지 않는다. 설계상 local depth/range/height 측정과 목표 방향을 같은 모든 비교군에 제공한다. 관측 스키마는 L0 시작 전에 고정하고 낮은 level에서도 같은 크기의 입력을 유지한다. 없는/가려진 관측에는 유효성 mask를 둔다.

실제 움직이는 물체를 감지할 수 있는 backend를 먼저 검증한다. 고정 terrain용 ray caster가 동적 장애물을 자동 감지한다고 가정하지 않는다. 준비되지 않았으면 L7/L8을 잠긴 상태로 둔다. 영상의 멋진 시각 효과가 capability 검사를 대신하지 않는다.

근처 terrain geometry 전체를 정답으로 직접 넣는 모드와 noisy simulated sensor 측정 모드는 구분한다. cargo label·Oracle·critic의 특권 정보는 actor와 분리한다. 새 입력과 화물 모델 때문에 현재 `model_0.pt`의 47차원 스키마는 직접 호환되지 않는다.

## 6. 현재 코드에서 바꿀 지점

| 위치 | 현재 | 필요한 수정 |
|---|---|---|
| `scripts/build_asset.py`, scene config | tray + 1축 rail | compound box를 로봇에 fixed joint로 연결하고 cargo는 별도 rigid object로 생성 |
| `src/loadshift_q/isaac/env_cfg.py` | rough config 상속, rail action, terrain sensing 제외 | level별 terrain·payload·mission·센서 선택, rail action 제거, 새 입력 스키마 |
| terrain 생성 | 작은 noise field 또는 reference mesh 개별 생성 | 매 episode 재시작의 새 seed로 native generator·rock callback을 level 범위에서 실행. geometry·시나리오 저장 |
| curriculum term | native `terrain_levels_vel`는 이동 거리로 원점 level 변경 | 현재 허용 level 내부의 난이도 조절만 하거나 비활성화. 전역 unlock은 gate 결과로만 제어 |
| MDP/mission | 속도 명령 중심 | 목표 구역·시간·충돌·cargo retention·이벤트·실패 원인 추적 |
| 추정기·이력 | 3차원 head, 미완성 이력 경로 | 실제 센서 이력 누적, XYZ 상태·시간 수용 범위·새 normalization |
| 학습/평가 실행기 | 한 task를 native trainer에 전달 | `--level`·resume checkpoint·frozen validation·gate 결과를 연결하는 얇은 실행 경로 |
| checkpoint workflow | train/replay/video/status | level·schema·gate 기록을 표시하고 승급/실패 checkpoint를 같은 시나리오로 재생 |

추가 상태는 작은 `curriculum_state.json`으로 관리할 수 있다. 구현 시에는 한 level 규격과 한 gate 판정 함수부터 시작하며 level별 class나 별도 서버를 만들 필요가 없다. 상태 파일은 원자적으로 저장하고, 실패·중단 시 gate를 완료로 쓰지 않는다.

native `terrain_levels_vel`는 이동 거리와 명령 속도를 비교해 terrain origin을 올리거나 내린다. 목표 도착·상자 내 화물·장애물·재난 조건은 확인하지 않으므로 그것만 켜서 사용자 요구가 구현됐다고 보고하지 않는다. [고정 태그의 curriculum 구현](https://github.com/isaac-sim/IsaacLab/blob/ae37b028ea415c91ea2bc32609efcd759ed2b974/source/isaaclab_tasks/isaaclab_tasks/core/velocity/mdp/curriculums.py)

`TerrainGeneratorCfg.curriculum=True`는 난이도별 행을 구성한다. `TerrainImporter.update_env_origins`로 tile을 바꾸는 것과 새 collision mesh를 만드는 것은 다르다. **에피소드 내부에서는 geometry를 유지하고, 다음 에피소드가 시작될 때 실제 collision geometry를 새로 구성한다.** native reset이 arbitrary mesh hot swap을 제공한다고 가정하지 않는다. 최초 구현은 단일 환경에서 에피소드 경계의 scene/model 재생성을 먼저 검증하고, 벡터 환경 확대는 그 다음에 한다. 이것이 느리더라도 고정 atlas의 위치 변경을 새 맵 생성으로 보고하지 않는다. [Terrain API](https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.terrains.html)

scene를 재생성할 때 학습 네트워크·optimizer·정규화 상태를 보존하고, 종료/시간 초과·최종 관측 정보는 이전 에피소드의 값으로 전달해야 한다. 새 장면 관측으로 이전 장면의 종료 전이를 덮어쓰지 않는다. 벡터 환경에서는 종료하지 않은 다른 환경의 진행을 유실하거나 리셋 대기를 실제 학습 sample로 넣지 않는지 확인한다. 이 경로는 아직 구현·검증되지 않았다.

## 7. 구현 순서와 확인할 것

1. 새 box/free cargo와 센서 스키마를 확정하고 P0의 물리·좌표·접촉·구동기 검사부터 통과시킨다.
2. L0/L1과 gate를 먼저 구현한다. synthetic success/failure 입력으로 경계 판정을 검사하되 이를 GPU 수행 결과로 부르지 않는다.
3. 미통과 상태에서 상위 level 실행이 거부되는지, 통과 시 한 level만 열리는지, 실패·누락·NaN·cargo loss로 승급하지 않는지 검사한다.
4. 현재 checkpoint를 동결한 실제 validation 결과로 L0/L1 승급을 확인한다. 정지 PD benchmark가 신경망 checkpoint를 통과시켜 주지 않는다.
5. L2–L6을 하나씩 연결해 cargo·terrain 조건을 추가한다. 같은 level에서 연속 reset 시 새 geometry·시나리오가 생기는지, 동일 episode ID replay는 재현되는지, 가중치는 유지되고 이력은 리셋되는지 검사한다. safe spawn·미션 경로의 장애물 통과도 확인한다.
6. 감지·정지·재진행 능력을 확인한 후 L7과 구현 가능한 L8 요소를 개별 검증한다.
7. 복합 조건과 held-out final Test, multiple training seeds, ablation을 수행한다.

학습은 headless, 한 GPU에서 한 학습 run을 유지한다. 새 box·sensor·hazard 환경은 8/16/32 env 처리량·VRAM을 다시 측정해 개수를 정한다. 영상의 200 병렬 환경을 로컬 8GB에 그대로 적용하지 않는다. 기존 30분 감시는 읽기와 유의미한 상태 알림을 맡으며, 영상이나 평균 보상만으로 승급시키거나 physics/reward를 자동 수정하는 주체가 아니다.

## 8. 영상·결과 기록과 연구 비교

```text
run manifest: code/physics/assets/level/schema/reward 버전, seed
checkpoint: policy/normalizer/optimizer와 해당 level
trial results: 목표 도착·시간·충돌·cargo loss·회복·지형 hash
gate result: 각 family/묶음의 분모·성공·실패, 이전 level 유지
curriculum state: 허용 level, 현재 학습 level, 평가 후보 checkpoint
video: level·seed·cargo 조건을 식별할 수 있는 대표 성공과 실패
```

같은 checkpoint와 seed로 영상을 재생하고, 새 validation 성능·실패 분포·승급 이유를 함께 보여 준다. 한 편의 성공 영상과 전체 분모를 혼동하지 않는다.

개발 목적의 adaptive curriculum에서는 정해진 연산 예산 동안 최고 통과 level·승급까지의 전이 수를 비교할 수 있다. **명시적 cargo 추정의 기여**를 확인할 최종 연구에서는 각 정책의 gate 속도 때문에 학습 분포가 달라지는 confound를 관리한다. 공통 level schedule·전이 예산 또는 사전 고정된 비교 프로토콜을 사용하고, held-out 평가 조건은 같게 한다.

## 9. 확인 범위와 참고

- 지정 YouTube: 설명·제작자 고정 댓글·여러 시각의 화면을 확인. 자동 gate 구현·수치 threshold·소스 코드는 공개 근거에서 확인하지 못함.
- [Rudin 논문](https://proceedings.mlr.press/v164/rudin22a/rudin22a.pdf): terrain 종류별 단계적 난이도의 근거. 현재 설계의 미션/cargo gate를 그대로 제공하는 문헌은 아님.
- [Miki 본문·부록](https://leggedrobotics.github.io/rl-perceptiveloco/assets/pdf/wild_anymal.pdf): 실제 terrain와 perception 한계의 근거. 영상과 다른 연구임.
- 현재 source와 앞선 [상자·험지 조사](TERRAIN_AND_CARGO_RESEARCH.md)를 대조했다. 새 curriculum runtime·level 통과·정책 학습·재난 운송 성능은 아직 **UNVERIFIED**다.
