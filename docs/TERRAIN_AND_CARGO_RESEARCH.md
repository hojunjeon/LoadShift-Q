# 상자 내부 이동 화물과 험지 구현 조사

확인일: 2026-09-30. 사용자 요청: 등에 달린 단순 구조를 실제 상자 내부 이동 물체로 바꾸는 물리적 근거와, 작은 요철을 넘어서는 험지의 종류·구현법·레퍼런스를 확인한다.

## 1. 현재 구현에서 잘못 좁힌 부분

영상의 구조는 벽이 없는 얇은 tray와 1축 prismatic joint에 연결된 화물이었다. 화물은 앞뒤로만 움직이며 상자 바닥·벽과의 자유 접촉을 표현하지 않는다. 영상의 지형은 원시 높이 표본 ±1.5cm의 작은 요철이었다. 이 둘은 초기 단순화 시험이며 사용자가 설명한 상자 내부 이동 화물과 복합 험지 운송의 대표 환경이 아니다. [현재 자산 생성 코드](../scripts/build_asset.py), [기존 실험 조건](BALANCE_EXPERIMENTS.md), [초기 영상 조건](INITIAL_MISSION.md)

원인은 초기 rail MVP 가정을 이후의 실제 운송 요구로 계속 사용하고, 작은 무작위 높이 변동을 험지 전체로 부른 것이다. 앞으로는 **형상·크기·접촉 모델·자유도와 해당 시험의 범위**를 함께 명시한다. 종전 19/21 정지 유지 결과와 초기 모델 실패 영상은 기존 조건의 관측 기록으로 남기며, 아래 수정 환경의 성능으로 사용하지 않는다.

사용자 요구에 맞는 주 모델은 **로봇에 고정된 실제 상자 + 내부의 독립적인 자유 강체 화물**이다. rail 모델은 제한된 비교·진단용이다. 실제 로봇에 결합한 새 주 환경은 아직 구현·학습 검증이 필요하고, 이번 조사에서는 지형 geometry와 상자 접촉을 별도로 실행 검증했다.

## 2. 레퍼런스에서 말하는 험지

험지는 단일 높이 노이즈로 정의하지 않는다. 발의 지지 높이·면적·경사·연속성·마찰과 몸체 통과 공간이 달라지는 지형이다. 위험도는 로봇의 크기·가동 범위·시야·속도·하중·정책에 따라 달라지므로, 특정 cm 값을 모든 로봇에 통용되는 험지 기준으로 삼지 않는다. 이는 아래 문헌과 공식 환경 종류를 프로젝트에 적용한 해석이다.

| 일차 자료 | 확인한 내용 | LoadShift-Q에 적용할 점 | 한계 |
|---|---|---|---|
| Rudin 등, *Learning to Walk in Minutes* | §3.1과 Fig.2에 8m 타일, 평지·경사·불규칙 높이·분리 장애물·계단을 사용. 예시: 높이 변화 0.1m, 경사 25°, 계단 깊이 0.3m·높이 0.2m, 장애물 높이 최대 0.2m | 지형 종류별 난이도를 올리고 실제 타일을 통과했는지 평가 | 논문 수치는 우리 적재 로봇의 능력이 아님. 이 정책도 주변 terrain measurements를 사용함 |
| Miki 등, *Learning robust perceptive locomotion for quadrupedal robots in the wild* | 본문은 자연·도시 환경에서 ANYmal 실험. 부록 S4에 큰 단차·격자형 단차·상자·계단 등 생성 방법 | 실제 험지는 불규칙 접촉과 지각 오차도 포함. 계단의 수직 면을 보존 | 깊이 지각과 proprioception을 결합한 연구로, 현재의 센서 이력만 있는 모델과 동일하지 않음 |
| 설치된 Isaac Lab `ROUGH_TERRAINS_CFG` | 계단 높이 0.05–0.23m, random grid 높이 범위 0.05–0.20m, rough noise 0.02–0.10m와 경사 등 포함 | 이미 있는 native generator를 활용하고 임의의 단일 noise field로 축소하지 않음 | 기본 random grid는 높이를 양·음 방향으로 표본화. 구성값은 성능·안전 보증이 아님 |
| MULE, *Multi-Terrain and Unknown Load Adaptation for Effective Quadrupedal Locomotion* | 동적 하중 적응을 다루고 실물에서 freely moving masses를 포함한 하중 변화를 보고 | 하중 정보·보행 보정의 비교 연구로 참고 | 구체적인 상자 내부 자유 강체 궤적 검증으로 사용하지 않음. 시뮬레이션의 4초마다 ball mass resampling은 수동 운동과 다른 방법 |

직접 확인한 원문: [Rudin 논문 PDF](https://proceedings.mlr.press/v164/rudin22a/rudin22a.pdf), [Miki 본문·부록 PDF](https://leggedrobotics.github.io/rl-perceptiveloco/assets/pdf/wild_anymal.pdf), [고정 commit의 공식 rough 설정](https://github.com/isaac-sim/IsaacLab/blob/ae37b028ea415c91ea2bc32609efcd759ed2b974/source/isaaclab/isaaclab/terrains/config/rough.py), [MULE arXiv](https://arxiv.org/abs/2505.00488), [IEEE record](https://ieeexplore.ieee.org/document/11242040/).

Miki 부록 S4의 범위는 큰 단차 최대 0.4m, grid-step 높이 0.05–0.4m·폭 0.2–0.7m, stairs 깊이 0.25–1m·높이 0.01–0.22m, boxes 최대 높이 0.25m다. 부록은 height map으로 만든 계단 면이 정확히 수직이 아니면 정책이 그 형상을 이용해 실물 전이가 나빠졌다고 설명한다. 따라서 계단을 흐린 높이 필드로만 근사하지 않고 수직 riser를 가진 box/mesh geometry로 만든다. 이 최대치를 초기 적재 실험에 그대로 적용하지 않는다. [Miki S4](https://leggedrobotics.github.io/rl-perceptiveloco/assets/pdf/wild_anymal.pdf)

## 3. 실제 험지의 구성과 구현 방법

| 종류 | 표현할 물리적 특징 | 현재 엔진에서의 구현 | 초기 계획값과 확장 |
|---|---|---|---|
| 경사·횡경사 | 몸체가 지속적으로 기울고 화물에 경사 방향 중력이 작용 | `HfPyramidSlopedTerrainCfg`; 기울기 방향을 별도 표본화 | 5–10° 시작, 검증 후 15–20°. 횡경사도 별도 cell |
| 계단·단차 | 발을 들어 올려야 하는 높이, 수직 면, 올라가기·내려가기의 차이 | `MeshPyramidStairsTerrainCfg`, inverted stairs, 또는 실제 stair box 조립. 수직 면 보존 시 `convert_to_heightfield=False` | 단 높이 5–10cm 시작, 이후 15–20cm 검토. 깊이 25–40cm 후보 |
| 불규칙 블록·돌 | 서로 다른 지지 높이·면적·가장자리 | `MeshRandomGridTerrainCfg`; 바위 모양은 별도 convex rock geometry를 terrain mesh에 배치 | 5–10cm에서 시작하여 10–20cm 검토. 블록과 자연 바위 proxy를 구분 |
| 잔해·기울어진 판 | 부분 지지·경사 면·충돌 위험 | `MeshRepeatedBoxesTerrainCfg` 또는 fixed convex slabs 배치 | 높이·크기·회전·밀도 표본화. 초기에는 움직이지 않는 잔해 proxy |
| 홈·틈 | 지지면이 끊기거나 발이 빠질 수 있음 | `MeshGapTerrainCfg`, pit 또는 별도 지면 조각 | 틈 폭 5–10cm부터. 넓은 gap은 보행 범위를 넘을 수 있어 별도 확장 |
| 디딤돌 | 작은 지지 면적과 돌 사이의 간격 | `HfSteppingStonesTerrainCfg` 또는 개별 stone mesh | 발 크기·다리 도달 범위에 맞춘 stone 폭과 5–15cm 간격 후보 |
| 미끄러운 구간 | 같은 형상이어도 마찰 한계가 달라짐 | 물리 material·friction patch. 마찰 값을 로그에 기록 | 마찰 범위는 실측 또는 pilot 후 고정 |
| 움직이는 자갈·모래·진흙 | 지면 자체의 이동·침하·변형 | 동적 다수 강체, granular 또는 deformable 모델이 별도로 필요 | 고정 돌 mesh나 낮은 friction만으로 같은 물리라고 주장하지 않음 |

위 초기 범위는 **planned 설계 후보**다. 공식 API의 terrain families는 확인했지만 적재 상태에서 해당 경계를 통과하는 능력은 아직 측정하지 않았다. [Isaac Lab terrain API](https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.terrains.html)

높이 필드는 일반적인 경사·지면 변화에 적합하고, triangle mesh나 convex primitives는 수직 면·틈·겹친 형상을 보존하는 데 사용한다. Newton/MJWarp에서는 최종 collision 표현까지 확인해야 한다. 보이는 texture만 바꾸거나 shader상의 바위를 붙이는 것으로 물리 험지를 구현했다고 판정하지 않는다. 실제 mesh·contact·발 디딤 위치를 검사한다.

### 맵 재생성과 평가

1. 지형 종류·난이도와 seed를 정한다. 높이뿐 아니라 장애물 크기·밀도·배치·회전, 경사 방향, gap 폭 등을 표본화한다.
2. 생성된 mesh를 collision에 연결하고, visual과 collision의 위치·scale가 같은지 확인한다.
3. 시작 영역을 안전한 flat patch로 잡되 **미션 경로는 실제 장애물을 가로질러야 한다.** spawn platform에서 서 있는 시험을 험지 주파로 부르지 않는다.
4. trial마다 새 geometry를 만들고 seed·정점·면·해시·material을 보존한다. 비교 정책들은 동일한 생성 시나리오를 사용한다.
5. 같은 seed 재생성은 같은 geometry여야 하고, 다른 trial의 geometry는 달라야 한다. NumPy만 아니라 Torch RNG도 사용하는 native generator가 있어 둘 다 관리한다.
6. 학습 atlas의 spawn 위치만 바꾸는 curriculum과 완전히 새로운 map 생성은 구분한다. test는 학습과 다른 seed뿐 아니라 지형×하중 조합도 분리한다.

## 4. 상자 내부 화물의 올바른 물리 모델

```text
ANYmal C base
  └─ fixed joint → 상자 rigid body
       ├─ 바닥 collision box
       ├─ 앞/뒤/좌/우 벽 collision boxes
       └─ 내부 공간

독립 cargo rigid body
  └─ 위치 XYZ + 회전 XYZ의 6 자유도
       중력·상자 접촉·마찰·충돌로만 이동
```

상자는 하나의 몸체에 바닥과 네 벽의 볼록 형상을 붙여 내부 공동을 남긴다. MuJoCo의 일반 convex collision 경로는 비볼록 mesh를 convex hull로 취급하므로, 빈 상자의 외형 mesh 하나만 사용하면 내부가 막힌 충돌 형상이 될 수 있다. 다섯 primitive의 compound collider는 이 오해를 피하는 최소 구성이다. [MuJoCo collision/convex decomposition](https://mujoco.readthedocs.io/en/latest/computation/index.html#convex-decomposition)

화물은 로봇 articulation과 분리된 `RigidObject` 또는 Newton free body로 만든다. 레일·화물 구동기·위치 강제 변경을 연결하지 않는다. Newton `ModelBuilder.add_body()`는 6-DoF free joint를 가진 단일-body articulation을 생성하며 primitive shape를 같은 body에 붙일 수 있다. Isaac Lab에서는 scene의 별도 `RigidObjectCfg`로 연결하는 경로를 확인했다. [Newton ModelBuilder](https://newton-physics.github.io/newton/api/_generated/newton.ModelBuilder.html), [Isaac Lab rigid object API](https://isaac-sim.github.io/IsaacLab/main/source/api/lab/isaaclab.assets.html#rigid-objects)

초기 상자 후보는 외형 0.50×0.36m, 바닥·벽 두께 0.02m, 벽 높이 0.20m, 화물 한 변 0.12m다. 치수와 질량은 몸체·다리 간섭 및 구동기 여유 검증 후 고정한다. 천장이 없는 상자라면 전복·이탈은 실패로 기록한다. 뚜껑을 쓴다면 실제 충돌 면을 추가하며, 투명한 시각화와 물리적 밀폐는 구분한다.

이동 중에는 몸체 가감속·제동·회전·기울기가 상자 접촉을 통해 화물 운동을 만든다. 세계 좌표 물리 엔진이 관성과 중력을 계산하므로, 몸체 가속에 따른 관성력을 화물에 다시 수동으로 더해 이중 계산하지 않는다. friction·restitution·물체 형상·질량·회전 관성을 함께 관리하고, 질량을 바꿀 때 관성도 일관되게 바꾼다.

### CoM 상태와 추정기 변경

상자 내부 자유 이동에서는 기존 `[rho, dx, d_dx]` X축 상태만으로 부족하다. XYZ의 상대 CoM 이동과 변화율을 기록하고, 최소 XY 추정 또는 `[rho, delta_com_xyz, delta_com_velocity_xyz]` 7차원 후보를 검토한다. 이는 **planned 변경**이며 기존 3차원 추정기가 새 상태를 추정한다고 주장하지 않는다.

```text
m0 = robot + fixed box mass
mp = cargo mass
delta_com_B = mp / (m0 + mp) * (cargo_com_B - reference_cargo_com_B)
```

전체 시스템 CoM은 로봇·상자·화물의 실제 body mass/CoM을 합산해 평가한다. actor에는 실제 화물 상태를 직접 주지 않고, 시뮬레이터 정답은 추정기 label·Oracle·평가 경로로 분리한다. 순간 관측으로 질량·위치를 유일하게 식별할 수 있다는 보장도 두지 않는다.

## 5. 이번에 실행한 레퍼런스 체크

[검증 실행기](../scripts/terrain_cargo_reference_check.py)는 현재 기본 학습 환경을 대체한 코드가 아니라 별도의 geometry/contact research check다.

| 검사 | 결과 | 근거 수준 |
|---|---|---|
| Native terrain generator로 경사·상하 계단·블록·fixed rock proxy·잔해 proxy·틈·디딤돌 생성 | 8종×2 seed의 mesh 16개 생성. 동일 seed 재생 해시 일치, 각 종류의 두 seed는 서로 다름 | **static:** 생성·재현성. GPU 주행·등반 성공 아님 |
| 상자 수평, 독립 8kg cube, 중력·접촉만 적용 | 바닥 위에 정착하고 벽 범위 안에 유지 | **observed:** Newton/MJWarp GPU contact bench |
| 같은 상자를 초기 15° 기울기로 고정 | X축 이동 폭 약 0.175m, 최종 중심 약 0.170m. 벽·바닥을 통과하지 않음 | **observed:** 레일·외력·실행 중 pose 덮어쓰기 없는 자유 강체 |
| 로봇에 장착한 상자와 이동 정책의 관성·험지 통과 | 이번 확인에 포함하지 않음 | **UNVERIFIED:** 주 환경 연결과 추가 실행 필요 |

접촉 시험은 0.0025s timestep, 4초, 초기 마찰 계수 0.05의 **고정 상자 기울기 시험**이다. 이 낮은 마찰 계수를 실제 상자 재료의 측정값으로 제시하지 않는다. 가속·제동에 의한 관성 시험, robot reaction·구동기 한계, 0.005s timestep 수렴은 후속 검증이다.

산출물: [terrain 기록](../runs/experiments/terrain-cargo-research-20260930-v4/terrains.json), [contact 결과](../runs/experiments/terrain-cargo-research-20260930-v4/cargo-probes.json), [3D 지형 그림](../runs/experiments/terrain-cargo-research-20260930-v4/terrain-reference-gallery.png). 각 mesh는 OBJ, 상자·화물 초기 geometry는 USDA, cargo 궤적은 CSV로 저장한다. mesh의 전체 Z span에는 지면 아래 solid padding도 포함되므로 이를 장애물 높이로 읽지 않는다.

```powershell
. .\scripts\env.ps1
python scripts/terrain_cargo_reference_check.py --output runs/terrain-cargo-reference-replay
```

레퍼런스의 현재 API와 설치된 태그 API가 다를 수 있어 로컬 source/signature를 함께 대조했다. repeated-box terrain의 기본 `object_type` 문자열이 설치 태그의 함수 lookup과 맞지 않는 문제는 지원되는 callable을 직접 지정해 해결했다. random grid는 Torch RNG를 써서 NumPy seed만 고정하면 동일 seed 재생이 실패하는 것도 실제 확인했다.

## 6. 주 환경을 수정하는 순서

1. **자산 교체:** fixed box compound collider와 별도 free cargo를 scene에 연결한다. 기존 rail·diagnostic force pulse는 주 모델에서 제거한다.
2. **물리 검증:** 바닥 낙하·벽 충돌·각도별 sliding → 가속·제동·회전 반력 → timestep/접촉 수렴 → 화물 이탈 판정.
3. **기본 보행 확인:** 설치 검사 1 iteration의 `model_0.pt`를 기본 보행 능력으로 취급하지 않는다. cargo가 없는 검증된 보행 정책부터 확보한다.
4. **단계별 terrain:** 낮은 경사·5cm 단차·작은 고정 돌부터 시작해 난이도를 올린다. 목표 경로에 장애물이 실제 포함되는지 확인하고 촬영한다.
5. **적재 학습:** 동일 상자에서 fixed cargo와 free cargo, 질량·마찰·초기 위치·명령을 조합하여 학습·평가한다. 화물을 순간이동시키거나 mass switching으로 수동 운동을 대신하지 않는다.
6. **추정·정책 변경:** 이력 버퍼·XYZ 상태 정의·추정기 출력·정규화·actor 입력을 함께 수정하고 과거 checkpoint와의 호환을 다시 확인한다.
7. **최종 비교:** 여러 랜덤 맵·여러 seed에서 운송 완료·자세·발 미끄러짐·화물 운동·CoM 변화·이탈·회복·에너지를 평가한다.

큰 계단·좁은 지지면·넓은 틈에서는 앞으로 볼 지형과 발 디딤 선택도 중요하다. 위 레퍼런스의 지각 입력을 제거한 우리 모델이 같은 범위를 통과할 것이라고 가정하지 않는다. payload adaptation과 terrain perception의 기여를 분리하고, 필요하면 height/depth 입력이나 상위 경로 선택을 별도 단계로 도입한다.

## 7. 추가로 확인한 엔진 근거와 한계

- [MJWarp 공식 문서](https://mujoco.readthedocs.io/en/latest/mjwarp/index.html)는 mesh·heightfield collision 및 box-box contact 처리·메모리 조건을 설명한다. native MuJoCo contacts와 Newton unified contacts의 지원 범위를 같다고 가정하지 않는다. 접촉 capacity·margin·dt를 실제 모델에서 확인한다.
- [Newton issue #2301](https://github.com/newton-physics/newton/issues/2301)은 free body가 static geometry를 통과했던 과거 보고이며 closed/completed 상태다. 종료된 이슈만으로 현재 환경의 성공을 판정하지 않고 이번 GPU box contact check를 실행했다.
- [Newton ANYmal walking example](https://github.com/newton-physics/newton/blob/main/newton/examples/robot/example_robot_anymal_c_walk.py)은 보행 실행 코드 참고다. 그것의 walking policy와 현재 로컬 설치 검사 checkpoint는 다른 산출물이다.

이번 조사에는 주요 terrain/물리 문서의 라이브 본문과 위 두 주요 terrain 논문의 전체 PDF 확인을 포함했다. MULE의 구체적인 하드웨어 상자·물체 궤적은 확인되지 않았다. 실제 지형 scan/DEM 취득, 움직이는 granular/deformable terrain, 새 상자를 단 ANYmal의 운송 성능은 아직 검증되지 않았다.
