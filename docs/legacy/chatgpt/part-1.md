# LoadShift-Q 상세설계서

> **자료 전달 방식:** 본 설계서는 사용자가 이 채팅에 전달한 **로컬 파일 원문 스냅샷**을 설계 입력으로 사용한다. 실제 로컬 파일시스템, MCP 또는 원본 파일에 접근한 것이 아니다.  
> **입력 파일:** `PROJECT_BRIEF.md`  
> **source_revision:** `147b6d05-9805-4ab5-8fe8-f0cd76856eda`  
> **SHA-256(사용자 제공):** `2690a460e2a55275d2c60d3b44c171aa5f6c54d180cdd88b59b31e6c76da838e`
>
> 본 문서는 **상세설계안**이며 구현·학습·실험이 완료되었다는 의미가 없다. 성능 수치는 실험 결과가 아니라, 명시적으로 `[권고]`한 경우에만 향후 검증을 위한 성공 기준이다.

## 문서 내 상태 표기

- **[확정]** `PROJECT_BRIEF.md` 원문에서 확정된 내용
- **[권고]** 구현 가능성과 실험 목적을 고려해 본 설계서에서 선택한 최소 설계
- **[미정]** 아직 프로젝트에서 결정하거나 실험으로 정해야 하는 사항
- **[확장]** MVP 완료 이후의 후속 연구 후보

---

# 프로젝트 개요

| 항목 | 확정 내용 |
|---|---|
| 프로젝트명 | **LoadShift-Q** |
| 플랫폼 | 등에 적재함을 장착한 4족 로봇 |
| 운용 상황 | 적재함 안에 무거운 물체를 싣고 험지를 이동 |
| 핵심 문제 | 이동 중 짐의 위치와 무게중심이 변해도 균형과 보행을 유지할 수 있는가 |
| 연구 주제 | **동적 적재물의 무게중심 변화에 적응하는 4족 로봇의 험지 운송** |
| 핵심 검증 질문 | 센서 이력으로 현재 적재 상태를 추정해 행동을 적응시키는 정책이 mass/CoM domain randomization 기반 강건 정책과 어떤 차이를 보이는가 |
| 필수 비교군 | B0 일반 보행 / B1 mass·CoM DR / B2 Oracle / 제안 방식 |
| 핵심 평가 대상 | 로봇 자세 안정성 + 적재물 동특성 + 보행 성능 + 상태 추정 성능 |
| 현재 성능 결과 | **없음** |
| 구현 상태 | 원문에서 구현·학습·실물 검증 완료를 주장하지 않음 |

---

# 1. 문제 정의, 요구사항, MVP 범위

## 1.1 문제 정의

평지에서 고정된 질량을 운반하는 문제와 달리 LoadShift-Q에서는 적재물 위치가 보행 도중 변한다.

로봇 base 좌표계에서 적재물 질량을 \(m_L\), 적재물 CoM을

\[
\mathbf r_L(t)=
[x_L(t),y_L(t),z_L(t)]^T
\]

라 하면 로봇과 적재물을 합친 전체 CoM은

\[
\mathbf r_C(t)
=
\frac{
m_R\mathbf r_R(t)+m_L\mathbf r_L(t)
}{
m_R+m_L
}
\]

로 나타낼 수 있다.

따라서 \( \mathbf r_L(t) \)가 변하면 같은 보행 명령을 수행하더라도 각 다리에 요구되는 지지력, 몸체 pitch/roll, 관절 토크 및 접촉 안정성이 달라진다.

LoadShift-Q의 핵심은 단순히 **무거운 짐을 견디는 것**이 아니다.

> **관측 가능한 로봇 상태의 시간 이력으로 보이지 않는 적재 상태를 추론하고, 그 변화에 맞춰 보행 행동을 적응시키는 것**

을 검증 대상으로 한다.

---

## 1.2 연구 가설

**[권고]**

주 가설 \(H_1\):

> 동일한 학습 예산과 평가 조건에서 센서 이력 기반 적재 상태 추정치를 사용하는 적응형 정책은 적재 상태를 직접 관측하지 않는 domain-randomized robust policy와 서로 다른 안정성·추종·회복 특성을 보일 것이다.

여기서 설계 단계에서는 **“더 우수하다”를 전제하지 않는다.**

B2 Oracle을 이용해 성능 차이를 다음처럼 분해한다.

\[
\text{Adaptation Gap}
=
J_{\text{Oracle}}-J_{\text{Estimated}}
\]

이를 통해 성능 병목이

- 적재 상태를 제대로 추정하지 못해서인지,
- 추정은 되지만 정책이 활용하지 못해서인지

구분한다.

---

## 1.3 기능 요구사항

| ID | 요구사항 | 상태 |
|---|---|---|
| FR-01 | 험지에서 속도 명령을 추종한다. | [확정] |
| FR-02 | 보행 중 적재물 위치가 변한다. | [확정] |
| FR-03 | 적재 변화에도 균형을 유지한다. | [확정] |
| FR-04 | 센서 이력에서 적재 상태를 추정한다. | [권고] |
| FR-05 | 추정 상태에 따라 보행을 적응시킨다. | [권고] |
| FR-06 | B0/B1/B2/제안법을 동일 조건에서 평가한다. | [확정] |
| FR-07 | 미관측 terrain/load 조합으로 일반화를 평가한다. | [확정] |
| FR-08 | Oracle 정보가 제안법 추론 입력으로 누출되지 않는다. | [확정] |

---

# 1.4 MVP 범위

**[권고] MVP**

```text
4족 로봇
    +
등 위 적재 프레임
    +
전후 방향 1-DoF rail
    +
rail 위 이동 질량
    +
경사/불규칙 지형
    +
센서 이력 기반 latent/load estimator
    +
기본 locomotion policy
    +
payload-aware adaptation
```

적재 상태의 최소 정의는

\[
\mathbf p_t =
[m_L,\;x_L,\;\dot x_L]
\]

로 한다.

단, 질량 \(m_L\)의 온라인 추정이 식별 불안정성을 크게 만들 경우 첫 MVP에서는

\[
\mathbf p_t=[x_L,\dot x_L]
\]

만 추정하고 \(m_L\)은 episode-level randomized parameter로 유지하는 축소안을 허용한다.

### MVP 제외 범위

**[확정/권고]**

- 2축 XY sliding payload
- pendulum/suspended payload
- 액체 sloshing
- 실제 물체의 자유 충돌 운동
- 계단까지 포함한 복합 terrain suite
- terrain disturbance와 payload disturbance의 명시적 분리 추정
- JEV 기반 고수준 의사결정
- 실물 robot 검증을 MVP 완료의 필수 조건으로 설정

이것들을 처음부터 다 넣으면 연구가 아니라 디버깅 생태계를 조성하게 된다. MVP에서는 **동적 CoM 적응이라는 단일 질문**을 먼저 고립시킨다.

---

# 2. 최소 구성, 전체 구성도 및 모듈 I/O

## 2.1 시뮬레이션 플랫폼

**[권고] Isaac Lab + Isaac Sim**

현재 NVIDIA Isaac Lab 공식 문서에는 Unitree 계열과 ANYmal 계열 로봇 자산, manager-based RL 환경 구성, 센서 API 및 RSL-RL 연동이 문서화되어 있다. 따라서 별도의 locomotion framework를 새로 구축하기보다 해당 구조를 활용하는 것이 최소 구현에 적합하다. citeturn0search0turn0search1turn0search2

[Isaac Lab 공식 문서](https://isaac-sim.github.io/IsaacLab/main/?utm_source=chatgpt.com)

### 로봇

**[권고] Unitree Go2를 1순위 MVP 대상으로 사용**

이 선택은 프로젝트 확정 사실이 아니다.

선택 이유:

1. Isaac Lab 공식 robot asset 목록에 포함됨.
2. 소형 4족 플랫폼이라 MVP 구조가 단순함.
3. 이후 실물 연계를 고려할 여지가 있음.

ANYmal도 공식 자산으로 지원되므로, Go2에서 모델/actuator 문제가 발생하면 대안으로 사용한다. citeturn0search0

**[미정]**
최종 실물 플랫폼과 시뮬레이션 로봇 일치 여부.

---

# 2.2 전체 구성도

```mermaid
flowchart LR
    CMD["Velocity Command<br/>vx*, vy*, wz*"]
    ENV["Terrain"]
    PAY["Dynamic Payload<br/>mL, xL, dxL"]
    ROB["Quadruped + Payload Physics"]

    OBS["Observation Builder"]
    HIST["History Buffer"]
    EST["Payload Estimator"]
    BASE["Locomotion Policy"]
    ADAPT["Adaptation / Residual Policy"]
    ACT["Joint Command"]

    CMD --> OBS
    ENV --> ROB
    PAY --> ROB
    ROB --> OBS

    OBS --> HIST
    HIST --> EST

    OBS --> BASE
    EST --> ADAPT
    BASE --> ADAPT
    CMD --> ADAPT

    ADAPT --> ACT
    ACT --> ROB

    PAY -. "training label only" .-> EST
    PAY -. "Oracle B2 only" .-> ADAPT
```

핵심 정보 흐름은 다음과 같다.

\[
o_{t-H:t}
\rightarrow
E_\phi
\rightarrow
\hat p_t
\rightarrow
\pi_\theta
\rightarrow
a_t
\]

---

# 2.3 모듈별 입출력

| 모듈 | 입력 | 출력 |
|---|---|---|
| Terrain Generator | 난이도, seed | terrain mesh/height |
| Payload System | 질량·rail 파라미터·외란 profile | payload state |
| Robot Simulation | joint command, terrain, payload | robot physical state |
| Sensor Module | simulation state | IMU/contact/joint observations |
| History Buffer | \(o_t\) | \(o_{t-H:t}\) |
| Payload Estimator \(E_\phi\) | observation history | \(\hat m_L,\hat x_L,\hat{\dot x}_L\) 또는 latent |
| Base Policy \(\pi_B\) | proprioception + command | nominal action |
| Adaptation Policy | base action + estimate/history | corrected action |
| Oracle Policy | privileged payload state | action |
| Reward Module | state/action/contact | reward terms |
| Metrics Logger | GT + policy outputs | episode metrics |

---

# 3. 적재물 물리 모델

## 3.1 MVP 모델

적재함 중심에 longitudinal rail을 설치하고 payload를 하나의 rigid body로 모델링한다.

```text
               +x (forward)
                   →
        ┌────────────────────┐
        │        ● mL        │
        │========rail========│
        └────────────────────┘
             robot trunk
```

rail 좌표 \(q_L\)를 payload 위치로 정의한다.

\[
x_L=q_L
\]

\[
\dot x_L=\dot q_L
\]

payload는 prismatic joint 또는 이에 대응하는 1-DoF constrained articulation으로 구현하는 것을 권고한다.

---

## 3.2 동역학

단순화된 rail dynamics:

\[
m_L\ddot x_L
=
F_{\text{ext}}
-
c_L\dot x_L
-
F_f(\dot x_L)
+
F_{\text{base}}
\]

여기서

- \(m_L\): payload mass
- \(c_L\): rail damping
- \(F_f\): friction
- \(F_{\text{base}}\): base acceleration 때문에 나타나는 관성 효과
- \(F_{\text{ext}}\): 학습 시 의도적으로 가하는 payload 이동 외란

이다.

MVP에서는 실제 서보모터가 payload를 움직이는 것보다 **물리적 sliding mass**를 우선한다. 그래야 base acceleration과 payload dynamics가 결합된다.

---

# 3.3 Domain parameters

다음 값은 **범위를 확정한 것이 아니라 randomization 대상으로 정의한 것**이다.

\[
\Theta_L =
\{
m_L,
x_{\min},
x_{\max},
c_L,
\mu_L,
I_L
\}
\]

**[미정]**

- payload 질량 범위
- rail 이동 범위
- friction
- damping
- payload inertia
- robot 대비 payload mass ratio

이 값들은 실제 로봇 선정 후 물리적으로 가능한 범위에서 결정한다.

---

# 3.4 Payload event

한 episode 동안 payload를 계속 무작위로 순간이동시키지 않는다.

**[권고]**

```text
episode reset
  ↓
initial payload position sampling
  ↓
normal walking
  ↓
random event time
  ↓
payload force / target shift
  ↓
CoM transition
  ↓
recovery
```

이를 통해 `shift 발생 전 → 변화 → 회복`을 명확히 측정할 수 있다.

---

# 3.5 물리 모델 검증

RL을 돌리기 전에 별도의 physics validation test를 통과시킨다.

### Test P1: 정적 위치

rail의 여러 위치에서 payload를 정지시키고 analytical CoM과 simulator CoM을 비교한다.

\[
e_{CoM}
=
\|
r_{CoM}^{analytic}
-
r_{CoM}^{sim}
\|_2
\]

### Test P2: 자유 운동

base 고정 상태에서 payload를 이동시켜 joint limit, damping, friction 동작을 확인한다.

### Test P3: base acceleration

robot trunk에 acceleration을 가했을 때 payload가 예상 방향으로 이동하는지 확인한다.

### Test P4: constraint

payload가 rail 밖으로 이탈하거나 trunk를 관통하지 않는지 검증한다.

**완료 조건:** RL 없이 물리 모델의 위치·속도·제약 동작을 재현 가능한 test script로 검증할 것.

---

# 4. 관측·행동 공간과 정보 분리

## 4.1 정책 관측

정책이 실제로 이용할 수 있는 observation을

\[
o_t =
[
\omega_t^B,
g_t^B,
q_t,
\dot q_t,
a_{t-1},
c_t,
v_t^{cmd}
]
\]

로 권고한다.

- \(\omega^B\): base angular velocity
- \(g^B\): projected gravity
- \(q\): joint position
- \(\dot q\): joint velocity
- \(a_{t-1}\): previous action
- \(c_t\): foot contact state/force-derived feature
- \(v^{cmd}\): target velocity/yaw command

base linear velocity는 시뮬레이션에서는 쉽게 얻지만 실물에서는 직접적인 proprioceptive sensor 값이 아니다.

따라서 **실물 이전 가능성을 유지하려면 정책 입력에서 제거하거나 별도의 velocity estimator 출력을 사용**하는 것을 권고한다.

---

# 4.2 센서 이력

순간 관측만으로는 payload 변화와 terrain 충격을 구분하기 어렵다.

Estimator 입력:

\[
H_t =
[o_{t-K+1},...,o_t]
\]

**[권고]** 초기 구현에서는 시간 길이를 초 단위로 정의하고 simulation control frequency가 결정된 뒤 \(K\)로 환산한다.

예:

\[
K =
T_H f_c
\]

여기서 \(T_H\)는 history horizon, \(f_c\)는 control frequency다.

구체적인 최적 길이는 실험으로 결정한다.

---

# 4.3 시뮬레이션 privileged information

다음 정보는 training label이나 Oracle에만 허용한다.

\[
p_t^{priv}
=
[
m_L,
x_L,
\dot x_L,
r_{CoM},
terrain\ state
]
\]

### 정보 격리 원칙

| 정보 | B0 | B1 | B2 Oracle | Proposed estimator |
|---|---:|---:|---:|---:|
| IMU/proprioception | ✓ | ✓ | ✓ | ✓ |
| contact | ✓ | ✓ | ✓ | ✓ |
| payload GT | ✗ | ✗ | ✓ | **label only** |
| terrain GT | ✗ | ✗ | 동일 원칙 적용 | ✗ |
| payload estimate | ✗ | ✗ | 불필요 | ✓ |

Oracle payload state가 observation tensor에 들어간 뒤 mask 처리하는 방식보다 **처음부터 별도 privileged observation pipeline으로 분리**한다.

---

# 4.4 센서 구현

Isaac Lab 공식 문서에는 `Imu`, `ContactSensor`, `RayCaster` 등의 센서가 제공된다. Contact Sensor는 rigid-body contact 정보를 기반으로 접촉 데이터를 제공한다. citeturn0search1turn0search3

RayCaster는 terrain perception 확장에 유용하지만 현재 공식 문서상 mesh 처리와 관련한 제약이 있으므로, **MVP payload estimator의 필수 센서로 두지 않는다.** citeturn0search3

---

# 4.5 정규화

연속 observation \(x_i\):

\[
\bar x_i
=
\operatorname{clip}
\left(
\frac{x_i-\mu_i}{\sigma_i+\epsilon},
-c,c
\right)
\]

권고:

- joint position → default pose 대비 offset
- joint velocity → scale normalization
- IMU → physical range 기반 scaling
- command → command maximum 기준
- payload regression target → training range를 기준으로 정규화

평가 데이터로 normalization statistics를 다시 계산하지 않는다.

---

# 4.6 행동 공간

MVP 행동은 12-DoF quadr