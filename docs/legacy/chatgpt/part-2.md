## 4.6 행동 공간

> 이하 역시 앞서 제공된 `PROJECT_BRIEF.md` **로컬 파일 원문 스냅샷**(`source_revision: 147b6d05-9805-4ab5-8fe8-f0cd76856eda`)을 근거로 한다. 실제 파일 접근이나 구현·실험 완료를 의미하지 않는다. **[확정] / [권고] / [미정]** 구분을 유지한다.

**[권고]** MVP 행동은 12-DoF 4족 로봇의 관절 위치 목표값으로 한다.

\[
a_t\in[-1,1]^{12},\qquad
q_t^{des}=q^{default}+s_a a_t
\]

여기서 \(s_a\)는 action scale이다. 저수준 PD 제어기는

\[
\tau=K_p(q^{des}-q)-K_d\dot q
\]

로 토크를 생성한다. 정책이 직접 torque를 출력하는 방식은 actuator 특성에 더 민감하므로 MVP에서는 제외한다.

Residual 구조를 사용할 경우

\[
a_t=\operatorname{clip}
(a_t^{base}+\alpha a_t^{res},-1,1)
\]

로 정의한다. \(\alpha\)는 residual이 기존 gait를 파괴하지 않도록 제한하는 계수이며 **[미정]**이다.

**실물 사용 가능 정보:** IMU, encoder 기반 \(q,\dot q\), 이전 action, command, 실제 확보 가능한 경우 contact/force 정보.  
**시뮬레이션 전용 정보:** payload GT, 정확한 전체 CoM, terrain GT, simulator contact truth 등. 후자는 제안 정책의 추론 입력으로 사용하지 않는다.

---

# 5. 추정기·정책, 식별 가능성, 손실·보상·안전 종료

## 5.1 추정기

**[권고]** 첫 구현은 복잡한 Transformer보다 MLP/1D temporal encoder 또는 GRU를 사용한다.

\[
z_t=E_\phi(o_{t-K+1:t})
\]

명시적 추정을 선택하면

\[
\hat p_t =
[\hat m_L,\hat x_L,\hat{\dot x}_L]
=g_\phi(z_t)
\]

이다.

### 입출력

| 모듈 | 입력 | 출력 |
|---|---|---|
| History encoder | \(K\) step proprioceptive history | latent \(z_t\) |
| Regression head | \(z_t\) | \(\hat m_L,\hat x_L,\hat{\dot x}_L\) |
| Base policy | 현재 observation, command | \(a^{base}\) |
| Residual policy | observation, \(\hat p_t\) 또는 \(z_t\), base action | \(a^{res}\) |

**[권고]** 논문/프로젝트 설명 가능성을 위해 MVP에서는 latent-only보다 **물리량을 명시적으로 추정**한다.

---

## 5.2 식별 가능성의 한계

질량과 CoM 위치는 robot response에 유사한 모멘트를 만들 수 있다.

단순 pitch 방향에서

\[
M_y \approx m_L g x_L
\]

이므로 짧은 정적 관측만으로 \(m_L\)과 \(x_L\)을 각각 유일하게 식별하기 어려울 수 있다. terrain 충격 역시 payload 이동과 비슷한 IMU 변화를 만들 수 있다.

따라서 **[권고]**

1. 시간 이력을 사용한다.
2. 학습 데이터에서 \(m_L,x_L,\dot x_L\)를 독립적으로 변화시킨다.
3. 개별 parameter RMSE뿐 아니라 \(m_Lx_L\) 같은 **동역학적으로 의미 있는 결합량**의 오차도 기록한다.
4. estimator가 불안정하면 `mass known + position estimation` → `mass+position estimation` 순으로 난도를 올린다.

이는 센서만으로 모든 물리 parameter가 반드시 식별 가능하다는 주장을 피하기 위한 설계다.

---

## 5.3 추정 손실

정규화된 target에 대해

\[
L_{est}
=
w_m L(\hat m,m)
+w_xL(\hat x,x)
+w_vL(\hat{\dot x},\dot x)
\]

를 사용한다. \(L\)은 MSE 또는 outlier에 덜 민감한 Huber loss를 **[권고]**한다.

시간적 요동을 줄이려면 선택적으로

\[
L_{smooth}=\|\hat p_t-\hat p_{t-1}\|^2
\]

를 추가한다. 실제 payload가 급변하므로 smoothness weight를 과도하게 주어서는 안 된다.

---

## 5.4 정책 보상

**[권고]** 총 보상:

\[
r_t =
w_v r_{vel}
+w_\omega r_{yaw}
+w_o r_{orient}
+w_h r_{height}
-w_s c_{slip}
-w_\tau c_{\tau}
-w_a c_{action}
-w_{\Delta a}c_{\Delta a}
-w_L c_{load}
\]

예를 들어

\[
r_{vel}=
\exp(-\|v_{xy}-v_{xy}^{cmd}\|^2/\sigma_v)
\]

\[
c_{slip}=
\sum_i C_i\|v_{foot,i}^{xy}\|^2
\]

\[
c_{load}=\dot x_L^2
\]

로 정의한다.

**중요:** payload GT를 `c_load` 계산에 사용하는 것은 **training reward 계산용 privileged information**이며 policy observation과 구분한다.

보상 가중치는 **[미정]**이며 실험 결과인 양 제시하지 않는다.

---

## 5.5 안전 종료

episode 종료 후보:

- trunk 또는 비발 링크의 지면 접촉
- roll/pitch가 허용 범위를 초과
- base height가 최소값 미만
- joint position/velocity가 물리적 안전 한계를 초과
- payload constraint 파손 또는 rail 이탈
- episode time limit

구체 임계값은 로봇 모델 선정 후 정하므로 **[미정]**이다.

---

# 6. 학습 단계와 커리큘럼

한 번에 terrain, moving payload, estimator, residual을 전부 학습시키지 않는다. 그렇게 하면 실패했을 때 무엇이 망가졌는지 알 방법이 사라진다.

### Stage 0 — Physics/Sensor 검증

RL 없이 robot, payload rail, sensor, contact, reset/randomization을 unit test한다.

**완료:** 3절 P1~P4 및 observation shape/range test 통과.

### Stage 1 — Base locomotion

고정 또는 무적재 조건에서

\[
\pi_B(o_t,v^{cmd})\rightarrow a_t
\]

를 학습한다.

**[권고]** Isaac Lab과 직접 연동되는 PPO 구현 경로를 사용한다. 알고리즘 자체는 최종 확정 사항이 아니다.

**완료:** 평지 및 기본 terrain에서 학습이 수치적으로 안정되고 episode/metric logger가 정상 작동. 성공률 수치 기준은 아직 설정하지 않는다.

### Stage 2 — B1 Robust Policy

episode reset마다

\[
m_L\sim P_m,\qquad x_L\sim P_x
\]

등을 randomize한다. B1에는 payload GT를 주지 않는다.

### Stage 3 — Estimator 사전학습

다양한 gait/terrain/payload trajectory를 수집해

\[
o_{t-K:t}\rightarrow p_t^{GT}
\]

supervised learning을 수행한다.

**완료:** train/validation curve와 parameter별 RMSE를 재현 가능하게 산출하고 constant predictor보다 나은지 확인한다. 특정 목표 RMSE는 **[미정]**.

### Stage 4 — Oracle B2

\[
\pi_O(o_t,p_t^{GT})
\]

를 학습한다. 이는 실제 배치 정책이 아니라 **추정기 병목의 상한 비교군**이다.

### Stage 5 — Estimated adaptation

\[
\hat p_t=E_\phi(H_t)
\]

\[
a_t=\pi_A(o_t,\hat p_t)
\]

또는 residual 구조를 학습한다.

초기에는 estimator를 freeze하고 adaptation policy만 학습한 뒤 필요하면 joint fine-tuning한다.

### Stage 6 — Curriculum

**[권고]**

```text id="wksvqn"
평지 + 고정 payload
→ 평지 + moving payload
→ 경사 + moving payload
→ irregular terrain + moving payload
→ unseen terrain × unseen payload 평가
```

난이도 축은 terrain과 payload를 별도로 기록한다. 그래야 무엇 때문에 실패했는지 알 수 있다.

---

# 7. 비교 실험, 분리, Ablation, 재현성

## 7.1 핵심 비교

**[확정]**

| 방법 | DR | Payload estimate | Payload GT 입력 |
|---|---:|---:|---:|
| B0 General | ✗ | ✗ | ✗ |
| B1 Robust | ✓ | ✗ | ✗ |
| B2 Oracle | 조건 일치 | ✗ | ✓ |
| Proposed | ✓ | ✓ | ✗ |

**[권고] 공정성 원칙**

- 동일 robot/terrain/control frequency
- 동일 action space
- 가능한 한 동일 policy backbone 규모
- 동일 training environment distribution
- 동일 총 environment interaction budget
- 동일 evaluation seeds/scenarios
- 각 방법에 동일한 sensor availability
- hyperparameter tuning budget 기록

Oracle만 payload GT 입력을 허용한다.

---

## 7.2 학습/평가 분리

parameter 범위를 단순히 train 범위 밖으로 만드는 것뿐 아니라 **조합 일반화**를 평가한다.

예:

```text id="d8w6nv"
Train:
 terrain A/B/C × payload range P_train

Test-ID:
 새로운 seed × P_train

Test-OOD-load:
 P_unseen

Test-OOD-terrain:
 terrain D/E

Test-composition:
 terrain D/E × P_unseen
```

구체 terrain과 parameter range는 **[미정]**이다.

---

## 7.3 Ablation

최소 ablation:

1. `Proposed - history`: 현재 frame만 estimator 입력
2. `Proposed - velocity target`: \(m,x\)만 추정
3. `Proposed latent`: explicit parameter 대신 latent
4. `Oracle vs Estimated`: estimator bottleneck
5. `Residual vs direct adaptive policy`
6. contact observation 포함/제외

terrain/payload 분리 추정은 **[확장]** 실험으로 둔다.

---

## 7.4 재현성

각 run에 다음을 저장한다.

```yaml id="sfqonf"
experiment_id:
git_commit:
isaac_lab_version:
isaac_sim_version:
robot_asset:
seed:
train_distribution:
eval_distribution:
num_envs:
control_dt:
policy_config:
estimator_config:
reward_config:
checkpoint:
```

최종 비교는 단일 seed 최고 결과를 고르는 방식이 아니라 **여러 고정 seed의 분포**로 보고한다. seed 수는 계산 자원 확정 후 결정한다.

---

# 8. 평가 지표와 제안 성공 기준

## 8.1 넘어짐 비율

\[
R_{fall}=
\frac{N_{fall}}{N_{episode}}
\]

time-limit 종료와 fall 종료를 분리한다.

## 8.2 속도 추종 RMSE

\[
RMSE_v=
\sqrt{
\frac1T\sum_t
\|v_t^{cmd}-v_t\|_2^2
}
\]

payload shift 전/후 값을 별도 기록한다.

## 8.3 자세 안정성

\[
RMS_{RP}
=
\sqrt{
\frac1T
\sum_t(\phi_t^2+\theta_t^2)
}
\]

roll과 pitch 각각의 RMS도 보존한다.

## 8.4 Foot slip

접촉 중인 발만 계산한다.

\[
S=
\frac{
\sum_{t,i} C_{i,t}
\|v^{xy}_{foot,i,t}\|\Delta t
}{
\sum_{t,i}C_{i,t}\Delta t+\epsilon
}
\]

## 8.5 토크/에너지

\[
\tau_{RMS}
=
\sqrt{
\frac{1}{TJ}\sum_{t,j}\tau_{j,t}^2
}
\]

기계적 에너지 근사:

\[
E=\sum_{t,j}|\tau_{j,t}\dot q_{j,t}|\Delta t
\]

CoT는

\[
CoT=\frac{E}{MgD}
\]

로 계산하되 이동거리 \(D\)가 지나치게 작은 실패 episode에서는 별도 처리 규칙을 사전에 정한다.

## 8.6 적재물 흔들림

1축 MVP에서는

\[
RMS_{\dot x_L}
=
\sqrt{\frac1T\sum_t\dot x_L^2}
\]

및 payload travel/acceleration peak를 기록한다.

## 8.7 추정 오차

\[
RMSE_x=
\sqrt{\frac1T\sum_t(\hat x_L-x_L)^2}
\]

질량과 velocity도 동일하게 계산한다. normalized loss와 별도로 **SI 단위 오차**를 보고한다.

## 8.8 회복 시간

shift 발생 \(t_s\) 후 안정 조건

\[
|e_v|<\epsilon_v,\quad
|\phi|<\epsilon_\phi,\quad
|\theta|<\epsilon_\theta
\]

가 연속 \(T_{hold}\) 동안 유지되는 최초 시각을 \(t_r\)라 하면

\[
T_{recover}=t_r-t_s
\]

이다. 임계값은 실험 전에 고정하며 **[미정]**이다.

## 8.9 다리별 지지력 분배

\[
\rho_i(t)=
\frac{F_{z,i}}
{\sum_jF_{z,j}+\epsilon}
\]

payload 위치에 따른 front/rear load redistribution을 분석한다.

### 성공 기준

**[권고]** 현재 근거 없는 절대 수치를 만들지 않고 다음을 1차 성공 정의로 사용한다.

> 동일 평가 프로토콜에서 Proposed가 B1 대비 동적 payload 조건의 **안정성/추종/회복 지표에서 통계적으로 분석 가능한 개선을 보이면서**, 에너지·토크·slip에 중대한 trade-off를 만들지 않는지 검증한다. 동시에 B2 Oracle과의 gap을 보고한다.

“몇 % 이상” 같은 수치 기준은 pilot 결과와 로봇 한계가 확보된 후 **실험 전에 사전 등록**한다.

---

# 9. 구현 순서, 산출물, 완료 조건

| 순서 | 구현 | 산출물 | 완료 조건 |
|---|---|---|---|
| M0 | 환경 고정 | dependency/version manifest | 동일 환경 재생성 |
| M1 | robot locomotion env | base env | reset/step/sensor test |
| M2 | rail payload | payload asset/config | P1~P4 통과 |
| M3 | metrics/logger | evaluator | 8절 지표 자동 계산 |
| M4 | B0 | checkpoint/config | 평가 pipeline 실행 |
| M5 | B1 | DR config/checkpoint | 동일 evaluator 실행 |
| M6 | dataset | history/GT dataset | train/val 분리 검증 |
| M7 | estimator | model/checkpoint | RMSE 재현 |
| M8 | B2 Oracle | oracle policy | GT 경로만 사용하는지 검증 |
| M9 | Proposed | adaptive policy | GT leakage test 통과 |
| M10 | benchmark | 결과 테이블/raw log | 모든 비교군 동일 protocol |
| M11 | ablation | ablation report | 지정 ablation 완료 |

### 최소 디렉터리

```text id="0y5ey8"
loadshift_q/
├── configs/
│   ├── robot/
│   ├── payload/
│   ├── terrain/
│   └── experiments/
├── envs/
│   ├── loadshift_env.py
│   ├── observations.py
│   ├── rewards.py
│   └── terminations.py
├── assets/
│   └── payload/
├── estimation/
│   ├── history_buffer.py
│   ├── estimator.py
│   └── losses.py
├── policies/
│   └── adaptation.py
├── training/
│   ├── train_base.py
│   ├── train_estimator.py
│   └── train_adaptive.py
├── evaluation/
│   ├── metrics.py
│   └── benchmark.py
├── tests/
│   ├── test_payload_physics.py
│   ├── test_observation.py
│   └── test_privileged_leakage.py
└── results/
```

특히 `test_privileged_leakage.py`를 별도 완료 조건으로 둔다. Proposed observation에서 payload GT tensor를 제거했을 때도 inference가 정상 실행되어야 한다.

---

# 10. 주요 위험, 자원 가정 및 미정 사항

## 10.1 주요 실패 위험

| 위험 | 영향 | 대응 |
|---|---|---|
| \(m,x\) 식별 모호성 | estimator 실패 | history, excitation, 단계적 target 축소 |
| terrain/payload 영향 혼동 | 잘못된 추정 | 다양한 조합 학습, 후속 분리 추정 |
| estimator latency | shift 대응 지연 | history/encoder 경량화, recovery 측정 |
| residual이 base gait 파괴 | 낙상 증가 | \(\alpha\) 제한, action regularization |
| simulator privileged leakage | 결과 무효 | observation pipeline 분리 + 자동 test |
| reward hacking | 비정상 gait | raw physical metrics 별도 평가 |
| 과도한 DR | 학습 난화 | curriculum |
| 부족한 DR | OOD 실패 | held-out 조합 평가 |
| contact 모델 차이 | sim-to-real 저하 | friction/contact randomization |
| 계산량