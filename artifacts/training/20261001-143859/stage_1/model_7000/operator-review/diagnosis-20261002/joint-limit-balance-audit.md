# aligned0 관절 제한·균형 반증 감사

읽기 전용 감사다. 실행 중인 GPU, repository/source, 기존 runner/helper, 원본 증거를 변경하지 않았다. 대상은 `diagnostics/heading-7000-baseline-20261002-1527/aligned-0`의 완료된 caseREADY이며37개 파일·파일 크기·SHA·manifest aggregate를 직접 검증했다. 분석 대상은1200개 기록 중 마지막151개, 닫힌 구간21.00..24.00초다. 이151개는3초 구간의 경계 표본이며 독립 시행151회가 아니다.

## 확인된 사실

| LH_HAA | 값 |
|---|---:|
| composed USD 물리 하한 | −41.252960205078125° = −0.719999981773rad |
| composed USD 물리 상한 | +28.074932098388672° = +0.490000002391rad |
| 기록된 soft 구간 | [−0.689749956131,+0.459750026464]rad |
| soft factor |0.95 |
| 마지막 목표 |−1.008725643158rad |
| 마지막 실제 각도 |−0.720859706402rad |
| 목표의 물리 하한 초과 |0.288725661385rad ≈16.543° |
| 실제 각도의 nominal 하한 초과 |0.000859724629rad ≈0.0493° |
| 마지막 computed/applied torque |둘 다−24.491518020630Nm |

마지막3초의 목표는−1.00875342..−1.00872564rad이며151/151표본에서 soft 구간과 nominal 물리 구간을 벗어났다. 실제 각도는−0.72086155..−0.72085673rad이고,151/151표본 모두 nominal 하한1mrad 이내에 있었다. 관절 속도도 약±0.000126rad/s 범위로 거의 정지했다. 목표의 첫 물리 하한 초과는8.68초이며 LOWER 최초 기록7.98초 뒤다.

작은 실제 경계 침투와 약16.54°의 실행 불가능한 목표를 구분해야 한다. 현재 자료는 실제 관절이 물리 하한 근처에 정착한 모습을 지지한다. USD→solver 변환이 틀렸거나 관절 제한이 꺼졌다는 근거는 아니다.

## 제한의 의미와 액추에이터 경로

generated USDA 자체는 ANYmal-C USD를 reference한다. GPU 없이 `pxr.Usd.Stage.Open`으로 composed asset의 `/Robot/base/LH_HAA` RevoluteJoint를 읽어 위 degree 값을 확인했다. 이 별도 조회 프로세스는 Torch/Warp/Newton/Isaac을 import하지 않았다.

설치된 Newton importer는 Revolute lower/upper를 π/180으로 바꿔 builder에 전달한다. MuJoCo 변환은 finite 범위를 limited joint range에 넣고 solver는 경계 위반 시 물리 제약을 생성한다. 목표나 실제 q를 즉시 잘라내는 단순 clamp가 아니다. 따라서 약0.00086rad의 finite constraint 침투만으로 변환 오류를 증명할 수 없다. 직접 live model limit 배열이나 limit reaction torque는 로그에 없고, 실행 중인 모델을 조회하지 않았다.

Soft limit은 중앙값 ±0.95×반폭으로 계산되는 학습용 참조 구간이며 시뮬레이션의 물리 제한이나 자동 목표 clamp가 아니다. 실제 action은 `raw×0.5+default_joint_offset`이고 HAA offset은0이다. 기록된 wrapper clip과 joint action clip 모두 None이다.1200/1200표본에서 inference action과 raw action이 같으며 목표가 그대로 `joint_pos_target`에 전달된다. `dof_pos_limits` 보상 weight도0이고 마지막 step contribution은0이다.

이 환경은 `use_newton_actuators=False`이며 실제 설정은 `ActuatorNetLSTM`이다. PD 예제의 stiffness40/damping5 설정을 적용해 설명하면 안 된다. 기록된 actuator cfg stiffness/damping은None, composed USD drive stiffness/damping은0/0이다. LSTM은 목표−실제 위치, 실제 속도, recurrent state를 입력으로 토크를 예측한다. 별도 부호 반전은 없다. computed torque는 예측값이고 applied torque는 actuator clipping 뒤의 값이다. 이는 관절 제한·접촉 반력까지 합한 전체 물리 토크가 아니다.

마지막3초 LH_HAA computed/applied torque는 모두−24.492691..−24.491369Nm이며 clipping 전후 차이가 없다. 전체1200개 control 경계에서도 모든 관절의 두 캐시가 같다. 따라서 관측한 경계에서 모터 clipping/포화를 병목으로 지목할 근거는 없다.5ms마다의 연속 토크 이력은 기록되지 않았다.

별도 vendor 소스 주의점은 있다. LSTM compute는 실제 속도를 neural 입력에 넣지만 inherited `_joint_vel` clipping buffer를 갱신하지 않는다. 초기0 buffer와 inherited clip 경로에 따르면 이 모델의 envelope는±80Nm로 계산된다. 현재 episode는 어차피 clipping이 관측되지 않았으므로 이 구현을 roll의 원인으로 볼 수 없다. 소스 변경은 하지 않았다.

## 균형·회귀 해석

마지막 roll11.372977°, pitch−4.919880°, hold0이며 마지막3초 roll은11.372977..11.445707°로 승인된10° 자세 범위를 계속 벗어난다.4개 foot support는 유지됐다. 마지막 좌/우 수직 normal force 합은213.812645/208.032654N, 차이는5.779991N으로 전체 합의 약1.37%다. 마지막3초 평균 차이는4.973899N이다. 큰 좌우 지지 손실은 관측되지 않지만 이 수치가 기하학적 균형을 증명하거나 관절·화물·자세의 원인 가능성을 배제하지는 않는다.

지속된 실행 불가능한 deterministic target은 확인됐다. 실제 inference policy가 deterministic output을 사용하므로 이것을 이번 평가의 무작위 탐색 한 표본으로 설명할 수 없다. 다만 unbounded joint position target은 기존 action 설정이 허용한 동작이고, 기존 학습의 탐색 과정에서 정책이 이 동작을 익혔을 가능성은 있다. 현재 자료만으로 새 소프트웨어 회귀를 주장할 수 없다. 이전6500/7000 공식 시계열에 joint target/torque가 없어 발생 시점을 비교할 수 없으며, aligned0는 원본 trial과 초기 goal 방향이 다른 통제 조건이다.

LH_HAA가 제한에 부딪힌 상태와 roll 초과가 함께 나타났다는 사실까지 확인된다. LH_HAA 목표 제한·좌우 행동·화물 조건 중 하나만 바꾼 반사실험은 수행하지 않았으므로 LH_HAA가 roll의 원인이라고 단정하지 않는다. 목표 clamp나 actuator 변경은 별도 가설·승인·정책 회귀 검증이 필요한 변경이며 이번 감사에서는 실행하지 않았다.

## 근거 위치

- `vendor/IsaacLab/.venv/Lib/site-packages/newton/_src/utils/import_usd.py:1657`,1681,1763: USD 제한·degree 변환·builder 전달.
- `vendor/IsaacLab/.venv/Lib/site-packages/newton/_src/solvers/mujoco/solver_mujoco.py:6532`: limited/range 설정.
- `vendor/IsaacLab/.venv/Lib/site-packages/mujoco_warp/_src/constraint.py:2036`: joint limit constraint 활성화.
- `vendor/IsaacLab/source/isaaclab_newton/isaaclab_newton/assets/articulation/articulation_data.py:511`,1566: soft 제한 설명·native limit binding.
- `vendor/IsaacLab/source/isaaclab/isaaclab/envs/mdp/actions/joint_actions.py:170`,195,198: affine action·default offset·target 전달.
- `vendor/IsaacLab/source/isaaclab/isaaclab/actuators/actuator_net.py:77`: LSTM 입력·토크·clipping.
- `vendor/IsaacLab/source/isaaclab/isaaclab/actuators/actuator_pd.py:419`,439: clipping buffer 초기화·envelope.

원본 asset/profile 해시는 이전 freeze와 같고 기록된 soft 구간은 composed USD 범위와 일치한다. Vendor/importer/solver dependency의 현재 SHA는 companion JSON에 남겼다. 이 dependency들은 원본 CODE_FILES freeze에 포함되지 않았으므로 과거 실행 때도 동일한 bytes였다는 별도 인증은 없다. 상세 표본 통계·해시·한계는 `joint-limit-balance-audit.json`을 참조한다.
