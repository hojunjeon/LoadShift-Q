# heading-180 공식 교사 CPU 비교

저장된 8초·400개 실제 학생 actor 관측을 **공식 교사 정책의 현재 production adapter**에 넣었다. 추정 gait-anchor 비용은 평균 **−0.917/s**, 같은 진단에서 측정된 turn-error 비용은 **−3.604/s**다. 학생과 교사의 행동 형태에는 차이가 있지만, 이 결과만으로 교사가 native 물리에서 회전을 잘하거나 gait anchoring이 실패 원인이라고 판단할 수 없다.

## 입력·정책 무결성

- 원본: `runs/delivery/20261001-143859/diagnostics/heading-7000-baseline-20261002-1527/heading-180/timeseries.json`, 400개, 0.02~8.00초. 원본·교사 파일 SHA는 계산 전후 동일했다. 전체 해시는 JSON에 기록했다.
- 교사: `assets/pretrained/anymal-c-flat-official.pt`, SHA256 `0a390f3cff1691c44d52d3fd78d6e36cad712d39c9c935a205f79173bfbac304`.
- 실제 `scripts/delivery_workflow.py:634`의 `runner_for`와 `:650`의 `load_policy(..., pretrained=True)`를 사용했다. hand-written policy나 추정 adapter를 쓰지 않았다.
- `training_gate.py:590–604`의 공식 legacy adapter를 검증했다. 원래 first-layer `(128,48)`의 48개 열은 bitwise 보존했고, 49번째 phase 열은 전부 0이었다. 같은 저장 관측에서 phase 입력만 0→1로 바꿔도 교사 출력은 bitwise 동일했다.
- 실제 actor normalizer는 `Identity`, actor first-layer 입력은 저장된 `policy_observation_actor_raw_concat`과 bitwise 동일했다. 저장 normalized 입력도 raw와 같았다. 모든 tensor/모델 parameter는 CPU였다.
- 학생 action은 저장된 `policy_action_before_wrapper_clip`을 재사용했다. 이것은 `action_raw_received`와 bitwise 같았다. 학생 policy를 다시 실행하거나 trajectory를 생성하지 않았다.
- `delivery.py:159–161,245`의 anchor는 `−2×mean((student−teacher)^2)×(phase<2)`다. 저장된 weight는 모두 2, phase는 모두 approach였고 phase mask는 전부 true였다. 실제 runner gamma는 .99였다.

## 비교 결과

아래 값은 weighted reward **rate(/s)**의 평균이다. `anchor 추정`만 새 CPU 추정이며, 나머지는 저장된 실제 `RewardManager._step_reward`다.

| 항목 | 첫 2초 | 마지막 2초 | 전체 8초 |
|---|---:|---:|---:|
| anchor 추정 | −0.7456 | −1.0433 | −0.9175 |
| 실제 turn_error | −1.9243 | −4.4154 | −3.6044 |
| 실제 flat_orientation_l2 | −0.4337 | −0.3463 | −0.3555 |
| 실제 action_rate_l2 | −0.01784 | −0.01087 | −0.01223 |
| 실제 dof_torques_l2 | −0.1895 | −0.2148 | −0.2317 |
| 실제 dof_acc_l2 | −0.1252 | −0.07101 | −0.1038 |
| 학생·교사 action RMSE | 0.6106 | 0.7223 | 0.6773 |

전체 8초 undiscounted step contribution은 anchor 추정 **−7.3399**, 실제 turn_error **−28.8349**다. anchor 추정의 절댓값이 실제 turn_error보다 큰 표본은 75/400(18.75%), 위 다섯 실제 penalty 합보다 큰 표본은 11/400(2.75%)이었다. 이는 비용 규모 비교이며 gradient·학습 영향의 우열을 뜻하지 않는다.

joint별 RMSE가 가장 큰 세 항목:

| legacy action 항목 | RMSE | 학생 action 평균 | 교사 action 평균 |
|---|---:|---:|---:|
| LH_HAA | 1.4387 | +0.0586 | −1.2711 |
| RF_HAA | 1.0202 | +0.2951 | +1.2411 |
| RH_HFE | 0.8029 | +0.6638 | −0.0947 |

action은 clip되지 않은 unitless 정책 출력이고 joint target에는 기존 .5rad scale이 적용된다. 큰 HAA 차이가 실제 회전 성능 차이인지, 현재 학생 상태에 대한 교사의 조건부 반응인지는 이 CPU 분석으로 구별할 수 없다.

## 판단 한계와 최소 후속 제안

원본 진단에는 teacher가 없어 cached `gait_anchor=0`이다. 새 값은 **실제 training anchor 측정이 아니다**. 저장된 deterministic 학생 진단 action과 학생이 만든 상태에 대해 공식 교사 action을 계산한 조건부 추정이다. 실제 PPO exploration action·학습 상태 분포는 다르고, 다른 cached reward들은 해당 action 이후 physics에서 측정됐다. 따라서 이 자료만으로 anchor weight 변경이나 교사 제거를 정당화할 수 없다.

교사 native 회전 능력을 가르는 최소 후속 검증은 **같은 frozen heading-180 초기 물리 상태·seed·8kg cargo·8초**에 공식 교사만 기존 live adapter로 구동하는 한 사례다. 실제 yaw rate, heading error, 위치 drift, 자세, 화물, torque를 학생 기준선과 비교한다. CPU 관측 재사용과 달리 교사가 만든 상태에서의 행동·물리가 측정된다. 이것은 부모의 선택을 위한 **제안만**이며 실행하지 않았다. 부모 승인과 현재 작업의 실제 종료·GPU lock 해제 뒤 단일 GPU 작업으로 실행해야 한다.

산출물: [JSON](teacher-180-cpu-comparison.json), [CPU 재현 script](teacher-180-cpu-comparison.py). repo 변경·환경/시뮬레이터 생성·GPU·optimizer/PPO 업데이트·외부 통신은 없었다. CPU child에서만 CUDA visibility를 빈 값으로 설정하고 native import cache를 허용된 TEMP 경로로 지정했다.
