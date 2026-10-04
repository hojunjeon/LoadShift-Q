# LoadShift-Q 2단계 정체 원인과 강화학습 방향 조사

조사일: 2026-10-04. 기준 commit: `c424725ef257382b790fbe1a1d15fa565c7282c3`. 상태: **읽기 전용 조사·제안**, 운영 적용이 아니다. 현재 Claude가 총괄한다. 학습/GPU/모델/보상/프로필/자동화를 변경하거나 새 교사·실험을 실행하지 않았다.

## 결론

현재 주된 문제는 “PPO가 2단계 보행을 전혀 배우지 못함”보다 **접근→정지→하강→유지를 한 정책에서 연결하는 마지막 전환의 불안정성**이다. 여기에 중간의 임무 변경, 물리·재시작 결함, 역할이 제한된 평지 teacher, 실패 유형을 분리하지 않은 평가·수정이 겹쳤다. 모든 수정이 잘못됐다는 근거도 없다. 2000은 1/4·3낙상, 4500은 3/4·0낙상이다. 4500의 두 2단계 미션은 모두 수치 성공했고 실패는 1단계 유지 점검이었다.

권고 주선은 **기존 PPO·보행·굽힘 가중치를 보존하고 → 제어/FSM 계약을 검증하고 → 도착 전환 전용 학습 구간을 만들고 → 실제 성공 시범을 이용한 모방학습을 보조로 붙이는 것**이다. 새 MPC 교사 전체를 먼저 만들거나 SAC로 갈아타는 것은 현재 병목에 비해 비용·위험이 크다.

## 조사 범위와 한계

- 10/01~10/03 Trainlog의 적용 기록 **29건 전부**, 관련 devlog, 현재 제어·보상·PPO 코드, 같은 세션의 완료 Stage2 경계 500~4500 **9개/36미션**, 원본 시계열을 추적했다.
- Git에서 추가로 **69ebf01 높이 결손 벌점 후보와 fb9940b 미적용 철회**를 확인했다. 이는 30번째 후보 기록이지 실제 적용 성공 사례가 아니다.
- 평지·고정/이동 하중의 7종 PD 균형 실험, 초기 mission v1~v3, 지형/화물 연구 v1~v4, 지형 예시, 메모리 누수/8192·12288 HW 프로브는 별도 실험·검증 계열이다. 이름·기록으로 분류했으며 완료 승급이나 운송 학습 성공으로 합산하지 않았다. [균형 실험](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/BALANCE_EXPERIMENTS.md), [초기 curriculum](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/CURRICULUM_DESIGN.md).
- 문헌은 관련 주요 **14개 접근 계열**을 비교했다. 전 세계 모든 RL 논문을 빠짐없이 검토했다는 의미는 아니다. 문헌 실험의 성공을 이 프로젝트 성공으로 대체하지 않았다.
- 각 경계는 Stage1→Stage2→Stage1→Stage2의 새 seed 4개다. 동일 조건의 반복 seed 시험이 아니므로 수정별 인과효과/모집단 성공률을 증명하지 않는다. 이번 조사에서 전체 영상 연속 재생을 새로 완료하지 않았다.
- 09:54 상태 스냅샷은 Stage2 완료 5010, `activity=evidence:full-sweep@5000`; PID32340의 실제 생존을 확인했다. **5000 결과는 READY 미완료라 읽거나 집계하지 않았다.**

## 1. 완료 증거에서 실패가 어떻게 달라졌는가

![Stage2 완료 심사 수치](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/rl-direction-research-20261004/stage2-sweep-outcomes.png)

| 완료 update | 거리/지형 계약 | 수치 성공 /4 | 낙상 /4 | 해석 |
|---:|---|---:|---:|---|
| 500 | 과거2m | 0 | 2 | trial0/S1 approach 0.135m; trial1/S2 approach 0.213m; trial2/S1 done 0.102m; trial3/S2 approach 0.152m |
| 1000 | 과거2m | 0 | 1 | trial0/S1 approach 0.119m; trial1/S2 brake 0.049m; trial2/S1 lower 0.085m; trial3/S2 approach 0.243m |
| 1500 | 과거2m | 3 | 1 | trial0/S1 approach 1.702m |
| 2000 | 코너5~8m/복합v3 | 1 | 3 | trial1/S2 approach 3.938m; trial2/S1 approach 5.594m; trial3/S2 approach 6.514m |
| 2500 | 코너5~8m/복합v3 | 1 | 2 | trial0/S1 lower 0.132m; trial1/S2 approach 7.133m; trial3/S2 approach 6.210m |
| 3000 | 코너5~8m/복합v3 | 3 | 1 | trial0/S1 approach 5.688m |
| 3500 | 코너5~8m/복합v3 | 2 | 1 | trial1/S2 approach 0.084m; trial3/S2 approach 2.608m |
| 4000 | 코너5~8m/복합v3 | 2 | 0 | trial0/S1 lower 0.075m; trial2/S1 lower 0.110m |
| 4500 | 코너5~8m/복합v3 | 3 | 0 | trial0/S1 approach 0.076m |

1988에서 거리 2m→5~8m, 중앙→코너, 구형 단일 family→복합 지형으로 바뀌었다. 이동 길이만 2.5~4배가 됐고 초기 큰 회전·코너 경계·실제 단차가 추가됐다. **같은 단계 번호지만 같은 학습 문제가 아니었다.** 과거 1500의 3/4와 새 2000의 1/4를 동일 조건의 역행으로 읽으면 안 된다. [Trainlog025](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261003.md).

### 최근 실패의 직접 증거

- **4500/trial0, Stage1 접근→정지 전환.** 마지막 거리 0.075749m는 제동 반경 0.075m보다 약 0.749mm 바깥이다. 34초까지 접근 상태였고 접근 기한 25.61초를 넘겼다. 발 4개가 지지하고 선속도는 0.000055m/s지만 배 간격은 0.473m, 유지 시간은 0이다. 목표 방위 오차는 1.977rad(113.3°)인데 명령은 (-0.0791,+0.1837,+0.0030), 즉 옆·뒤로 0.2m/s에 가까우면서 회전은 거의 없다. `goal_velocity`의 큰 방위 오차 전진 억제는 거리 0.3m 밖에서만 적용되고, 회전 명령은 거리 7.5cm에 가까울수록 0으로 줄어든다. **근거리 후방 목표 제어의 이 구간은 관측된 정체와 일치한다.** 유일 원인이라고 확정하려면 동일 상태·seed로 재현해야 한다.
- **4000/trial0, Stage1 하강 정체.** 마지막 거리 0.074507m, 상태는 하강, 배 간격은 0.105115m다. 마지막 5초의 250표본은 전부 굽힘과 10° 이내 자세를 만족했지만 높이 10cm는 한 번도 만족하지 않았다. 정지와 굽힘은 배웠지만 5.1mm를 더 낮추지 못했다.
- **4000/trial2, Stage1 높이·자세 동시 실패.** 마지막 배 간격 0.141146m, roll 12.65°다. 마지막 5초는 굽힘 250/250, 높이와 자세는 각각 0/250이다. 높이 벌점만 추가하면 자세까지 해결된다고 가정할 수 없다.

근거: [4500 평가](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/runs/delivery/20261001-143859/stage_2/model_4500/full-sweep/evaluation.json), [4000 평가](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/runs/delivery/20261001-143859/stage_2/model_4000/full-sweep/evaluation.json), [시계열 추출](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/rl-direction-research-20261004/latest-bottlenecks.json), [목표 명령](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/src/loadshift_q/mission_speed.py:29), [도킹 상태기](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/src/loadshift_q/docking.py:31).

## 2. 원인 분류: 확인된 사실과 가설

| 원인 | 근거와 확실도 | 판단 |
|---|---|---|
| 마지막 상태 전환 | 정체 상태, 거리 기반 회전 축소, 제동 경계는 직접 확인 | 현재 최우선 병목. 교정 효과는 대조시험 필요 |
| 학습 과제 변경 | 1988에서 거리·출발 위치·지형 변경 | 과거와 현재 성과를 같은 조건으로 비교할 수 없음 |
| 교사의 제한된 역할 | 공식 평지 정책, gait anchor는 접근·제동에서 액션 차이 벌점 | 정지·하강·유지를 가르치는 검증된 교사가 없음 |
| 전환 연습의 공백 | 25% 0m 연습과 나머지 5~8m. 중간 접근 전환 전용 구간 없음 | 코드 확인. 집중 연습의 개선 효과는 가설 |
| 한 정책에서 기술 간 간섭 | phase는 한 비트. 접근·제동과 하강·유지의 세부 구분 없음 | 정보 구분의 한계. 실패 원인으로 단정하지 않음 |
| 하강 보상의 국소 정착 | 관절 기본 자세×3.6과 높이의 지수 잠재값 합, 10.51cm 정체 | 보상 타협·학습 부족·기구학 한계를 나눠 검증 |
| 큰 초기 회전과 분포 변화 | 코너 출발, 공유 yaw·타일, 2000·2500의 큰 회전 반례 | 이전 심사에서 관측. 최근 낙상은 감소 |
| 물리·배치 결함 | 도착 패드 4.5~5.9cm 턱, VRAM 누수, NaN, 액션0의 기본 자세, 대기 표본 63.8% | 기록상 교정됨. 현재 미해결 원인과 구분 |
| 카운터와 보존 가중치의 차이 | 재초기화·checkpoint 복원 손실 기록. runtime 35개 중 28개에 롤백 계보 | 반복 계보를 합산하지 않음. 카운터만으로 보존 학습량 판단 불가 |
| 보수적 최적화·탐색 | LR1e-4 고정, clip.1, entropy.001, 4500 탐색 std 중앙값 .08976 | 느린 전환 가능성. 즉시 조정할 인과 근거는 부족 |
| 모든 미션 통과 평가 | 이전 단계 점검을 포함한 네 개의 새 미션 | 학습 개선과 승급 통과는 별개 |

현재 훈련 코드에는 지도 생성 시 20% 확률로 이전 단계를 선택하는 replay가 이미 있다. 이는 매 월드·매 물리 표본의 20%를 보장하는 것과 다르다. 이전 단계 유지 실패를 “이전 단계를 전혀 연습하지 않는다”로 설명하지 않고, 실제 단계별 활성 표본과 성공 동작 유지율을 측정해야 한다. [기존 replay 구현](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/scripts/delivery_workflow.py:187).

현재 actor는 49입력의 시간 이력 없는 MLP이며 지형 이미지와 화물 상태를 GUI에서 전달받지 않는다. actor와 critic은 같은 policy 관측 그룹을 사용한다. 운영 runner는 기본 cfg의 네트워크·PPO 값을 재정의하므로 기본 cfg만 읽고 현행 프로필을 판단하면 안 된다. [운영 runner](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/scripts/delivery_workflow.py), [관측·보상 구현](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/src/loadshift_q/isaac/delivery.py), [동결 프로필 스냅샷](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/rl-direction-research-20261004/research-snapshot.json).

### 시간과 보상 진단의 중요 정정

현재 gamma=.99, control20ms에서 할인 시간척도는 약 2초다. rollout32는 0.64초이고 GAE(.99×.95)의 기하 시간척도는 약 0.34초다. 10/15/25초 뒤 성공 보상 +200을 시작 시점에서 할인하면 약 1.31/0.107/0.000700이다. **이것이 PPO의 학습 불가능을 뜻하지는 않는다.** Critic의 다음 상태 예측과 밀집 보상이 신호를 전달할 수 있고 공식 ANYmal 예제도 gamma=.99다. 다만 연속 속도 추종과 긴 다단계 완료는 다르므로 보상항별 전달을 측정해야 한다. [현재 cfg](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/src/loadshift_q/isaac/rsl_rl_cfg.py:36), [RSL returns](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/vendor/IsaacLab/.venv/Lib/site-packages/rsl_rl/algorithms/ppo.py:163), [공식 설정](https://github.com/leggedrobotics/legged_gym/blob/master/legged_gym/envs/base/legged_robot_config.py).

Trainlog029의 “일찍 넘어지면 -222, 시간초과 -344라 최적”은 **할인하지 않은 합산 논리**다. 이것만으로 gamma=.99의 PPO에서도 최적이라고 증명할 수 없다. 기존 failure_time을 제거하자는 뜻도 아니다. 실제 항별 보상과 할인 return, 종료 벌점 -200의 적용 횟수를 대조해야 한다. 비유한 상태 실패에서 -4였던 경로는 일반 낙상과 구분한다. [Trainlog028~029](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261003.md).

4500의 탐색 std는 관절별 0.045~0.247, 중앙값 0.0898이다. 동일 std를 가정하거나 엔트로피 평균으로 추측하지 않고 동결 actor tensor에서 읽었다. [추출값](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/rl-direction-research-20261004/exploration-stats.json). 설치된 PPO의 actor·critic gradient clipping은 각각 적용되므로, 큰 critic loss가 공유 clipping으로 actor gradient를 누른다는 설명도 이 구현에는 맞지 않는다.

## 3. 외부 방법 비교: 이 과제에 적용하는 순서

| 접근 계열·원문 | 이 학습에 줄 수 있는 것 | 적용 판단 |
|---|---|---|
| [PPO](https://arxiv.org/abs/1707.06347), [대량 병렬 ANYmal](https://arxiv.org/abs/2109.11978) | 기존 정책·optimizer·보행을 보존한 개선 | 유지. 논문의 학습 시간을 다른 GPU·8kg 운송의 기한으로 해석하지 않음 |
| [Reverse curriculum](https://arxiv.org/abs/1707.05300) | 목표 근처의 유효 상태에서 시작해 시작 거리를 확장 | 현재 가장 적합. 0m 도킹과 먼 거리 주행을 연결 |
| [Automatic Goal Generation](https://proceedings.mlr.press/v80/florensa18a.html), [ALP-GMM](https://proceedings.mlr.press/v100/portelas20a.html) | 중간 난이도·학습 진척이 큰 목표와 지형 표본 선정 | 복잡한 생성기보다 실패 유형별 작은 sampler부터. 평가 seed 분리 |
| [DeepMimic](https://arxiv.org/abs/1804.02717) | 물리 시범 모방과 task RL 결합 | 검증된 정지·하강 시범에 적용 후보. 인간 캐릭터 결과가 로봇 성공 보장은 아님 |
| [Self-Imitation Learning](https://proceedings.mlr.press/v80/oh18b.html) | 자신의 과거 좋은 행동 재사용. PPO 실험 근거 있음 | 현재 성공 정책과 도킹 활용. 관측·액션 로그가 없으면 재수집 |
| [DAgger](https://proceedings.mlr.press/v15/ross11a.html) | 학생이 방문한 상태에 교사의 교정 액션 수집 | 신뢰할 교사가 먼저 필요. 시범의 분포 이탈을 보완하는 다음 단계 |
| [Potential-based shaping](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf) | 상태 잠재함수로 밀집 보상 구성 | F=gamma*Phi(next)-Phi(now)와 종료 처리 등 조건 필요. 현재 phase별 차분이 자동으로 정책 불변인 것은 아님 |
| [Asymmetric actor-critic](https://arxiv.org/abs/1710.06542) | critic에 전체 상태를 주어 가치 추정 지원 | actor49 유지 가능. critic 관측 계약 변경을 포함한 별도 실험 |
| [RMA](https://arxiv.org/abs/2107.04034) | 시간 이력을 이용한 하중·마찰·지형 적응 | 실제상황 학습 후보. 현재 도착 전환을 대신 해결하는 방식은 아님 |
| [Miki 지각 보행](https://arxiv.org/abs/2201.08117) | 외부 지형 정보와 몸체 감각을 시간 이력으로 결합 | 6~9단계·실전 후보. 현재 입력 계약 변경이 필요할 수 있음 |
| [MPC+WBC](https://arxiv.org/abs/1909.06586), [Residual RL](https://arxiv.org/abs/1812.03201) | 안정 기본 제어와 학습 잔차, 물리에 근거한 교사 | 장기 후보. 8kg·접촉·관절 한계·출력 호환을 먼저 검증 |
| [HER](https://arxiv.org/abs/1707.01495)·off-policy RL | 달성 상태를 목표로 재정의해 경험 재사용 | 현재 PPO에 단순 삽입 불가. 낙상·화물 이탈을 성공으로 재라벨하면 과제 왜곡 |
| [AMP](https://arxiv.org/abs/2104.02180) | 동작 데이터 분포를 모방하는 물리 motion prior | 적합한 로봇 시범이 없는 현재는 후순위. 자연스러운 동작과 운송 성공을 구분 |
| [Eureka](https://arxiv.org/abs/2310.12931) | LLM 보상 후보를 실제 학습 평가로 개선 | LLM의 말을 바로 정답으로 증류하는 방식이 아님. 공통 기준의 대조실험 필요 |

## 4. 추천: PPO 유지 + 전환 curriculum + 검증 시범 모방

### P0 — 제어와 상태 전환부터 검증한다

현재 정책과 optimizer를 보존한 별도 진단에서, 목표까지 거리 0.04/0.05/0.074/0.075/0.076/0.10/0.20/0.30m와 방위 0/±45/±90/180°를 교차한다. 접근·제동·하강 각각의 명령, 전환 조건, 발 지지 상태를 확인한다. 목표 근처에서 후방 목표인데 회전 명령이 사라지는 사례와, 제동 진입 경계 바깥에서 멈추는 사례를 먼저 재현한다. 정지 위치의 여유와 진입·탈출 임계값을 명시하고 하나씩 대조한다. CPU 계산으로 명령을 확인하는 것은 미션 개선을 입증하는 실제 물리 시험과 구분한다.

측정할 항목은 각 phase의 진입·체류 시간, 거리별 속도와 방위 오차, 최약 다리 굽힘, 배의 지면 간격, 기울기, 관절 한계·포화, 접촉 용량 초과와 비유한 상태 비율이다. 학습 쪽에서는 보상항별 합계와 할인 return, KL·clip fraction, 관절별 탐색 std, critic explained variance를 함께 남긴다. 이미 있는 접촉·국소 지면 시계열은 재사용한다. 큰 벌점을 추가하기 전에 어떤 항이 실패 행동을 지지하는지 확인한다.

### P1 — 빠져 있는 전환 구간을 집중 연습한다

현재의 25% 도착 상태 연습은 몸을 낮추는 동작을 가르치지만, 달려오다 멈추고 낮추는 연결을 충분히 제공하지 못할 수 있다. 훈련 전용으로 목표까지 0.15/0.3/0.5/1.0m인 유효한 서 있는 상태와 저속 접근 상태에서 출발하도록 제안한다. 가까운 거리에서 전환을 익힌 뒤 시작 거리를 늘리고 방위 오차를 키운다. 이것이 이 과제에 맞춘 reverse curriculum이다.

초기화는 reset 시점에만 하고 충돌·발 지지·화물 상태를 확인한다. 수행 중 몸체를 순간이동시키지 않는다. **25% 0m 연습과 정식 5~8m 평가 계약을 유지한다.** 추가 전환 연습을 나머지 훈련 표본 일부에 배분하는 것은 별도 훈련 계약 변경이다. 새 연습의 성공을 전체 주행 성공률에 합산하지 않는다. 공식 500 심사는 계속 5~8m, 1→현재→1→현재다.

### P2 — 이미 성공한 동작을 교사 데이터로 보존한다

4500의 성공 미션과 검증된 과거 굽힘 정책을 기술별 교사 후보로 삼는다. 성공 영상만으로는 행동 모방학습을 할 수 없다. 동일 물리에서 actor 관측 49개, 정규화 처리, 액션 12개, phase·시점·하중·지형 SHA를 직접 기록해야 한다. action=0은 모터를 끄는 뜻이 아니라 기본 관절 자세의 offset이라는 점까지 교사와 학생의 출력을 맞춘다.

검증된 정지·하강 시범에 작은 모방 보조 loss를 붙이거나, 기술별 전문가를 익힌 뒤 PPO로 다듬는다. 평지 보행 교사는 접근에 활용하고, 제동에서 멈춤 보상과 보행 교사 추종 항이 충돌하는지 따로 검사한다. 교사가 제대로 멈추고 낮추지 못하면 그 행동을 정답으로 넣지 않는다. DAgger는 신뢰할 교사가 준비된 후 학생이 방문하는 실패 상태를 교정하는 다음 선택지다.

현재 배운 굽힘을 공식 보행 정책으로 전부 덮어쓰는 재초기화는 피한다. 1단계 actual2308 이후 공식 정책 재초기화로 도킹을 잃고 772 정책을 복원했던 기록이 있다. 입력 49개가 동일해 보이더라도 서로 다른 상태에서 같은 관측이 나오는지 확인해야 한다. 학생이 알 수 없는 정보를 교사만 사용하면 완전한 모방은 보장되지 않는다.

### P3 — 관측과 장기 보상 전달은 원인이 남으면 실험한다

현재 actor의 phase 관측은 한 비트다. 접근·제동은 0, 하강·유지는 1이므로 세밀한 상태 구분은 속도 명령과 나머지 관측에 의존한다. 이것으로 충분한지 먼저 확인한다. 부족하면 기존 49입력을 유지하는 기술별 정책 선택부터 비교하고, 목표 상대 위치·화물 관측·시간 이력·별도 critic 관측은 모델 계약을 변경하는 실험으로 다룬다. 특징의 의미만 바꿔도 기존 교사와 가중치의 호환은 자동 보장되지 않는다.

장기 보상 전달 문제가 확인되면 gamma .99와 .995/.997/.999 등의 후보를 동일 표본 예산으로 비교한다. 이 숫자들은 권장값으로 확정한 것이 아니다. 현재 고정된 12288/rollout32/LR/clip/entropy는 유지한다. 변경이 필요한 실험은 운영과 분리하고 프로필 계보를 남긴다. rollout을 늘리면 VRAM 사용도 늘므로 단순히 길게 만드는 것이 답은 아니다.

### P4 — 산악·실전에서는 지각과 하중 적응을 검증한다

2단계 전환을 해결한 뒤 6~9단계에서 지형 정보를 받지 않는 MLP의 한계를 평가한다. 필요하면 추가 시뮬레이터 상태를 사용하는 교사, RMA의 시간 이력 기반 적응, 지형 지각 encoder를 비교한다. 현재 GUI에 지형이 보인다고 actor도 그 정보를 받는 것은 아니다.

MPC+WBC 교사는 장기 후보로 남긴다. 8kg 하중, 실제 접촉과 관절 한계, 역기구학상 도달 가능성, 학생의 12개 정규화 출력과의 호환을 먼저 입증해야 한다. 현재 이미 가능한 보행·굽힘을 연결하는 문제보다 먼저 제어기를 전면 재작성할 근거는 부족하다.

## 5. 변경을 채택하는 실험 계획

| 실험 | 한 번에 바꿀 것 | 유지할 것 | 채택 판단 |
|---|---|---|---|
| A 기준선 | 없음. 완료 checkpoint 선택 | 정책·optimizer·8kg·물리·PPO·진단 seed | 실패 phase와 체류 시간, 보상 기여를 기록 |
| B 전환 제어 | 검증된 근거리 명령 또는 제동 여유 하나 | 같은 checkpoint와 성공 조건·기한 | 정체 재현 사례 해소, 새 낙상이나 목표 밖 밀림 없음 |
| C 전환 curriculum | 훈련 시작 상태 분포 한 항목 | B의 코드·표본 예산·고정 PPO·정식 5~8m | 접근→하강 전환 개선, 0m 연습과 전체 주행 퇴행 없음 |
| D 검증 모방 | 기술별 모방 보조 또는 전문가 하나 | C의 분포·보상·성공 기준 | 기존 기술 보존, 높이·자세·1초 유지 재현 |
| E 시간·관측 | 진단 근거가 남은 항목 하나 | 동일 seed·예산, 별도 실험 run | 조건별 실패와 독립 평가 개선 |

진단용으로 Stage1/2, 작은/큰 초기 회전, 접근/정지/하강을 나누어 약 60개 고정 미션을 제안한다. 개발용과 미사용 평가용을 분리한다. 60이라는 숫자와 훈련 배분 비율은 설계 제안이며 현재 승급 기준이 아니다. 모든 성공·실패를 남기고, 같은 활성 물리 표본과 optimizer step 예산에서 비교한다. 새 500 심사의 네 미션은 공식 승급에 쓰고, 그 네 번의 결과를 모집단 성공률로 표현하지 않는다.

각 미션이 독립적으로 성공할 확률이 .9라고 단순 가정해도 네 번 모두 성공할 확률은 .6561이다. 실제 미션은 서로 다른 단계·seed라 이 가정이 정확하지 않다. 이 계산은 작은 전수통과 평가와 학습 진척이 다를 수 있다는 설명이며, 승급 기준을 낮추자는 제안이 아니다.

## 6. 지금 피할 방향

- LLM이 제시한 관절각을 검증 없이 교사 액션으로 쓰거나, 평지 교사를 8kg 험지·도킹 교사로 취급하기.
- 실패 seed·지형·성공 조건을 제외해서 개선으로 해석하기.
- 전체 정책 재초기화, 큰 LR·entropy 변경, SAC/Dreamer 전환을 한꺼번에 적용하기.
- 0m 연습 성공을 5~8m 완주로 표현하거나 GPU 사용률을 학습 효율과 동일시하기.
- 비할인 보상 합계만으로 PPO에서 실패가 최적이라고 확정하기.
- 완료 업데이트 수만 보고 가중치 롤백, 대기 표본, 증거 생성과 지도 재구성 시간을 제외하기.

현재 12288/rollout32에서 500 update는 명목상 196,608,000 transition이며, 월드 하나당 320초의 시뮬레이션이다. 예를 들어 초당 25,000 transition이라면 수집만 약 2.18시간이다. 이는 현재 속도를 실측해 고정했다는 뜻이 아니다. 영상 생성·지도 재구성·복구 시간도 추가된다. 병렬 월드 수가 커도 완료 시퀀스를 얼마나 다양하게 경험했는지 별도로 봐야 한다.

## 7. 프로젝트에서 실제 적용한 모든 기록

아래는 적용 Trainlog 29건의 전체 목록이다. 여러 변경을 묶은 기록도 있으므로 29개의 독립 대조실험이라는 뜻은 아니다. 1~22는 주로 Stage1 기초·운영, 23~29는 Stage2와 새 계약 관련이다. 실제 성공·미검증·롤백은 각 원본 기록을 따른다.

| 기록 | 내용 | 적용·비교 의미 | 원본 |
|---:|---|---|---|
| 001 | 00:05 실패한 500 정책 롤백과 고정 프로필의 실제 학습 적용 | 이전 실행 env1→8192; 이전 optimizer LR .00001→고정 .0001; scene 전체 교체 reset→평지 독립 native reset; 단일 dock 상태→world별 batch 상태; 반복 굽힘 자세 보상→fold/배 높이 잠재값 변화량, supported_stop weight0→5, 공식 보행 action anchor weight0→.5; training-only 근거리0%→25%(0.1m), exam… | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261001.md:2) |
| 002 | 14:21 지면 접촉 보상·제동·화물 물리 변경의 첫 production 적용 | 기존 cded4fb의 제동/높이/화물 보상·tray 물리·asset 변경이 이 production의 stage-local0 이후 실제 학습에 적용됐다. 이번 턴 추가 코드·프로필 수정이나 정책 롤백 없음. 공식 teacher에서 새 run 시작이며 기존 사용자 중단run의1500 카운터는 보존했다. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261001.md:17) |
| 003 | 16:53 도착점 무작위화와 배 접촉 표시 정리 | 목표 +X 고정→360도 무작위 방향(평지 reset별, 험지 map seed별), 험지 고정 +X 패치→선택 목표 방향 패치, 노란 원판→배 접촉부가 보이는 선택환경 테두리. 배 패드 접촉 기준·보상·PPO 프로필·5ms 물리는 변경하지 않았다. production 718 이후 적용. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261001.md:31) |
| 004 | 17:18 배 접촉 필수 제거·근접 도착 적용과 즉시 승급 심사 | 배접촉필수→실제배중앙지면간격≤.03m/원안1초안정유지, 높이보상0→.02m, 실측clearance·계약명필수평가, 사용자명시수동심사예외; production772이후적용. 관절/자세/화물보존·접근시간·고정PPO는유지. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261001.md:45) |
| 005 | 17:41 사진 검토 후 배 근접 허용10cm 적용 | 높이허용.03→.10m/높이보상목표.02→.08m/contract v1→v2; production852이후적용. 정지·굽힘·기울기·속도·원반경·화물보존·고정PPO유지. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261001.md:59) |
| 006 | 18:36 목적지정체명령 교정·하트비트정리 | 제동감속·후방선회·lower관측단서·전체미션경고를production1001이후적용.10cm/8cm/원반경/지지정지/굽힘/화물/접근기한·PPO는유지. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261001.md:73) |
| 007 | 22:17 반복정체 보상교정·공식보행 재초기화 | 시간벌점.5→2/s·gait_anchor.5→2·공식정책재초기화/의도적롤백을productionactual2308이후적용.10cm/8cm/지지정지/굽힘/반경/속도/화물성공·PPO/물리는유지. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261001.md:87) |
| 008 | 00:04 도착 후 굽힘 복원과 도착상태 연습 적용 | 정책복원/연습초기거리/진단구분을production2748이후적용. 다음3000/10000유지. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:2) |
| 009 | 01:01 목표 직전 정체의 접근 최소 명령 교정 적용 | src/loadshift_q/mission_speed.py의접근최소명령만변경. 기존최대속도·정지반경.075·lower보정.04·성공기준/PPO/물리불변. tests/test_goal_commands.py로경계·9단계최대값·lower보정검사. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:16) |
| 010 | 02:33 지지정지 경계 명령 전환 교정 적용 | src/loadshift_q/mission_speed.py STOP_COMMAND_RADIUS=.05,isaac/delivery.py 중복정지제거·lower기존정지유지. 실제3598이후production적용. 정책리셋·고정프로필/성공기준완화없음. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:30) |
| 011 | 04:03 제자리 선회 정체의 각속도 오차 벌점 적용 | src/loadshift_q/isaac/delivery.py turn_error·DeliveryCfg보상항추가,tests/test_goal_commands.py의실제함수/설정검사. 코드변경은GPU해제후실제4097이후production적용. 다른보상·명령·PPO·물리·성공조건불변. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:44) |
| 012 | 05:31 4500 낮춤 정체에 최약다리·자세 부족량 비용 적용 | src/loadshift_q/isaac/delivery.py docking_progress 최약다리·tilt부족량비용추가. tests/test_lowering_deficit_reward.py는 실패정착자세 비용증가·정상hold/approach미변경을검사한다. 적용점actual4592,코드변경은GPU잠금해제확인후에만수행했다. 고정profileSHA db55a451212e373ccd59c809be03275b490faa3c14103… | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:58) |
| 013 | 07:00 반복 접근 지연 시간 비용 교정 | src/loadshift_q/mission_speed.py 시간비용2→4/s; tests/test_dock_alignment.py 공유설정/phase비용회귀검사. sourceactual5057에서적용했으며폴딩/hold보상과PPO프로필은유지한다. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:73) |
| 014 | 09:01 반복 선회 정체의 오차 비용 강화 | src/loadshift_q/isaac/delivery.py DeliveryCfg turn_error−1→−4,tests/test_goal_commands.py 실제항/설정검사. actual5659이후production적용. 접근/brake시간비용4/s·명령·성공조건·PPO/물리·관절연출은 변경하지 않았다. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:88) |
| 015 | 10:32 6000 접근 낙상·낮춤 자세 초과의 기존 자세 보상 강화 | src/loadshift_q/isaac/delivery.py 기존flat_orientation_l2−5→−20. turn_error−4/gait_anchor2/접근시간비용4/s/최약다리부족량/명령/10도·10cm·1초성공조건/PPO/물리/가중치보존. tests/test_goal_commands.py 실제항·가중치·기울기응답·성공기준회귀검사. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:103) |
| 016 | 11:44 GUI소실 비정상종료의 실제카운터 보존 복구 | 비정상종료복구의실제정책6105롤백적용(새손실346/이전1976/합2322),same-stage6451카운터보존. 단순시작기록이아닌실제정책롤백이므로Trainlog를작성한다. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:117) |
| 017 | 12:05 반복 접근 지연의 시간 비용 강화 | src/loadshift_q/mission_speed.py4→8/s;tests/test_goal_commands.py실제DeliveryCfg의phase별−8/−8/0/0/0과기한/최대명령회귀검사. 적용시점actual6526이후production. supported_stop/turn_error−4/gait_anchor2/자세−20/굽힘/명령/성공조건/PPO/물리유지. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:132) |
| 018 | 13:14 500승급 심사·flat경로·거리진행 보상 적용 | production6791이후거리감소가중치.2→10/phase0·1만,500두순회/flat재시작/고정세션게시경로. 새정책리셋·관절강제쓰기·성공조건완화·고정PPO/물리변경없음. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:146) |
| 019 | 14:24 조용한 실행 모드 첫 적용과 저장6961 정책 재개 | quietGPU duty.5를이번재개에서최초적용;Launcher -ResumeUserStop·스킬명시권한은이번호출만적용되며Heartbeat에서이flag사용을거부한다. 새정책리셋/PPO·물리변경없음. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:160) |
| 020 | 14:43 6993 비정상 종료의 저장 정책 롤백 | 실제 정책 롤백32업데이트 적용. 기존 거리감소10/시간비용8·25%0m연습/75%2m·고정 PPO/quiet 유지. cold walking 초기화 없음. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:174) |
| 021 | 16:29 lower 목표 방향 입력 교정과 native 회귀 보존 | src/loadshift_q/isaac/delivery.py 한 식, tests/test_lower_goal_correction.py. source0eecaddfa14fa299f64593195892b32b2a02d982b8cead745a6691362645bf5b→cd1f211fd24ffeb95a75c747a45b422128d8e063bc8affe413f8389856e8a772. hold phase4 연장/ramp/teacher… | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:189) |
| 022 | 20:03 지정 세션 7060 정책 보존·최대 계산 모드 적용 | runtime前SHAcdcb86871fae49a180037c4309d57435e125d50e80082edc7a26d4bda855ca56→후SHA4d239cfb54e030b8ca152bd4d24b576a76381833bf6b45d8321b3abdbbcf3baf, normal/duty1/quietidle0을이번source7060재개에만실제적용. 학습파이프라인은독립계속실행,automationPAUSED유지. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:204) |
| 023 | 23:11 2단계 험지 batch 타일 공유 격자 적용 | scripts/delivery_workflow.py make_cfg의 험지 TerrainGeneratorCfg num_rows/num_cols를 ceil(sqrt(num_envs)) 91×91에서 rough_tile_grid(num_envs) 23×23으로, build의 env_origins를 앞 num_envs개 타일에서 rough_tile_index(i mod 529)로 바꿨다. 평가·증거(단일 월드)는 1×1로 그대로다. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261002.md:218) |
| 024 | 04:37 2단계 도착 패드 높이 정렬과 전 단계 낮추기 연습 | landing_terrain 패드 높이 ceiling+0.025→ceiling−0.02(윗면 +0.045→+0m), 낮추기 연습 대상 level 0 batch→전 학습 batch(25%, 0m). 측정: 2단계 블록 타일 패드 윗면 0.054m, 바깥 지형 중앙값 −0.005m·최댓값 0.009m. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261003.md:1) |
| 025 | 11:05 코너 출발 5~8m 복합 지형으로 2단계 이어 학습 | goals.py/mixed_terrain.py/delivery.py/delivery_workflow.py/mission_speed.py/training_gate.py, 기존 기록2m는 보존하고 새 거리 float32 기록의 수치오차만 gate에 허용했다. 보상·PPO·관측 차원·화물 물성은 변경하지 않았다. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261003.md:16) |
| 026 | 12:08 GUI 장애 복구·단일 타일 표시·정책 롤백 기록 | scripts/delivery_workflow.py/gui_learning.ps1,src/loadshift_q/terrain_visual.py/review_events.py. 명시적정책롤백과표시/복구운영변경이며terrain_contract는mixed-natural-initial-v3유지. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261003.md:31) |
| 027 | 13:02 오푸스카운터 종합 후 접근 웅크림·명령 급변·종료관절 유지 교정 | src/loadshift_q/isaac/delivery.py,mission_speed.py,scripts/delivery_workflow.py. 보상·명령·종료control과읽기전용진단을좁게변경했다. 지형/실패seed/화물/성공조건을제외·완화하지않았다. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261003.md:46) |
| 028 | 13:43 2393 관측 NaN의 환경별 실패 종료 처리 적용 | scripts/delivery_workflow.py,tests/test_continuous_pipeline.py. 비정상rough world 실패 종료/진단만 변경,고정PPO/성공계약/지형/정책은 유지. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261003.md:61) |
| 029 | 17:24 2500 교정: 낙상 보상 허점 제거·끝난 월드 즉시 재시작·지형 병렬 생성·12288 월드 | src/loadshift_q/isaac/delivery.py, scripts/delivery_workflow.py, src/loadshift_q/mixed_terrain.py, src/loadshift_q/training_gate.py, configs/gui_learning.json, 테스트 3개 파일. | [기록](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261003.md:75) |

추가 미적용 후보: [69ebf01](https://github.com/hojunjeon/LoadShift-Q/commit/69ebf01)  하강 높이 결손 벌점 → [fb9940b](https://github.com/hojunjeon/LoadShift-Q/commit/fb9940b) 적용 전 철회. 실제 효과를 측정한 시도와 구분한다.

## 8. 재현성과 운영 경계

추출자료: [경계36미션](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/rl-direction-research-20261004/boundary-metrics.json), [코드·runtime스냅샷](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/rl-direction-research-20261004/research-snapshot.json), [탐색std](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/rl-direction-research-20261004/exploration-stats.json), [최근실패상태](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/rl-direction-research-20261004/latest-bottlenecks.json). 완료 경계 9개의 READY, checkpoint, freeze 및 READY가 나열한 파일 803개의 크기·SHA를 대조했다. [무결성 확인](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/rl-direction-research-20261004/ready-integrity.json). 추출 자료의 원본과 게시본 바이트도 대조했다. 영상 판정과 시계열 판정, 문헌 결과와 프로젝트 결과를 구분했다.

이번 결과는 Claude 총괄이 선택할 **연구 제안**이다. 고정 프로필·49입력·공식 미션·훈련 분포 등을 변경하는 내용을 운영에 적용하지 않았다. 학습 프로세스·optimizer·GPU·승급·컨트롤러·review-dispatch·다른 채팅을 변경하지 않았다.
