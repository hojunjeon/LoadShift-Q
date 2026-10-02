# 공식 teacher CPU 재구성

실제 convert_legacy_flat 함수 AST와 설치된 RSL MLPModel/GaussianDistribution으로 공식 teacher를 CPU에 strict load했다. 원본 0/1의 각 READY manifest aggregate와 전체 파일 size/SHA를 먼저 검증한 뒤 각 1200행의 같은 49차원 관측에 teacher 행동을 계산했다. CUDA visibility는 빈 값이며 CUDA 초기화·Isaac/Warp/Newton import는 없었다.

공식 teacher는 SHA 0a390f3cff1691c44d52d3fd78d6e36cad712d39c9c935a205f79173bfbac304, 983,322 bytes다. 변환은 기존 48개 열을 그대로 보존하고 49번째 phase 열을 zero로 추가한다. 실제 architecture는 49→128→128→128→12, ELU, Identity 정규화, 비 recurrent, deterministic Gaussian mean 출력이다. 필요한 actor 키는 mlp.0/2/4/6.weight, 각 bias, distribution.std_param이며 strict load가 성공했다.

Trainer.prepare는 workflow 860–861에서 공식 teacher를 pretrained 변환으로 로드한다. EpisodeEnv.step 525는 실제 현재 관측으로 teacher를 계산한 뒤 정책 행동을 전달한다. source의 gait_anchor는 -(action_manager.action-teacher_actions).square().mean(-1)*(dock.phase<2)이고 weight는 2다. 해당 gait_anchor/unsafe_contact AST는 회수한 frozen7000 source와 exact 일치한다. native termination 계산이 reward보다 먼저이며 unsafe_contact가 dock state를 갱신하므로 완료 trace의 post-phase로 gate를 적용했다.

아래는 **완료 진단 경로의 CPU 재계산**이다. 실제 production 학습 총보상 또는 측정 teacher cache가 아니다. 원 진단 cached gait_anchor는 teacher 부재로 두 case 모두 0이다.

| case | 범위 | 표본/시간 | weighted cached rate 평균 (/s) | float32 step 적분 |
|---|---|---:|---:|---:|
| original-0 | 전체 | 1200 / 24.00s | -0.350257925 | -8.406190015 |
| original-0 | 첫 8초 | 400 / 8.00s | -0.716651486 | -5.733211765 |
| original-0 | phase<2 | 1200 / 24.00s | -0.350257925 | -8.406190015 |
| original-0 | phase>=2 | 0 / 0s | — | — |
| original-0 | 순수 회전 | 188 / 3.76s | -0.885248817 | -3.328535481 |
| original-0 | 이동 | 1012 / 20.24s | -0.250872265 | -5.077654534 |
| original-1 | 전체 | 1200 / 24.00s | -0.319297550 | -7.663141018 |
| original-1 | 첫 8초 | 400 / 8.00s | -0.691145839 | -5.529166589 |
| original-1 | phase<2 | 670 / 13.40s | -0.571876208 | -7.663141018 |
| original-1 | phase>=2 | 530 / 10.60s | 0.000000000 | 0.000000000 |
| original-1 | 순수 회전 | 154 / 3.08s | -0.841505678 | -2.591837435 |
| original-1 | 이동 | 516 / 10.32s | -0.491405397 | -5.071303584 |

명령 분류는 실제 teacher/actor input의 채널 9:12만 사용했다. xy norm<1e-6 및 |omega|>.1이면 순수 회전, xy norm>=1e-6이면 이동이다. post-phase>=2의 gait 항은 정확히 0이며, 특히 lower-centered의 teacher 누락은 이 항을 바꾸지 않는다. 단 lower에서 action 차이가 크다는 이유로 gait 벌점을 추가하면 source gate를 위반한다.

관측 raw/actor concat/normalized는 모든 2400행에서 exact 동일했고 정책 행동 before-wrapper-clip과 action_raw_received도 exact 동일했다. JSON은 전체 teacher 행동12와 raw gated gait 항, weighted rate, manager float32 step/cached-rate 배열 및 입력·행동·teacher SHA를 포함한다. RewardManager의 실제 raw * weight * dt와 value / dt float32 반올림을 별도 배열에 재현했다.

수치 한계: CPU single-row와 CPU batch teacher 최대 차이는 original0 9.54e-7, original1 8.34e-7이며 rate 적분 차이는 각각 약 4.68e-8/6.21e-8이다. float64 비교도 기록했다. 이는 CPU 연산 민감도의 관측이며 GPU와의 오차 상한을 보장하지 않는다. Production의 stochastic action·8192 배치·실제 학습 경로로부터 측정된 벌점은 아니므로 보상 충돌의 학습 인과를 확정하지 않는다.

teacher를 정확한 입력 경로에 재구성하는 CPU feasibility blocker는 없다. 실제 학습에서의 영향은 다음 승인 평가 경계의 production evidence로 판단해야 한다.

Native ActionManager.action은 _action을 반환하고 process_action은 입력을 _action에 복사한 뒤 같은 slice를 각 action term에 넘긴다. 전체 2400행의 before-wrapper-clip/term raw 행동이 exact 같으므로 재계산은 gait_anchor의 raw action 계약과 일치한다. 최종 JSON의 배열 길이·float32 step 합계·original1 lower 530행의 zero gate도 검증했다.
