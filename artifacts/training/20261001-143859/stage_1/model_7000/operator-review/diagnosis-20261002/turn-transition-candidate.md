# Turn-to-walk 전환: 세 READY 궤적의 오프라인 후보 비교

다음 **단일 frozen 진단 후보**로 stateless ramp **[.50,.60] rad**를 조건부 추천한다. 새 per-env 상태 없이 `.6` 부근 XY 점프를 크게 줄이고 원래 첫 보행 진입 시점을 유지한다. 다만 최종 XY 속도 `.2m/s` 하한을 보존하지 않으며 작은 명령 stall 위험이 있다. **프로덕션 적용은 승인하지 않았고 부모의 선택·승인이 필요하다.** 아래 결과는 저장된 pose에서 명령만 다시 계산한 값이며, 실제 drift 감소·접근 시간 개선·목표 달성을 입증하지 않는다.

## 입력 증거와 재계산 방법

사용한 run: `runs/delivery/20261001-143859/diagnostics/heading-7000-baseline-20261002-1527`. +90/−90/180° **모두 READY**이며, 각 marker의 aggregate SHA와 기재된 21개 파일의 크기·SHA를 검사했다. 총 63개/53,276,696 bytes를 읽었다. 모두 7000 update frozen checkpoint `d05b0b89a2a6482683b601987313c4c9e6050a158b1ac1d4613f116f3d6ff233`이고 `promotion_eligible=false`인 방향 진단 자료다.

| 사례 | READY SHA256 | files aggregate SHA256 |
|---|---|---|
| +90° | `89d6f9afd4962a77d9b8b1f32faa64f0436598c681840d5a832e70f62f814bc9` | `97ea57c5bc43667038178d6ff8f4fd9d0d19e03b110d6360d5af2d99ecb5d387` |
| −90° | `6439513ba0f5ac5453c09d10dbe2058c258a313655cf55e74ca0ca20ac13ceff` | `700edf1e4cb4e6617f309153adf9fdd60b9b6033e7ea166e2272541e43d09a8c` |
| 180° | `c8d3814d7198ca1731a33f85a5551b893306d852d7c3b7875f83cbacc0b8808e` | `503a2a60342954e1bd6783729c3b7f484a717747db1cdafef643010190bb21c0` |

사례별 400 step, 제어 dt .02s, 기록 8초다. 각 step의 policy 명령 입력 pose는 해당 row의 post-state가 아니라 **initial snapshot 또는 직전 row**다. 원시 root quaternion `(x,y,z,w)`에서 yaw를 계산하고 `goal-position`을 yaw-only 역회전한 뒤 `atan2(local_y,local_x)`로 bearing을 얻었다. 재계산한 기존 명령과 실제 policy 입력의 최대 차이는 +90 `3.92e−7`, −90 `5.01e−7`, 180 `4.77e−8`이었다. `1e−6` 초과 오차는 없다.

180° initial pose는 재계산 bearing **+π**, telemetry wrap은 **−3.141592741**, 실제 yaw command는 **+1.200000048 rad/s**다. 동일 후방 방향의 signed π 표현만으로 회전 부호를 판정하지 않았다. 두 후보 모두 **기록된 실제 yaw command를 전 1,200 step에서 그대로 보존**했다.

원본별 재계산 명령·gain·state·전환 row는 [turn-transition-candidate.json](C:/Users/SSAFY/Documents/Codex/2026-10-02/task-3/turn-transition-candidate.json)에 저장했다. 재현 코드는 [compare_turn_transition_candidates.py](C:/Users/SSAFY/Documents/Codex/2026-10-02/task-3/compare_turn_transition_candidates.py)이며 stdlib만 사용한다. 모델/시뮬레이터/GPU를 import·시작하지 않았다.

## 정확히 비교한 두 후보

공통으로 기존 거리 기반 unmasked XY를 `v_goal = local_xy/max(distance,.01) * clamp(1.5*(distance−.075), .20, stage_cap)`로 계산한다. stage 1 cap은 `.55m/s`; 일반 stage cap `.55/(1+.08*level)`도 유지한다. stop `<.05m`에서는 0, `distance<=.3m`에서는 기존 unmasked walking command를 유지한다. supported stop `.075m`, 접근 deadline `8s`, yaw formula, lower/hold correction, 49 input, weights/optimizer/PPO, 보상 weight·승급 기준은 변경하지 않는다. **walking phase(approach/brake)의 XY command만** 후보로 교체하며 lower fix는 별도 실험이다.

1. **Stateless ramp [.50,.60]**: 먼 목표에서 `gain=clip((.60−abs(bearing))/.10,0,1)`; `XY=v_goal*gain`. `.50` 이하 기존 command 그대로, `.60` 이상 0이다. `.6`에서 XY 함수는 연속이다. 원래 turn mask가 XY를 지우던 방향 밖에 새 translation을 추가하지 않는다. 새 상태·reset·checkpoint metadata가 없다. `.20`은 내부 unmasked speed 계산에 남지만 **최종 출력 floor는 바뀐다**.
2. **Conservative hysteresis [.55,.65]**: episode 초기 `walking=(abs(bearing)<=.6)`. turning 중 `abs(bearing)<=.55`면 walking, walking 중 `abs(bearing)>.65`면 turning. near-goal `distance<=.3`는 walking 상태로 갱신한다. walking이면 기존 full `v_goal`, turning이면 XY 0이다. 최종 walking `.20` floor는 유지하지만 `.55/.65`에서 hard jump가 남고, per-env 상태·부분 reset·rebuild/resume·동일 frame 반복 호출 계약이 새로 필요하다. yaw 방향 lock 기능은 아니다.

## 8초 기록에서의 명령 비교

XY 전환 횟수는 norm `1e−7` 기준 0↔양수 전환이다. TV는 연속 기록 사이 `Σ||XY[t]−XY[t−1]||`다. nominal translation은 `Σ||XY_command||*.02s`이며 **물리 경로 길이나 목적지 진전이 아니다**. 기록된 pose는 후보에 따라 달라지지 않는다.

| 방향 | 명령 | 0↔보행 전환 | XY TV (m/s) | 최대 1-step XY 변화 (m/s) | nominal commanded translation (m) |
|---|---|---:|---:|---:|---:|
| +90° | 기존 | 1 | 1.2949 | .5500 | 3.3770 |
| +90° | ramp | 1 | 1.2428 | **.0368** | 3.2906 |
| +90° | hysteresis | 1 | 1.2664 | .5500 | 3.2890 |
| −90° | 기존 | 3 | 2.6872 | .5500 | 2.9186 |
| −90° | ramp | 3 | 2.2302 | **.0774** | 2.7732 |
| −90° | hysteresis | **1** | **1.5150** | .5500 | 2.7646 |
| 180° | 기존/ramp/hysteresis 각각 | 0 | 0 | 0 | 0 |

모든 후보 XY norm은 `.55(+1e−6 수치 허용)` 이하이고 yaw는 정확히 동일하다. 전방 등 ramp gain 1 구간의 normal goal command와 near-goal command는 그대로다. 180°는 8초 동안 `.6` 부근까지 돌아오지 않아 두 후보가 바꾸는 입력이 **0개**다. 이 후보가 해당 180° 회전 문제를 해결한다는 근거는 없다.

| 기존 실제 전환 | 기존 XY 변화 | ramp XY 변화 | hysteresis 결과 |
|---|---:|---:|---|
| +90, pre 1.86s, bearing +.595531 | .5500 | .02458 | 보행 진입 pre **2.02s**로 .16s 늦어짐 |
| −90, pre 1.72s, bearing −.599470 | .5500 | .00292 | 아직 turn 유지 |
| −90, pre 1.90s, bearing −.600206 | .5500 | .03660 | 아직 turn 유지 |
| −90, pre 1.96s, bearing −.597743 | .5500 | .01242 | 보행 진입 pre **2.06s**로 처음 대비 .34s 늦어짐 |

ramp는 −90의 반복 3회 자체를 없애지 않고 **그 크기를 줄인다**. hysteresis는 반복을 없애지만 남은 진입 점프는 .55다. ramp의 nominal 명령량은 기존보다 +90 .0864m, −90 .1453m 줄고, hysteresis는 각각 .0880m/.1540m 줄었다. deadline이 8초인 현재 과제에서 둘 다 느린 접근 회귀 위험을 확인해야 한다.

## 모델·보상 영향과 권고의 한계

ramp가 새로 만드는 `0<XY norm<.20m/s`는 +90 **5 sample/.10s**, −90 **11 sample/.22s**다. 예를 들어 distance 2m, bearing .59에서 `.055m/s`, .599에서 `.0055m/s`다. 과거 low-command stall을 피하려던 최소 `.20` 설계를 다시 노출하므로, 출력 floor를 보존한 변경이라고 표현하면 안 된다.

두 후보 모두 기존 policy observation 9..11과 teacher의 command 입력을 바꾼다. 가중치와 49 shape는 그대로지만 teacher action/gait_anchor target이 바뀔 수 있다. `turn_error`는 `XY norm<1e−6 && abs(yaw)>.1 && phase<2`에서 켜진다. 코드/weight를 바꾸지 않아도 command에 따라 보상 gate는 변한다. 이 세 기록에서 gate sample 수는 기존/ramp/hysteresis가 +90 **93/93/101**, −90 **89/89/103**, 180 **400/400/400**이다. ramp에서도 zero에 가까운 보상 경계는 남는다.

실제 기존 XY command 0 구간에도 baseline 물리 path가 +90 **.589m**, −90 **.307m**, 180 **1.720m** 기록돼 있다. command가 0이라는 것이 실제 robot이 정지했다는 뜻은 아니며, 부모가 관찰한 약 `.313m/s` drift와도 구분해야 한다. 이번 오프라인 재계산은 그 물리 궤적을 바꾸지 않았으므로 **drift 감소를 주장할 수 없다**.

따라서 **ramp [.50,.60] 하나를 다음 단일 frozen 비교 진단 대상으로 추천**한다. 이유는 hidden state를 추가하지 않고 first-entry 시점을 유지하며 명령 점프 크기를 줄이는 최소 변경이기 때문이다. hysteresis의 TV/횟수 이점은 기록했지만 지연과 상태 계약 비용을 함께 고려했다. 채택 조건은 부모 선택 후 같은 checkpoint/seed로 별도 GPU 단일 변경 진단에서 작은 명령 구간의 실제 속도·stall, yaw tracking, teacher/gait_anchor/turn_error, 8초 supported stop, cargo·낙상 회귀를 확인하는 것이다. lower 위치 보정·hold bonus 수정과 합치지 않는다. 현재 파일·프로덕션 source·GPU 프로세스는 변경하지 않았다.
