# 저장 heading-180 READY: 명령 반전보다 실제 yaw 추종 부족

이 8초 기록은 **반복적인 명령 방향 반전**을 보여주지 않는다. 실제 actor가 받은 yaw command는 처음 한 step만 `+1.2rad/s`, 다음 입력부터 끝까지 `−1.2rad/s`다. 초기 ±π branch 선택 뒤 한 번 반전한 다음, 실제 body ωz가 명령을 충분히 추종하지 못하고 후반에는 반대 방향으로도 움직였다. 최소 목표 bearing은 `.955rad`로 `.6/.65rad`보다 크며 XY 명령은 400 step 모두 0이다. 따라서 이번 180° 기록의 직접 병목은 turn-to-walk `.6` 경계 chatter가 아니다.

원본의 21개 case 파일과 완성 job의 178개 manifest 파일을 크기·SHA·aggregate까지 재검증했다. READY case SHA `c8d3814d7198ca1731a33f85a5551b893306d852d7c3b7875f83cbacc0b8808e`, case JSON SHA `a0903d73548689c847b24fdda1b964062114f62b763ecd0c096ad1ac5ba694aa`, frozen7000 checkpoint SHA `d05b0b89a2a6482683b601987313c4c9e6050a158b1ac1d4613f116f3d6ff233`다. 저장된 process provenance의 delivery source SHA는 `0eecaddfa14fa299f64593195892b32b2a02d982b8cead745a6691362645bf5b`다. 현재 디스크 코드와 혼동하지 않았다. actual seed 16131165, flat/8kg/2m, policy49, normalization Identity, optimizer/policy update 0인 진단이다.

## 실제 입력·회전·drift를 분리한 구간 비교

명령은 각 row에 기록된 실제 policy input이며 actor observation[11]과 전 400 row에서 정확히 같다. 목표 heading은 initial 또는 직전 row의 원시 XYZW quaternion/position/goal에서 yaw-only inverse `atan2`로 재계산했다. 실제 ωz는 해당 step 뒤 body-frame angular velocity다. 순 yaw 회전과 goal-world-bearing 변화는 step 사이 wrap을 제거해 누적했다. 모든 heading error는 가장 짧은 방향의 절댓값이다.

| 지표 | 첫 2초 (0..2s, 100 step) | 마지막 2초 (6..8s, 100 step) |
|---|---:|---:|
| 목표 heading error 시작→끝 | 180.000°→122.624° | 76.509°→57.361° |
| error 감소 | **57.376°** | **19.149°** |
| robot 순 world yaw 회전 | −63.987° | −24.567° |
| robot 절대 yaw 경로 | 65.457° | 46.054° |
| goal world bearing shift | −6.611° | −5.418° |
| 실제 body ωz 평균 | **−.5517rad/s** | **−.2127rad/s** |
| command/body ωz 부호 일치 | 98/100 | 66/100 |
| 반대방향 body ωz >.05rad/s | — | **26/100** |
| 평균 절대 yaw 추종 오차 | .6491rad/s | .9873rad/s |
| yaw 추종 오차 RMS | .695rad/s | 1.051rad/s |
| 실제 planar drift 경로 | .35695m | .42237m |
| 순 planar displacement | .28910m | .32562m |
| goal distance 진전 | **−.16149m** | **+.27400m** |

첫 2초의 실제 body rate는 명령 크기 1.2의 약 46%, 마지막 2초는 약 18%다. 마지막 구간의 command는 모두 −1.2지만 실제 body ωz는 34/100 sample에서 양수이고, .05rad/s를 넘는 의미 있는 역방향 표본도 26개다. 작은 속도 부호를 무시한 실제 ωz 반전은 첫 2초 2회, 마지막 2초 9회다. 이는 **명령 방향 chatter와 구분되는 실제 응답의 진동·추종 부족**이다.

8초 전체에서는 robot 순 yaw −155.287°, 절대 yaw 경로 220.410°, goal world bearing shift −32.648°다. 목표를 향한 error 감소 122.639°는 robot yaw 회전과 drift로 바뀐 goal bearing을 합친 결과다. XY command 0에도 실제 경로 **1.7203m**, 순 이동 1.0799m, 최종 goal distance **1.72910m**가 기록됐다. 이 이동을 명령된 translation이나 성공한 접근으로 해석하지 않는다. world yaw 변화와 body ωz 적분도 몸의 기울기 때문에 동일한 수량이 아니며 별도로 저장했다.

## ±π branch의 실제 명령 부호

initial raw bearing은 `+π`이고 telemetry wrap 값은 `−3.141592741`이다. 첫 actor 입력은 실제 `+1.200000048rad/s`였다. 그 첫 step 이후 재계산 bearing은 `−3.140878622`로 바뀌었고 다음 입력(pre .02s / post .04s)에서 command가 −1.2가 됐다. raw bearing 차이는 −6.28247rad지만 wrap한 실제 변화는 **+.000714rad**다. 거의 동일한 후방 방향이 branch를 넘어간 것으로, 최초 명령 부호를 telemetry −π만으로 복원하면 틀린다.

그 뒤 399 step의 command는 −1.2로 유지됐다. 반복 ±π 방향 선택 때문에 후반 회전이 느리다고 설명할 근거가 없다. 마지막 2초에서 goal bearing 변화 −5.418°를 제외해도 robot의 순 회전이 첫 구간보다 크게 작다.

## cached reward와 teacher의 측정 범위

아래 값은 실제 `RewardManager._step_reward` weighted rate를 복사한 기록과 `rate*.02s` contribution의 합이다. 보상을 다시 평가하지 않았다.

| cached term | 첫 2초 rate 평균 / 적분 | 마지막 2초 rate 평균 / 적분 | 전체 8초 적분 |
|---|---:|---:|---:|
| turn_error | −1.9243 / **−3.8485** | −4.4154 / **−8.8307** | **−28.8349** |
| track_ang_vel_z_exp | .13563 / .27126 | .04916 / .09833 | .69459 |
| gait_anchor | 0 / 0 | 0 / 0 | 0 |
| goal_progress | −.80747 / −1.61494 | 1.37000 / 2.74001 | 2.70900 |
| approach_time | −8 / −16 | −8 / −16 | −64 |

실제 turn_error weight −4가 캐시에 반영됐으며 후반 yaw 추종 오차 확대와 함께 벌점도 커졌다. 첫 antipodal step 한 개에서는 actor의 +1.2 command와 post body ω를 조합해 재계산한 rate −6.14395가 cached rate −5.38844와 다르다. 나머지 399 row는 해당 공식과 `1e−5` 안에서 일치한다. 첫 row의 보상 계산 시점/branch는 입력 로그와 구분해야 하므로, 표에서는 **cached 값을 그대로 사용**했다. 이것만으로 새로운 코드 결함이나 지속 원인이라고 단정하지 않는다.

`gait_anchor=0`은 이번 **teacher가 붙지 않은 frozen inference 진단**의 결과다. 실제 학습 경로는 별도 teacher를 연결하고 teacher_actions와 policy action 차이를 평가한다. 따라서 이 0을 실학습 anchor 기여가 0이라는 측정값이나 teacher가 원인이라는 증거로 사용할 수 없다. actor/policy 입력은 검증됐지만 이번 자료로 teacher training 효과를 측정하지 않았다.

전 row의 yaw error·actual command·body/world ω·cached reward는 [heading-180-yaw-diagnosis.json](C:/Users/SSAFY/Documents/Codex/2026-10-02/task-3/heading-180-yaw-diagnosis.json), 재현 코드는 [analyze_heading_180_only.py](C:/Users/SSAFY/Documents/Codex/2026-10-02/task-3/analyze_heading_180_only.py)에 있다. 저장 자료와 stdlib 계산만 사용했으며 후보 확장·GPU 기동·프로덕션 source 변경은 하지 않았다.
