# 7000 완료 full-sweep 수치·heading·소스 감사

7000 READY 원본의 59파일 크기/SHA, READY aggregate, frozen pt/freeze/evaluation canonical SHA, 설정 프로필을 순수 읽기로 검증했다. 두 2m 미션 모두 실패다. 승급할 근거가 없으며 stage1을 유지한다. 보상·관측 추가를 포함한 개입은 부모 지시 전 적용하지 않았다.

원본: `C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/runs/delivery/20261001-143859/stage_1/model_7000/full-sweep/`

- checkpoint SHA: `d05b0b89a2a6482683b601987313c4c9e6050a158b1ac1d4613f116f3d6ff233`.
- freeze SHA: `086401d9442c1c39d64538074b76b67910a2bad83aee49974f61b042574fafea`.
- evaluation canonical SHA: `7c89134b2bac34b8bfd6eed9fedef98a65f290384678f8ec1cfafce7901aa728`.
- 7000 freeze의 누적 lost policy updates는 **2354**다. actual7000, 유효 보존 정책 업데이트 추정4646(7000−2354)을 구분한다. 이전 lost2322에서32가 추가됐으며 cold reset을 하지 않았다.

## 미션별 전체 1200행 결과와 6500 비교

아래 heading은 설정상 초기 yaw0·환경 origin·고정 goal에서 재구성한 초기 route bearing이다. 실제 yaw 오차 측정치가 아니다. 서로 다른 fresh seed이므로 시간 차이를 보상 변경의 인과 효과로 해석할 수 없다. 6500은 과거 current-stage 평가, 7000은 현 full-sweep이다.

| 경계/미션 | seed | 설정 heading/bin | 초기4초 순진행 | 초기8초 순진행 | .25m 최초 | .075m 최초 | 지지 정지 완료 | hold |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 6500/0 | 1289149408 | +106.359° / abs90..135 | .010m | 1.134m | 9.90s | 12.78s | 13.26s | 8.94s |
| 6500/1 | 1856274138 | −174.078° / abs135..180 | −.388m | −.098m | 13.98s | 15.92s | 16.40s | 6.10s |
| 7000/0 | 16131165 | +157.829° / abs135..180 | .646m | 1.353m | 9.26s | 10.74s | 11.56s | 11.20s |
| 7000/1 | 1804557059 | +126.767° / abs90..135 | .311m | 1.316m | 9.20s | 10.66s | 11.74s | 0s |

7000의 8초 시점에는 아직 목표까지 .646/.684m가 남았다. 접근·지지 정지 완료 기준8초에 둘 다 미달한다. .25→.075m에도 1.48/1.46초, .075m 진입→정지 완료에는 .82/1.08초가 걸렸다. BRAKE 구간에서 수평속도>=.05인 표본9/15개, 지지발<3인 표본3/4개가 정지 누적을 방해했다. BRAKE 구간 tilt는 최대4.00/4.50°로 지지 정지 지연의 자세 원인은 아니다.

두 미션의 24초 전체에서 body contact/unsafe body contact/belly force>1N는 한 번도 없고 화물은 모두 유지됐다. 화물 자체의 측정 접촉은 .10초에 시작하며, 이는 로봇 몸통 접촉과 다른 값이다. belly 실제 접촉은 기존 기준상 선택 사항이다.

7000/0은 최종 clearance4.745cm, HFE1.229/KFE2.309rad, 지지발4, 저속, roll9.909°/pitch−6.835°, hold11.20초다. 그러나 roll의 10° 기준 여유가 **.091°**에 불과하다.

7000/1은 LOWER11.74초 이후 끝까지 lower다. 최종 clearance5.241cm, HFE1.161/KFE2.262rad, 지지발4, 저속, 화물 유지 및 원 내부 조건을 충족하지만 roll11.647°/pitch−7.380°로 posture만 실패했다. 12.82→24.0초의 560개 표본은 **자세를 제외한 hold 조건을 전부 충족**했고 그 구간 tilt 최솟값조차11.647°였다. 따라서 낮추기 부족보다 규정 밖 roll로 정착한 것이 hold0의 직접적인 수치 원인이다.

## 초기 heading 증거와 실측 한계

현재 로컬 authoritative source에서 다음 연결을 확인했다.

- `ANYMAL_C_CFG` init_state는 pos(0,0,.6)이며 rot override가 없다. Articulation InitialStateCfg는 AssetBaseCfg InitialStateCfg를 상속한다. 기본 rot=(0,0,0,1), **xyzw identity**, 즉 설정 yaw0이다.
- DeliveryCfg가 reset_base.pose_range={}와 velocity_range={}를 설정한다. reset_root_state_uniform은 없는 roll/pitch/yaw 범위를(0,0)으로 읽고 `default_root_pose quaternion × identity delta`를 쓰므로 설정 초기 방향을 보존한다.
- 공식 미션은 record_dir에서 num_envs1이며 centered grid origin=(0,0,0)다. 설정 heading은 `atan2(goal_y, goal_x)`로 재구성했다.
- 학습 종료 표본도 frozen num_envs8192, source env_spacing8, deterministic91×91 centered grid와 env_index로 설정 origin을 재구성할 수 있었다. **6500 모든0m goal-origin=0, 모든2m goal-offset norm오차<.000020m; 7000은<.000014m**로 교차 검증됐다. 이 역시 configured initial route bearing이지 종료 시점 yaw 오차가 아니다.

시계열에는 yaw/quaternion, body-frame 목표 방향 오차, command vector가 없다. `angular_speed`는 3축 norm이므로 이를 적분해 yaw나 실제 turn duration을 얻을 수 없다. **actual initial heading error와 turn duration은 UNVERIFIED/측정 불가**로 남겼다. Vendor 파일 SHA는 supporting JSON에 기록했으나 vendor 자체는 freeze CODE_FILES에 포함되지 않았다는 한계도 명시했다.

부모가 source 변경을 지시하면 가장 좁은 관측 추가안은 기존 snapshot/snapshots에 실제 root yaw, body-frame goal heading error, base velocity command vector를 함께 기록하는 것이다. 현재 구현하지 않았으며 GPU 재평가도 하지 않았다.

## 0m/2m 및 configured heading bin 종료 표본

bin은 절대각 [0,45),[45,90),[90,135),[135,180]도다. 0m은 목표 방향이 정의되지 않으므로 별도 표시한다. 분모는 **종료 표본**이며 전체 모집단 실패율이 아니다.

| 동결 학습 window | 거리/bin | 종료 표본 | 성공 | unsafe body contact |
|---|---|---:|---:|---:|
| 6451..6500 / 31.36sim초 | 0m 연습 / heading undefined | 4357 | 4222 | 12 |
| 동일 | 2m / abs0..45° | 1915 | 473 | 0 |
| 동일 | 2m / abs45..90° | 1849 | 21 | 1 |
| 동일 | 2m / abs90..135° | 1894 | 0 | 1 |
| 동일 | 2m / abs135..180° | 1837 | 0 | 4 |
| 6993..7000 / 4.48sim초 | 0m 연습 / heading undefined | 1716 | 1661 | 55 |
| 동일 | 2m / abs0..45° | 0 | 0 | 0 |
| 동일 | 2m / abs45..90° | 4 | 0 | 4 |
| 동일 | 2m / abs90..135° | 15 | 0 | 15 |
| 동일 | 2m / abs135..180° | 17 | 0 | 17 |

6500 종료 표본에서는 큰 설정 heading일수록 on-time 성공이 없다는 방향 정렬 병목 근거가 있다. 7000의 짧은 window는 24초 full mission 생존자를 담지 못하며, 0m 종료가97.95%라고 PPO transition의97.95%가 연습이라는 뜻도 아니다. 현재 .25는 reset별 새 에피소드 추첨 확률이며 모든세계가 rollout32씩 수집된다. 이 표만으로 practice 비율이나 보상을 바꾸면 안 된다.

## 정확한 source/config 차이

6500 delivery.py는 Git96c994a의 내용에 당시 혼합 newline을 복원해 frozen SHA **96d0d092…와 바이트 수준 일치**했다. 복원 source는 task3에만 저장했다. 따라서 다음 차이는 devlog 추정이 아니라 해시로 확인한 소스 비교다.

- delivery.py: goal_progress weight **.2→10**, phase<2일 때만 적용하도록 조건 추가. 다른 차이는 quiet-mode UI 표시 한 줄이다.
- mission_speed.py: approach 시간 비용 **4→8/s**와 해당 docstring만 변경. 모든 함수 AST가 동일하다. 순수 turn angle>.6, 최소 접근 명령.20m/s, STOP_RADIUS.05m은 이미6500에 있었다.
- frozen CODE_FILES 기존10개 중 workflow/delivery/training_gate/mission_speed의4개 SHA 변경,6개 동일. runtime_pacing/run_paths 두 항목이 새 명세에 추가됐다. 전체 SHA는 source-config JSON에 있다.
- **PPO profile SHA db55a451… 동일**, frozen PPO 값 모두 동일, physics.005/control.02초 동일, asset SHA41ecedde… 동일.
- **docking.py 바이트 SHA a3b4b8e… 동일**. arrived/delivery_failure/unsafe_contact/cargo_lost/_measure_dock/_command의 AST 동일, approach_deadline 함수도 동일하다. 따라서 평가의 물리적 성공 기준이 유지됐음을 검증했다. 6500 current-stage와7000 full-sweep의 범위 차이는 별도로 유지한다.

숫자상 접근 시간은 짧아졌지만 새 seed/heading과 두 변경이 함께 있어 개선의 인과나 일반화를 확정할 수 없다. 7000/1 자세 실패와7000/0 좁은 여유도 함께 보고해야 한다. stage1 유지, 부모 결정 전 추가 보상·계측 개입 대기다.

산출물: `audit7000-summary.json`, `heading-audit.json`, `source-config-6500-vs7000.json`, `6500-delivery-source-recovered.py.txt`, `6500-to-7000-delivery.diff.txt`, `6500-to-7000-mission-speed.diff.txt`. 수치 감사는 영상 연속 재생을 수행하지 않았다. 이 Codex 운영 세션이 별도로 각 영상의25개 native 프레임을0..23.96초 전 시간대에 걸쳐 검토했다. 외부 부모는 판단과 방향을 맡고, 이 세션은 실제 검증과 지시된 작업을 수행한다.
