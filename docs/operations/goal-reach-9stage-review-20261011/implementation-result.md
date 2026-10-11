# goal-reach P0 교정 적용 결과

작성: 2026-10-11 12:20 (Asia/Seoul). 작업 ID `goal-reach-correction-20261011-114131`. 작업자 세션 `02c0a9f2-3bbe-4af3-8fed-37a41dcde598` (claude-opus-5-5, effort high, 하위에이전트 없음).
입력 보고서: [report.md](report.md). 메인 지휘자 세션 `a8a7a79f-a7b1-43f4-aac9-1920362927c2`에는 이 작업자가 직접 전달하지 않았다. 전달은 단발 실행기가 맡는다.

**요약.** 보고서 P0-A·P0-B·P0-C와 테스트·README 정리를 구현했다. 최신 정책을 repair로 저장하고(1312), 새 코드로 headless 학습을 재개했다(첫 완료 업데이트 1313). 보상·관측·제어·물리·자산·정책 구조는 바꾸지 않았다. 따라서 이번 작업은 행동 개선이 아니고, 판정과 기록의 정확성 교정이다. 후속 학습 교정(P1~P3)은 적용하지 않았다. 근거와 확인 조건은 6절에 있다.

## 1. 시작 시 확인한 상태

| 항목 | 확인 결과 |
|---|---|
| 활성 실행 | `active-run.json` → `runtime/continue-s1-u37-1791654871635494800`, `run.json.active_execution` 같음 |
| 학습 상태 | `state.json` status `training`, 1265 업데이트, α 0, `user_stopped=false`, `correction_needed=null` |
| 실제 PID | 학습 PID 51480(부모 5680) 살아 있음. GPU 1개 작업 |
| 메인 지휘자 | Claude CLI 프로세스 없음(부모 32860 종료). 대기 스크립트 `conductor_wait.py`(PID 11028)는 고아 상태로 남아 있으나 락을 갖지 않는다. 종료시키지 않았다 |
| 운영 보류 | `review-dispatch.json.operation_hold`는 Codex 관리 보류다. 인간 학습 stop이 아니다 |
| Git | 브랜치 `codex/belly-docking-curriculum`. 다른 작업의 dirty 파일: `docs/devlog/261011.md`(#156), 보고서 폴더, 검증 자료 폴더. 모두 보존했다 |

## 2. 변경 내용과 이유

### P0-A. 운송 성공과 도킹 진단의 분리

- 결함(사실, 코드 확인): goal-reach도 `docking_required=True`다. 평가에서는 도착 뒤 3.5초 동안 스크립트 도킹을 실행한다. 이때 `dock.failed`(배가 굽힘 기준 전에 닿는 접촉 포함)가 `base_contact` 종료와 `unsafe_body_contact`가 된다. 그 결과 `numeric_success`가 false가 되고, `run_trial`의 `fall`이 true가 되어 `formal_safety_failure`가 정식 안전 실패로도 센다. 보고서의 합성 재현(HFE 0.8 rad, 10 N)과 같은 경로다.
- 변경:
  - `src/loadshift_q/goal_reach.py`: `split_transport(rows)`(첫 유효 도착 step까지가 운송), `phase_outcome(rows)`(낙상=비안전 접촉 또는 기울기>45°, 화물 손실, 최대 기울기), `transport_safety_failure(trial, rows)`를 추가했다. `numeric_success`는 도착과 **도착까지의** 안전만 본다. 시계열이 있으면 시계열이 판정한다.
  - `scripts/delivery_workflow.py` `run_trial`: goal-reach 기록의 `fall`·`cargo_loss`·`max_tilt_deg`는 운송 구간 값이다. 도착 뒤 구간은 `docking_diagnostic.post_arrival`(rows, fall, cargo_loss, max_tilt_deg)에 따로 남긴다.
  - `src/loadshift_q/gate_calibration.py` `trial_numeric`: 안전 실패를 운송 구간으로 계산한다.
  - `src/loadshift_q/promotion_rule.py` `evaluate`: 도킹 중 낙상·화물 손실을 `docking_safety_events`로 보고한다. 승급을 막지 않지만 결과에서 빠지지 않는다. 운송 중 낙상·화물 손실은 그대로 승급을 막는다.
- 바꾸지 않은 것: 45° 기울기, 접촉 판정, 화물 손실 기준, 도킹 스크립트, 평가 종료 조건. 기존 500·1000 증거와 판정 영수증은 고쳐 쓰지 않았다. 두 심사는 도착 0건이라 새 판정에서도 결과가 같다.

### P0-B. 마지막 250 업데이트의 정확한 정책 구간

- 결함(사실): `training_rates`가 창의 행 수 비율로 구간을 잘랐다. 업데이트당 종료 에피소드 수가 성능에 따라 달라지므로 구간이 틀린다(보고서: 1000 심사에서 근사 71,059건, 정확 80,387건).
- 변경:
  - `delivery_workflow.py`: `Trainer.update`가 롤아웃 직전 `EpisodeEnv.policy_updates=self.completed`를 설정한다. 이 롤아웃에서 끝나는 모든 종료 행에 `policy_completed_updates`를 기록한다. 의미: 그 에피소드가 끝난 롤아웃을 실행한 정책의 완료 PPO 업데이트 수다. 창 `episodes-A-B`는 정책 A..B-1의 행을 갖는다.
  - `promotion_rule.py`: `_window_rows`에 9번째 열(정책 카운터)을 추가하고 캐시 접두사를 `p-`로 바꿨다. `tail_rows`는 정책 N-250..N-1 행만 고른다. `lineage_windows`는 더 새로운 실행의 `start_completed`를 `superseded`로 넘긴다. 이전 체크포인트에서 재시작해 버려진 정책 행(카운터 ≥ 재시작 지점)은 세지 않는다. 단계 경계에서 계보 탐색을 멈추는 기존 규칙은 유지했다.
  - 카운터가 없는 옛 창은 기존 비율 근사로 고르고 `approximate_rows`로 수를 표시한다. 과거 원본 JSON은 고쳐 쓰지 않았다.
- 계약·지형·관측 구조·α 필터는 그대로다.

### P0-C. 실패 미션의 실제 입력·행동·종료 이유 보존

- 결함(사실): `run_trial`은 actor 관측·raw action·applied action을 모았지만 성공한 미션에서만 저장했다.
- 변경: 모든 정식 미션이 `policy-io.npz`(actor_observation, raw_policy_action, applied_normalized_action, measured_time_s)와 `policy-io.json`을 남긴다. json에는 체크포인트 SHA, 샘플 수와 제어 step 수, 마지막 step의 종료 term 값(`ended_by_termination`, term별 bool), `dock_phase` 전환 시각, 데이터 SHA를 넣는다. 목적 필드는 "diagnostic record of every formal mission; not teacher data"다.
- 성공 교사 조건은 유지했다. `teacher-trajectory.json`은 수치 성공 미션에서만 쓴다. 데이터 파일 이름만 `teacher-trajectory.npz`에서 `policy-io.npz`로 바뀌었다(같은 바이트를 두 번 저장하지 않으려는 것). 저장소 안에 teacher 데이터를 읽는 코드는 없다(검색 확인).
- 크기(추정): 701 입력·약 1,700 step이면 미션당 압축 전 약 5 MB다. 1000 게시본(767 MB)에 비해 작다.

### 테스트·문서 정리

- `tests/test_goal_reach.py`: 사라진 외부 `goal-head` 폴더 비교를 기대 해시 `0c74ecf6…`로 바꿨다. 이 값은 goal-reach 도입 전 코드(`da8512b^`)와 현재 코드에서 같게 계산됐다.
- `tests/test_continuous_pipeline.py`: 가짜 미션이 실제 환경 인터페이스(관측 `policy`, `action_manager`, `termination_manager`, 행의 `time_s`)를 갖도록 고쳤다. HEAD에서 이미 실패하던 두 테스트가 이제 실제로 `run_trial`을 검사한다. HUD 줄 수 기대값을 현재 6줄로 고쳤다.
- `README.md`: 현재 과제(`goal-reach-v1`) 안내를 추가하고, 배 접촉 성공 기준과 2026-10-01 상태를 이전 과제 기록으로 표시했다.

## 3. 검사

- 새 테스트(모두 통과, 깨끗한 사본):
  - `test_scripted_docking_after_a_valid_arrival_cannot_cancel_the_delivery_but_stays_on_record`: 도착 뒤 비안전 접촉은 성공을 유지하고 진단에 남는다. 같은 접촉·46° 기울기·화물 손실이 도착 전이면 실패한다. 승급 결과의 `docking_safety_events==[0]`.
  - `test_the_tail_is_selected_by_policy_count_not_by_a_share_of_rows`: 업데이트당 에피소드 수가 9:1로 다른 창에서 정확히 250건(정책 250..499)을 고른다. 같은 행에서 카운터를 지우면 옛 근사(1250건)가 나오고 `approximate_rows`로 표시된다.
  - `test_a_restart_from_an_earlier_checkpoint_drops_the_discarded_policies`: 450에서 재시작한 계보에서 옛 실행의 450..479 행을 세지 않는다.
  - `test_goal_reach_trial_separates_transport_from_docking_and_keeps_policy_io_of_failures`: 실패 미션의 `policy-io` 프레임 수가 제어 step(8)과 같고, NaN과 마지막 입력이 남고, 종료 term이 기록되고, teacher manifest가 없다.
  - rough batch 테스트에서 종료 행에 `policy_completed_updates`가 붙는지 확인했다.
- 회귀 비교: `git archive HEAD` 사본과 작업 사본에서 `tests/` 전체(`test_dock_alignment.py` 제외, GPU 사용)를 실행했다. HEAD 실패 49건, 작업 사본 46건. 새 실패 0건. 고쳐진 테스트 3건(`test_b5_a_resized…`, `test_speed_fields…`, `test_v5_mesh…`). 남은 46건은 HEAD에서도 실패하던 오래된 테스트다.
- Isaac Lab `TerminationManager.active_terms`·`get_term`이 존재하고, `reset`이 term 값을 지우지 않음을 vendor 소스에서 확인했다.
- GPU 평가 경로의 새 코드(`policy-io`, 종료 term 읽기, 운송·도킹 분리)는 아직 실제 GPU 미션에서 실행되지 않았다(UNVERIFIED). 첫 실행은 1500 full-sweep이다. 학습 중 두 번째 GPU 작업을 만들지 않으려고 별도 GPU 시험을 하지 않았다.

## 4. 적용과 계보

| 항목 | 값 |
|---|---|
| repair 요청 | 2026-10-11 12:02:47, `delivery_workflow.py repair --run runs/delivery/goal-reach-20261011` |
| 저장 체크포인트 | `runtime/continue-s1-u37-1791654871635494800/interrupt_1312.pt`, SHA-256 `b0774c641032d40d7b43ea1bf160ac426168cfc51dcd5a4982f0c6f9ae18a403`, iter 1312, actor 512×701, critic 512×718, Adam state 17개, task `goal-reach-v1`, schema `delivery701-goal-v1`, next_episode 351751, 8 kg |
| 종료 확인 | 상태 `awaiting_correction`, `user_stopped=false`, 학습 PID 51480 종료(12:03:35), GPU 메모리 10 MiB, `delivery_workflow` 프로세스 없음 |
| 학습 구간 | `training-windows/episodes-1000-1312.json`(449,122,325 B, 카운터 없음) |
| 재개 | 12:04:13, `scripts/gui_learning.ps1 -Mode Detach`, `continue --run runs/delivery/goal-reach-20261011 --power-mode quiet`, `--gui` 없음. 런처 PID 7904, 학습 PID 1768 |
| 새 실행 | `runtime/continue-s1-u1312-1791687848850150900`. `run.json.active_execution`·`active-run.json` 일치 |
| 정확한 로드 | `startup-preservation.json`: actor·critic·optimizer 모두 true, source SHA `b0774c64…`, start 1312, master_seed 20260930, next_episode 351751 |
| 코드 적용 | manifest `code_sha256`의 `delivery_workflow.py` `cb11659a…`, `goal_reach.py` `f4240124…`가 작업 트리 파일 해시와 같다. `code_drift` 비어 있음 |
| 첫 완료 업데이트 | 1313: α 0, critic_warmup 0, collect 17.2 s, learn 1.5 s, 14,063 전이/s, VRAM peak 2,816 MiB(nvidia-smi 6,233 MiB) |
| 정책 계보 | 공식 험지 정책 → train(…37) → continue-s1-u37(37→1312) → continue-s1-u1312(1312→). 롤백 없음. 가중치 손실 없음 |

- 전원 설정: manifest `power_mode`는 저소음모드, GPU 한도 45 W, `os_mode_matches=false`다. 이전 실행과 같은 상태다. OS 전원 설정은 바꾸지 않았다.
- 경로 이탈(사실): 제 명령의 이스케이프 실수로 Detach 로그가 `logs/learning/goal-reach-20261011/launches$TS-continue-p0-1312/`에 만들어졌다. 정상 위치는 `logs/learning/goal-reach-20261011/launches/<시각>-continue-p0-1312/`다. 학습 프로세스가 쓰는 중이라 옮기지 않았다. 학습이 끝난 뒤 같은 볼륨에서 옮기고 `path-redirects.json`에 기록해야 한다.
- 학습 종료 시 ExitWatch가 `review-events/`에 종료 이벤트를 남겼을 수 있다(dispatch `enabled=false`라 대기만 한다). 이 종료는 계획된 repair이고 이미 재개했다. 같은 이벤트로 다시 재시작하지 않아야 한다.

## 5. 남은 가설과 미확인 범위

- P0 변경은 행동을 바꾸지 않는다. 행동 개선 효과는 없고, 측정할 대상도 아니다.
- 1500 심사의 마지막 250 구간(정책 1250..1499) 중 1250..1311은 카운터 없는 창에 있다. 그 부분은 근사로 집계되고 `approximate_rows`로 표시된다. 1312..1499는 정확하다. 2000 심사부터는 전부 정확하다. α=0 이후라 α로 복원할 수 없고, 1250 시점의 에피소드 번호를 담은 파일도 남아 있지 않다(자동 저장이 50마다 덮어씀).
- `policy-io`와 운송·도킹 분리 기록의 실제 GPU 출력은 1500 full-sweep에서 처음 확인된다.

## 6. 후속 교정 판단 (적용하지 않음)

재시작 전 창(정책 1000..1311)의 정식 5~8 m 훈련 행을 읽었다(읽기 전용).

| 구간 | 행 수 | 도착 | 기울기>45° | 몸 접촉 | 화물 손실 | 시간 초과 |
|---|---:|---:|---:|---:|---:|---:|
| α 0.10~0.20 (정책 약 1000~1100) | 33,659 | 0.918 | 0.006 | 0.004 | 0.001 | 0.072 |
| α 0.05~0.10 (약 1100~1150) | 12,538 | 0.775 | 0.021 | 0.012 | 0.001 | 0.190 |
| α 0~0.05 (약 1150~1200) | 8,789 | 0.572 | 0.035 | 0.023 | 0.002 | 0.368 |
| α 0 (1200~1311), 전체 | 28,708 | 0.574 | 0.030 | 0.020 | 0.0025 | 0.373 |

α 0 행의 안전 실패 합계는 0.053이다(같은 크기 4구간의 평균).

- α 0 구간을 시간순 8등분하면 도착률은 0.198, 0.666, 0.587, 0.354, 0.588, 0.939, 0.674, 0.587이다. 각 구간은 대부분 지도 1개라 지도 난이도 편차가 크다. 전반 평균 0.451, 후반 평균 0.697로 오른다. 안전 실패는 전반 0.059, 후반 0.047, 마지막 1/8은 0.018이다.
- 판단: 0 정체나 급락 지속이 아니라 회복 중이다. 안전 실패는 비계 시기(약 0.011)보다 높지만 α 0 안에서는 내려가고 있다. 1200까지의 비계 일정은 설계된 변경이고, 정책은 α 0에서 112 업데이트만 학습했다. 같은 문제에 새 보상·명령 교정을 겹칠 근거가 부족하다. 그래서 학습을 유지한다.
- 실패 위치(사실): α 0 시간 초과 10,703건의 종료 시점 목표 방위는 0~45° 27.8%, 45~90° 37.2%, 90~135° 28.1%, 135~180° 6.9%다. 측지 거리 중앙값 1.52 m(사분위 0.93~2.35 m), 종료 속도 중앙값 0.31 m/s다. 즉 출발 방향보다 **목표 근처에서 목표가 옆에 있는 채로 움직이며 수렴하지 못하는** 실패가 많다(추정: 근거리 회전·감속 부족 또는 목표 주위 선회).
- 보고서 수정: P1의 "실패 방위 25% reset 배정"은 출발 방위를 바꾸는 안이다. 위 실패는 출발이 아니라 목표 근처에서 생긴다. 따라서 그 안은 현재 증거와 맞지 않을 수 있다. 25%라는 값도 근거가 없다. 1500 증거로 실패 위치를 다시 확인한 뒤 원인 하나를 고른다.

## 7. 메인 지휘자에게 인계하는 확인 조건

1500 full-sweep READY와 동결 창(`episodes-1312-1500.json`)에서 다음을 확인한다.

1. 새 창의 모든 행에 `policy_completed_updates`(1312..1499)가 있는지 확인한다. 없으면 P0-B 적용이 실패한 것이다.
2. 각 정식 미션 폴더에 `policy-io.npz`/`policy-io.json`이 있고 `samples==control_steps`인지 확인한다. goal-reach 기록에 `docking_diagnostic.post_arrival`이 있는지 확인한다.
3. α 0 훈련 행(정책 1312..1499, 정확)의 도착률과 안전 실패율을 지도 단위 편차와 함께 계산한다.
   - 안전 실패가 0.05를 넘어 유지되거나, 도착률이 0.6 미만이면서 1200~1311보다 오르지 않으면 교정 후보로 본다.
   - 교정 전에 시간 초과의 종료 방위·측지 거리·속도와 정식 미션의 `policy-io`(행동 크기·관절 포화·yaw 오차 변화)로 원인을 하나 고른다. 후보: 근거리 감속·회전(도착 조건 0.3 m/s와 선회의 상호작용 포함), 낙상의 화물 조건(질량·충격 위상), 지도 장애물 종류.
4. 1500 승급 판정에서 `approximate_rows`가 있으면 그 행 수를 영수증에 적는다.

## 8. 롤백 조건

- 1500 full-sweep 생성이 새 코드(`policy-io` 저장, 종료 term 읽기, 운송 분리) 때문에 실패하면: 실패 기록(`evidence-failures.jsonl`)의 traceback을 확인하고, 해당 커밋의 `run_trial` 변경만 되돌린 뒤 repair·재개한다. 정책·optimizer·카운터는 영향받지 않는다.
- 새 판정이 운송 중 실제 낙상·화물 손실을 성공으로 세는 사례가 영상·시계열로 확인되면: `split_transport`의 도착 step 판정을 고친다. 그 전까지 해당 미션을 승급 근거로 쓰지 않는다.
- 훈련 행의 카운터가 실제 롤아웃 정책과 어긋나면(예: 창 A-B 밖의 값): `tail_rows`를 근사 경로로 되돌리고 원인을 조사한다.

## 9. 기록

- trainlog: 쓰지 않았다. 이번 변경은 기록·판정 변경이고, 정책·학습 설정·보상·관측·제어·물리·자산 변경이 아니다. trainlog 규칙상 재시작만으로는 기록 대상이 아니다.
- devlog: `docs/devlog/261011.md` #157.
