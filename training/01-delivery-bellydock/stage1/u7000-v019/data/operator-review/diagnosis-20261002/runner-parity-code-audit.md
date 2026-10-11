# 원본7000과 계측 original0: 코드 경로 감사

읽기 전용 CPU/static 감사다. 실행 중 GPU, repository/source, 기존 runner/helper를 변경하지 않았고 Torch/Isaac을 import하지 않았다. 수치 시계열 대조는 부모 watcher가 담당한다. `scripts/delivery_pipeline.py`는 없으며 실제 경로는 `scripts/delivery_workflow.py`다.

현재로서는 궤적 차이의 원인이 **UNVERIFIED**다. 같은 checkpoint·실제 시드·초기 goal/physical pose가 맞아도 전체 trajectory의 bitwise 재현을 인증하지는 못한다. 새 계측 run을 과거 formal run과 비교한 차이만으로 최근 source 회귀나 특정 logger의 상태 오염을 단정할 수 없다.

## 원본 코드 동일성

현재 workflow bytes에서 CODE_FILES의 telemetry.py 항목 하나만 제거하면 원본7000 freeze SHA `a25dd369dc654273fb39409c0192724dfd3f1797208c37ed74dbe2aac32adda2`와 정확히 일치한다. EpisodeEnv lifecycle, make_cfg, runner_for, load_policy, formal run_trial, pacing 본문은 원본과 같다.

GitHEAD `147698bfd56d52662931c2828d78c0893a152156`의 delivery.py를 기존 혼합 개행(246/247행 LF, 나머지 CRLF)으로 재구성하면 원본 freeze SHA `bf95614f32c9c5d5023ddcaae0e3f7ea6f5af20e19c3208005e577e51a331f88`와 정확히 일치한다. 복구본은 workspace `frozen7000-delivery-recovered.py.txt`에 보존했다. 현재와 달라진 메서드는 계측 buffer 초기화/reset/capture와 snapshot 출력뿐이다. 새 telemetry 대입을 제거한 __init__/_reset_idx/step은 원본과 AST가 같으며, _command/_measure_dock/_camera/contact 함수들은 전체 AST가 같다.

original0의 `apply_heading(None)`은 즉시 반환한다. 새 runner가 original0에 추가 goal/phase 개입이나 command/observation/reward 재계산을 수행하지 않는다. 정책은 같은 runner_for/load_policy/get_inference_policy를 거쳐 같은 obs→policy→env.step 순서로1회 호출된다. optimizerstep, extraenvstep, 추가 actuatorcompute 호출은 없다. 정책 정규화 hook은 실제 forward의 input/output을 복사하며 정규화를 재실행하지 않는다.

## 확인된 실행 차이

| 차이 | 범위 |
|---|---|
| 앞선 case | 새 original0 앞에 +90/−90/180/aligned0가 실행되어 공유 GL·Python/CUDA context가 재사용됨 |
| 초기 읽기 | snapshot2회, physical state/config/balance 조회, preview framebuffer capture 추가 |
| actor hook | actual normalization input/output의 CPU 복사·GPU 동기화 추가 |
| step 뒤 | cached balance 조회, JSONL/fsync/status/stdout 기록 추가 |
| 카메라 | formal은 step350/700에 follow/cargo로 바꿈; 새 runner는 approach 동안 overview 유지 |
| inference guard | formal은 loop 전체, 새 runner는 각step에 inference_mode; 두 경로 모두 inference |

카메라 함수는 camera view만 설정하며 physics step을 호출하지 않는다. preview는 기존 framebuffer get_frame을 읽는다. GpuPacer는 wall time에 따른 cooling pause만 수행하고 physics dt/decimation은 유지한다. 이 차이들은 실행 시간·GPU 동기화 순서를 바꾸지만, static 조사에서 보고된 trajectory 차이를 직접 설명하는 물리 상태 write를 찾지 못했다.

## getter/cache와 LSTM 상태

관절 q/qdot는 버퍼/view 읽기이고 torque/target getter는 이미 계산된 actuatorcollection 버퍼만 반환한다. balance helper는 _command, observation_manager.compute, rewardcompute, actuatorcompute를 호출하지 않는다. ContactSensor.data는 lazy update를 시도하지만 같은 Newton data_generation이면 바로 반환한다. 기존 _measure_dock/snapshot이 이미 조회한 접촉을 balance가 반복 조회해서 이력을 진행시키는 경로는 확인되지 않았다.

완전히 순수한 읽기라고 단정할 수 없는 경로는 있다. 전체 snapshot의 system_com_shift→body_com_pos_w→_ensure_fk_fresh는 오래된 FK timestamp에서 NewtonManager.forward를 호출한다. 이는 derived body pose/cache·dirty mask·sensor generation을 갱신할 수 있다. physics integration이나 actuatorcompute는 하지 않는다. 정상 reset은 이미 scene.write_data_to_sim + sim.forward로 dirty mask를 소모하며 원본 snapshot에도 같은 COM 경로가 있다. 새 initial snapshot에서 실제로 서로 다른 FK trigger가 발생했는지는 기록되지 않았다.

각 EpisodeEnv는 새 DeliveryEnv/ActuatorCollection/ActuatorNetLSTM을 만든다. 공유 GL rebind에서 LSTM hidden/cell을 전달하는 코드는 없다. LSTM 생성과 actuatorreset은 hidden/cell을0으로 만들지만, 정상 reset의 scene.write_data_to_sim이 actuatorcompute를 한 번 호출하므로 **reset 반환 시 hidden/cell이 반드시0은 아니다**. 원본·새 runner 모두 같은 reset 경로다.

부모가 다음 격리 실행에서 읽을 수 있는 실제 속성은 `robot.actuators['legs'].sea_hidden_state`, `sea_cell_state`, `sea_hidden_state_per_env`, `sea_cell_state_per_env`, `sea_input`이다. per_env hidden/cell shape는 layers×env×joint×hidden이며 `[:,0].detach().cpu().tolist()`로 복사하면 actuator를 진행시키지 않는다. sea_input은 env×joint가 펼쳐진 축×1×2이고 마지막 target−q와 qdot 입력이다. 초기와 첫 controlstep 뒤의 shape/fullSHA/maxabs를 비교할 수 있다. 과거 formal7000에는 hidden/cell과 실제 actor input 로그가 없어 그 내부 상태까지 동일했다고 인증할 수 없다.

## 현재 판단

시드 파생·checkpoint·환경 설정·core action/reset 경로를 잘못 바꿨다는 근거는 발견하지 못했다. logger에 의한 확인된 extra physics step·recurrent state carry도 없다. 초기 cache/FK, host/GPU 동기화 차이, backend/process 이력에 따른 수치 재현성은 아직 가설이다. 원인을 분리하려면 부모가 현재 code에서 기존 formal loop 그대로의 original0와 현재 계측 original0를 동시점 조건으로 비교해야 한다. 이 감사에서 추가 GPU 실행을 요청하거나 수행하지 않았다.

후속 code 비교에서는 같은 runner의 동시점 baseline과 frozen policy를 기준으로 하고, 초기 physical hash 외에 actor input/command 및 LSTM 내부 상태를 함께 확인해야 한다. 과거 formal trial은 참조 증거로 보존하되 곧바로 인과적 대조군으로 취급하지 않는다. 상세 hash·경로·한계는 `runner-parity-code-audit.json`에 남겼다.
