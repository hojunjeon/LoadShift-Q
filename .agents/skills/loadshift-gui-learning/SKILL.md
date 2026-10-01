---
name: loadshift-gui-learning
description: Run and supervise LoadShift-Q native GUI training as one persistent pipeline with per-stage update counters. From an external heartbeat, judge the 500-update current-stage evidence (maintain or repair) and the 10000-update all-stage evidence (maintain, repair or promote), repairing and restarting failures without a retry limit. Only the user may stop learning.
---

# LoadShift-Q GUI learning

Use the user's LoadShift-Q checkout, currently `C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q`. Read its `AGENTS.md` and **`docs/BELLY_DOCKING_WORKFLOW.md`** for the current contract. `docs/DELIVERY_WORKFLOW.md` preserves older evidence, not current success/promotion rules. The tracked skill is `.agents/skills/loadshift-gui-learning`; `scripts/gui_learning.ps1 -Mode Install` installs the same skill in Codex's user skill directory.

## Controller model and lifecycle

Run substantive Start/Heartbeat work through `powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Start` or `-Mode Heartbeat`. That launcher uses **gpt-6.1-sol, high, service_tier=default**. A desktop heartbeat inherits its chat settings and cannot select these fields; it dispatches this launcher. If already running inside this launcher, execute the work below directly and never run `-Mode Start`/`-Mode Heartbeat` again. Record CLI model/settings evidence from `runs/delivery/controller-state.json` (PIDs, exact command line), not merely prompt text.

The launcher owns `controller.lock`; do not treat your own lock as another job. One controller and one GPU job per project; `gpu.lock` stays independent. A controller still inside its turn (no `turn.completed`/`turn.failed` yet) is never reclaimed or duplicated, however slow or silent it is (for example while editing code): a second launcher prints `Another controller is active` and exits.

The launcher starts Codex with stdin/stdout/stderr as files and inheritance limited to those handles, waits on the process handle (never pipe EOF), and after the turn event gives the CLI `-TurnGraceSeconds` (30) to exit, then stops waiting and releases the lock even if the CLI lingers (its PID is kept in `controller-state.json` as `lingering_after_turn`). It never terminates a finished controller, its descendants or detached GPU jobs; only an interrupted launcher (Ctrl+C) ends a controller that has not finished its turn. Why: on 2026-10-01 a controller turn completed at 07:17 but the lock stayed held until the GPU job ended (~08:10); a job started with `Start-Process` inherits every inheritable handle of its starter, and a held pipe never reaches EOF. `scripts/gui_learning.ps1 -Mode Check` exercises this with fake processes (no Codex API, no GPU).

**Start every GPU job (train, continue, correct, resume, evaluate) with the launcher's detach mode, never with `Start-Process`, `Start-Job` or `&` in the background:**

    $py = (Resolve-Path vendor/IsaacLab/.venv/Scripts/python.exe).Path
    $env:PXR_WORK_THREAD_LIMIT = '1'
    & scripts/gui_learning.ps1 -Mode Detach -Program $py -StdoutLog "$run/job.stdout.log" -StderrLog "$run/job.stderr.log" `
        -ProgramArguments 'scripts/delivery_workflow.py','continue','--gui','--run',$run

It inherits nothing from this turn (the turn can end while learning runs), connects only the two log files, waits `-StartupSeconds` (10) to catch an immediate crash (exit 2 with the stderr tail) and prints JSON. Its `pid` is the venv python launcher; the training PID is in `active-run.json`. Then verify the first update and one native renderer frame briefly and return. Hidden refers to the console; Newton's native GUI stays visible.

## Pipeline contract

The pipeline is persistent and autonomous: it never stops, waits for you, judges or promotes at a boundary. Counters are **stage-local** (completed PPO updates at the current stage; no overall cumulative counter; a promotion starts the new stage at 0). At stage-local multiples of **500** it freezes the exact `model_<N>.pt` and produces **current-stage evidence**: 2 fresh-seed full-2m missions with complete videos, timeseries and metrics. At multiples of **10000** it additionally produces **full-sweep evidence**: the same pt on stages 1..current twice (1→…→current→1→…→current, fresh seed/map/cargo state per mission, no learning between missions). Evidence carries no pass/fail verdict; the heartbeat writes it.

Evidence layout (names per `src/loadshift_q/training_gate.py`): `<run>/model_<N>/freeze.json`, then `current-stage/` and `full-sweep/` below it, each ending with `READY.json`, a hashed file manifest written last. **Complete** means `READY.json` present, every listed file's size and SHA-256 matching, and the frozen checkpoint agreeing with `freeze.json`. `WRITING.json`, `*.partial-*`, `FAILED.json`, `INTERRUPTED.json` or a hash mismatch means not complete: never review, copy or publish it, and keep using the previous complete set. Evidence videos are canonical 1280x720 from the pinned native framebuffer; a recording with resized or missing frames is never complete (no `READY.json`, kept as a `*.partial-*` attempt and retried). A frozen pt may be published while its evidence is still being produced.

## Heartbeat: one bounded decision

Resolve the requested run or `active-run.json` (neither: return without inventing a run), `controller-state.json`, `runs/delivery/recovery-request.json` (a pending user-authorized correction: reconcile its count/checkpoint with state and the live GPU job, mark it consumed with the actual child run/PID only after verified startup, never reapply a consumed request to a newer run), human-stop state, and whether a GPU job is really alive (acquire `gpu.lock` with timeout 0; a stale lock file is not a job). Ignore incompatible old-schema policies. Resource-probe runs (`resource-probe-*`) are benchmarks, never recovery targets.

1. **A live pipeline is never interrupted, and reviewing never stops it.** Pick the latest complete `current-stage` and the latest complete `full-sweep` evidence you have not reviewed. `<run>/evidence-index.json` (also referenced by `active-run.json` as `evidence_index`/`latest_complete`) and `state.json` (`evidence_pending`, `next_boundary`) point to them; confirm each with the read-only `verify --run <run>/model_<N>/current-stage` or `.../full-sweep` (it checks `READY.json` and the frozen checkpoint). A newer boundary that is still being written is not waited for.
2. **500 scope, current stage only.** Read each complete timeseries and inspect each video's full time span: approach, stop, leg folding, first belly contact, final hold, failures. Use native local video/frame evidence and distinguish sampled frames from continuous playback; if the view is insufficient the verdict is **uncertain**. Metrics or an attractive clip never override a failure. Write `visual-review.json` (exact checkpoint/evaluation hashes, reviewer, pass/fail/uncertain, per-mission and per-time evidence) and record the gate with `review --run <run>/model_<N>/current-stage` (its `passed` stays null: current-stage evidence is never promotable). Then **maintain** (nothing concrete to fix: send nothing, leave the pipeline running, record the decision) or **repair** (a concrete control/observation/physics/reward/asset/code defect): send the repair handoff `repair --run <run>`; the pipeline saves at the next update boundary and ends as `awaiting_correction`; then fix, run the affected checks and restart the same stage through Detach with `continue --gui --run <source-run>` (healthy gait, unlearned docking; keeps weights/optimizer) or `correct --gui --run <source-run> --checkpoint <official-teacher-or-current-policy>` (degraded gait; roll back, preferring verified healthy policies). Neither needs a boundary checkpoint, a failed review or a pass proof. A 500 review never promotes.
3. **10000 scope.** Additionally review the latest complete `full-sweep` evidence the same way, every mission of stages 1..current in both sweeps. Outcome: maintain, repair or **promote**. Promote once, and only when every mission passes video, metrics and evidence integrity and the stage is below 9: `review --run <run>/model_<N>/full-sweep` then `promote --run <run>/model_<N>/full-sweep`. Failed, pending or uncertain evidence means more learning at the same stage. Never certify with diagnostic, interrupted or smoke checkpoints.
4. **Promotion handoff.** After `promote` the live pipeline applies the request at its next update, saves its newest checkpoint, writes `stage-handoff.json` and ends as `awaiting_stage_change`. That is not an error and the run never gets `continue`, `correct` or `train`. Start the next stage with `resume --gui --run <resume_run>` (the folder `promote` printed) through `-Mode Detach` (`--resume-user-stop` only after an explicit user resume). The request goes to the newest same-stage descendant even when it is no longer live, and the unlock in `curriculum-state.json` is committed with the valid handoff/`resume`, so no unlock right after `promote` is normal. A handoff is consumed once: after startup check that the new `stage-*` run has stage-local count 0 with the carried lineage and that the handoff records the child that consumed it. A second `resume` of the same handoff is refused (it names the existing child); never create another stage child.
5. **Final stage (9).** A passing 10000 `full-sweep` at stage 9 is reported as curriculum completion with decision **maintain**. Never call `promote` (it refuses at the final stage) and never stop anything: learning continues and only the human stops it.
6. **Success** is purposeful walking into the yellow circle, supported stop for .5 s on at least 3 feet, deliberate leg folding, **measured belly-pad bottom-centre clearance within 10cm above the real ground inside the circle** and a stable 1 s hold (contact optional) with cargo retained. Failure includes belly crawling or flopping, off-circle or unsafe contact, impact, cargo loss, timeout. Read the exact thresholds in `docking.py`; never relax them to force progress. The training-only 25% near-goal practice is not evidence of success.
7. **Publish** every completed 500/10000 evidence set not yet published, oldest first, even while learning runs (below).
8. **No live pipeline:** a non-human stopped/error/maintenance run, including a non-boundary checkpoint, is diagnosed, corrected and restarted with its saved stage-local count (a 320 recovery targets the next 500, never 0). After a hard crash `state.json` still carries the latest durable checkpoint with its own count: `continue`/`correct` keep the actual last known stage-local count, episode, seed and mass even when that policy is older, and record the difference (lost updates, restored-policy count versus actual count) as a rollback in the child manifest/lineage. Never present older weights as current and never reset the count silently; the rollback becomes a Trainlog entry only when it is applied to a production run. A restart also regenerates every missing or failed evidence scope of earlier boundaries of the same stage, also after a non-boundary interrupt. A stop recorded in the source run, also one written after the process exited, is a human stop: `continue`/`correct`/`resume` need `--resume-user-stop`. `train --checkpoint` accepts only the official teacher; current-schema policies go through `continue`/`correct`. A human stop is honored.

Edit code, physics or assets only while no GPU job runs (after `repair` saved the run); they need affected checks, a devlog entry and a related Korean commit+push. Retry counts are recorded without a ceiling and the learning rate is fixed. Preserve the stage-local count, episode, seed, mass/distance, stage and source hash. Native modes create child folders: verify startup and track the child in `active-run.json`. Never issue stop yourself. Do not message other chats or delegate further.

## Training records and publication

Use `.agents/skills/trainlog/SKILL.md` **only for actual applied training modifications**: policy/settings/reward/observation/control/physics/assets, their before/after values, reasons, application point and verification. No Trainlog for startup, stop, progress, exam, evidence, promotion or publication alone; use run logs/JSON. Pending changes remain recovery requests until applied. Code implementation is a devlog matter, not Trainlog.

The user authorizes commit/push of every completed boundary's frozen pt, all evidence videos, metrics/reviews and related modification logs, also while learning runs. Follow AGENTS.md for the `artifacts/training/<run-name>/stage_<S>/model_<N>/` layout, `publication.json`, hashes and Korean header/blank line/body commits; check the branch before each Git change, stage only related files and keep unrelated dirty work. Publish the completed pt first with `pending`, then the full videos and reviews; preserve failures; verify hashes and the remote SHA; keep failed uploads for retries without abandoning learning; avoid duplicate records.

## User-only stop and automatic recovery

Only the human may stop learning. Failures, no progress, pending/uncertain review, missing visual approval, retry count or publication failure lead to correction and restart, never abandonment or waiting for resume authorization. There is no remediation count ceiling. An actual user stop, GUI save-stop or Ctrl+C is honored until explicitly resumed; only then pass `--resume-user-stop`. Historical automatic stops are not human stops. Errors and crashes become recovery requests; if an external condition prevents startup, preserve the request, retry next heartbeat and report the actual state honestly.

## Start

- Check live Python delivery/training processes and the actual `runs/delivery/gpu.lock` acquisition before starting a GPU job. A stale lock file alone is not an active job.
- Use only `vendor/IsaacLab/.venv/Scripts/python.exe`. A reviewed official unloaded gait can initialize the new 49-input policy; old 48-input delivery checkpoints cannot resume the new belly-docking contract.
- A live current-schema run: show its path and stage-local count and return. A run waiting for review or repair: do the Heartbeat decision. Otherwise start a fresh GUI run from the reviewed teacher at stage 1 (an explicit requested run takes precedence; preserve all prior runs, including failures and human-stopped runs).
- A non-human stopped/error/maintenance run is corrected and restarted with its saved count. Use a fresh run only when none exists or the user explicitly requests one; never reset a count to hide failures. Explicit stage-1 startup uses `--stage 1` and a fresh run.
- Start through the launcher's `-Mode Detach` as above, verify startup (state, first update, native frame), record the planned work and startup evidence in run logs/JSON and return. Do not block for a boundary.
- Configure or update the existing `loadshift-q` heartbeat with the automation tool, keeping its interval/notification preferences, and make its prompt dispatch `scripts/gui_learning.ps1 -Mode Heartbeat`. Do not create a duplicate automation or write its TOML manually. Notify only actionable changes, failures, completion or needed user input.

## Frozen configuration and resource selection

`configs/gui_learning.json` is the fixed profile: 8192 independent training worlds, 32 transitions per world, 4 epochs, 4 minibatches, fixed LR .0001, clip .1, entropy .001, 8 CPU threads, nconmax 64/njmax 256. One world is visible; evidence uses one world. Do not retune these values, change parallelism or pass a different LR in a heartbeat. Checkpoint/manifest profile hashes detect drift.

Resource selection is measured, not assumed. Existing flat stage-1 data for 8192: about 4.45 GB total NVIDIA VRAM (root's `nvidia-smi` observation) and about 40.9k transitions/s over 500 updates, while Torch reserved only 756 MiB; Warp buffers, CUDA context and GL are separate, so never infer total VRAM from Torch. One point shows no optimum. The user authorized measurement and a safe recommendation: `scripts/resource_probe.py` (`--plan`, default run, `--self-test`) compares 8192 and 12288 with the same profile and code through the existing `train --gui --smoke-updates --num-envs` path and reports NVIDIA total VRAM peak next to Torch, RAM, GPU temperature, GUI responsiveness and update timing. Its recommendation is advisory; root selects. Do not change `configs/gui_learning.json` until real measurements justify it and root selects; every other hyperparameter stays fixed. The probe needs an idle, exclusive GPU before it starts and between probes (no foreign compute process, low utilization and VRAM baseline), never stops a foreign job, ends the sequence on a human stop, a foreign compute PID (non-comparable), a failed gate or profile/code/asset drift while keeping the partial report and samples, and recommends nothing in those cases. It hashes the profile, the workflow code, `build_asset.py`, `terrain_lookup.py` and the generated asset (a missing asset is reported as missing; only the first probe may build it). Smokes do not write the production pointer; the helper restores only a pointer it owns and preserves any newer one. The recommendation stays pending root's real final measurement, and it never restarts production.

Scope ceiling: a flat benchmark is a flat ceiling only. Rough training now waits until all worlds are terminal before it rebuilds a fresh batch map (finished worlds are absorbing; a healthy ongoing mission is not truncated because another world fell). The global geometry build cost and memory ceiling remain unmeasured, and indexed ground queries (`terrain_lookup.surface_heights`) replace the per-world scan over all faces. Do not claim rough throughput, VRAM or an all-nine-stage maximum from flat numbers (UNVERIFIED until measured on an unlocked rough stage). Flat resets use native parallel state resets with independent cargo and docking states. Training-only 25% near-goal samples teach docking; evidence still requires the full 2m mission. Docking rewards pay potential changes toward folded legs and actual belly height, not an endless stationary folded-pose bonus. An official-gait action penalty applies before lowering. No scripted joint actions or pose writes establish success. Keep imported visual shapes on shared-viewer rebinding and remove obsolete environment UI callbacks.

Physics and control changes of 2026-10-01 are code/asset edits until a production run trains with them (then, and only then, an applied-change Trainlog entry by root): shared `BRAKE_RADIUS` .15 -> .075 m for phase entry and the stop command (the stage-dependent speed_for_level command runs down to that radius); height potential referenced to the actual ground (marker +.02 flat, +.04 rough; peak at level pad contact, base height .115 m instead of .135 flat / .155 rough; `set_goal_ground_height`); `cargo_motion` on the corrected relative velocity (omega x offset); tray floor/walls friction 1.0 -> .08 like the cargo (asset v3 with glass display/mounts, physical material audited at env build). The 49-input layout and Adam shapes, the success circle .25 m and every physical stop/fold/contact/hold criterion are unchanged.

## Implemented scope

The runtime has **nine stages of static terrain** (level 0..8) and privileged simulator velocity; higher static tiers increase route severity and a level landing patch makes belly docking feasible. **Deferred, not implemented:** dynamic obstacles and disasters, high-difficulty perception, the Proposed sensor-history estimator and statistical final certification. Do not unlock them or claim them from a short evidence run.

## 2026-10-01 GUI·속도·경로 기준

- GUI 끊김을 줄이기 위해 GPU 배치 학습은 headless로 실행하고 CPU 1환경에서 현재 정책의 실시간 미리보기를 표시한다. 화면에는 학습 count와 표시 정책 count를 구분한다. GUI 미리보기는 500/10000 정식 심사 영상이 아니다.
- GUI close/save-stop은 사용자의 중단 요청으로 주 학습에 전달한다. 주 실행의 정상 종료·repair·승급은 미리보기를 정리하며 새 stop을 만들지 않는다. GPU 학습 작업은 하나만 유지한다.
- 전체 2m 접근·지지 정지 완료는 `8 + 1.5 × (단계-1)`초 이내여야 한다. 접근 명령은 `0.55 / (1 + 0.08 × (단계-1))` m/s다. 첫 접근 완료 시간과 `speed_verified`를 영상·시계열과 함께 확인한다. 다리 굽힘·실제 배 접촉·화물 보존 1초 기준은 유지한다.
- 실제 run의 `artifact-paths.json`과 `docs/ARTIFACT_PATHS.md`를 기준으로 산출물을 찾는다. GUI 정책은 비경계 미리보기이며 동결 model_N으로 이름을 바꾸거나 승급에 사용하지 않는다. formal evidence의 speed fields가 없으면 통과 처리하지 않는다.
- 검사는 변경 경로의 최소 검사만 수행한다. 통과한 전체 검사·resource 모의 검사·mutation sweeps를 반복하지 않는다. 실제 적용한 변경만 Trainlog에 남긴다.

- 사용자 지시(2026-10-01): 별도 검토 에이전트를 호출하지 않는다. 총괄이 변경 연결부와 실제 GUI를 한 번 확인한다. 필요한 오류 수정 외에 반복 평가·검토·검증 루프를 늘리지 않는다. 500/10000 산출물의 외부 하트비트 판정은 총괄이 직접 수행한다.

- 2026-10-01 미리보기 정정: 20ms 표시 물리에서 NaN이 실제로 발생했다. 현재 CPU 미리보기는 학습과 같은5ms/4substeps이며 비유한 관측·위치는 새 세계로 복구한다. 이전25.87FPS 측정은 안정성 보장이 아니다.

## 실제 학습 GUI 정정 (2026-10-01, 최우선)

`--gui`는 실제 GPU 배치의 선택된 env(기본0)를 native renderer로 표시한다. CPU 물리/정책 재생은 비활성화했으며 `live_viewer.py`를 실행하지 않는다. 물리5ms/control20ms와고정8192PPO설정은유지한다. 화면에actual env번호/전체환경수/단계/완료PPO/rollout step/PPO최적화/경계영상생성을표시한다. 최적화중물리가정지해도현재GPUstate를렌더링하며정지이유를표시한다. 경계영상구간은frozen증거생성임을표시하고rollout으로오인시키지않는다.

실제연결확인은run/viewer-status.json의kind=actual-gpu-learning-env, GPU학습PID와동일PID, same_training_state=true, separate_physics=false, policy_replay=false, selected env sample과native frame을한번확인한다. CPU표시와25.87FPS이전기록은현재GUI의근거가아니다. GUI수정은repair저장후실제완료수/최신가중치/optimizer/단계/seed/episode/질량계보를유지한continue --gui로재개한다. 사용자가수정후재개를명시했으면승인을다시묻지않는다.


## 사용자 정정: 지면 근접 성공과 이번 즉시 심사 (2026-10-01)

배의 실제 접촉은 필수가 아니다. `belly-near-ground-v2` 계약은 실제 배 패드 바닥 중앙의 위치·자세에서 계산한 `belly_clearance_m`이 지면 10cm 이내이고 원 안이며 1초 안정 유지되면 성공이다. 관측된 가벼운 접촉도 허용하지만 억지로 누르지 않는다. 보상 높이 목표는 간격8cm다. 이전 접촉 규칙보다 이 사용자 정정이 우선한다. 과거 영상에 새 근접 필드를 추정해 붙여 승급시키지 않는다.

이번 사용자는 수정 직후 772 저장 정책으로 이전 모든 단계 두 순회 승급 심사를 명시적으로 요청했다. `evaluate --scope full-sweep --manual-promotion-exam`으로 별도의 `manual-exam_772/freeze.json`과 READY 증거를 만들며 interrupt_772.pt를 경계pt로 이름 바꾸지 않는다. 모두 통과한 경우에만 `promote --manual-promotion-exam` 뒤 기존 resume 핸드오프로 2단계 카운터0을 시작한다. 실패·불확실이면 772부터 같은1단계를 continue한다. 평소 외부 하트비트는 여전히10000 정식 full-sweep만 승급에 쓴다. 이 예외를 다음500/진단으로 확대하지 않는다. 심사GPU가 실행 중이면 별도 학습을 시작하지 않는다.


## 사진 검토에 따른 10cm 정정 (2026-10-01)

사용자가 사진을 다시 확인하고 적절한 낮은 자세면 허용 간격을10cm로 변경하도록 요청했다. 총괄은 기존9.5cm 사진과 발4개지지·낮은속도·다리굽힘을 확인했다. 현재 계약v2는 허용간격10cm/보상목표8cm다. 과거3cm계약의 판정은 유지한다. 이번 변경 뒤 manual-exam_852는 새 저장정책·새시드 두 순회 심사이며, 통과시 promote/resume하고 실패시852부터같은1단계continue한다. 이전772심사를 다시 실행하지 않는다. 평소10000주기는유지한다.


## 정체 보고 이후 명령 교정·하트비트 검토 (2026-10-01)

1000 두 미션은0/2 실패였다. 총괄이 실제 명령 경로에서 가까운 목표에도.55m/s를 유지하는 문제, 뒤쪽 목표에 후진/회전을 동시에 요구하는 문제, lower에서 목표방향 관측을 지우는 문제를 재현했다. 제동부근 감속·먼 뒤쪽목표 선회우선(회전상한1.2rad/s)·lower의 최대.04m/s 위치보정으로 수정하고1001의 최신정책으로이어학습했다. 이는 속도명령/관측단서의 교정이며 관절/자세 강제쓰기나 PPO/물리 변경이 아니다. 기본명령.55/(1+.08*level)는 최대속도이며 제동·선회에서는더낮다.

하트비트는 같은평가SHA·같은계약으로검토가끝난증거를반복평가하지않는다. 새500/10000 증거와미게시분을먼저확인하고, 사용자의GUI정체/퇴행보고나state의correction_needed가있으면새실제학습의명령·전체미션이력을확인한다. mission_distance=.1의25%근거리연습을정식2m접근 성공이나전체주행건전성근거로쓰지않는다. 새terminal시계열의mission_distance로전체미션을구분하며, 최근전체10회중8회이상 초기거리의80%를남기고실패하면정체경고다. 경고만으로성공/승급/중단을만들지않고영상/시계열과명령경로로원인을확인해repair/correct후재시작한다. 공식보행정책으로교정할때실제카운터·새정책기원·롤백량·seed/episode/질량/단계를정확히보존한다. 이전772/852수동심사는완료됐으므로재실행하지않는다.


## 총괄은 판정 전용이 아니라 주도적 교정자

사용자의 최신 정정: 결과0/2·maintain 보고만 반복하지 않는다. 반복/치명적인 문제는 코드 결함이 없어도 보상·학습전략·관측/제어·정책의 교정 대상이다. 문제→원인 근거→실제 변경→첫 update/nativeframe 확인→다음 새 증거의 효과 확인을 한 번의 제한된 작업으로 수행한다. 별도 검토 에이전트/승인 대기를 늘리지 않는다. 단순 실패 한 번에 무작정 설정을 바꾸지 않되, 반복 정체/낙상/퇴행은 적극 개입한다.

2000 증거의 낙상·정체 이후 실제 reward/config CPU 경로에서 idle 추종+시간 부분합이 뒤쪽목표 +.5016/s, 근거리연습 +.9936/s임을 재현했다. 접근 시간 비용.5→2/s로 조정해 각각−.9984/−.5064/s로 바꾸고 gait_anchor.5→2로 공식보행 가이드를 강화했다. 2308 저장 후 공식 ANYmal C gait로correct해 실제카운터2308은보존하되 초기custom정책복원수0/lost_policy_updates2308을명시했다. 이후 새정책의 실제학습 update는별도로구분한다. PPO프로필/5ms/49입력/10cm성공계약은유지한다. 이는 전체실측보상이양수라는주장이아니라 추종+시간부분합의부정합 재현이다. 다음2500에서 전체2m보행·낙상·정지·낮춤을 검토하고 반복 문제면 다시 교정한다.


## 도착 후 낮추기 학습 교정 (2026-10-02)

2500 정식2m 두 영상은lower에 진입했지만 배 간격36.6/41.1cm로 서 있었다. 2308 공식보행 전체정책 교체로 기존 굽힘을 잃었다. 실제2748 저장 후 별도0m GPU진단 두 번에서 실제굽힘을 확인한 학습정책772를correct로 재사용했다. 실제단계 카운터2748·seed/episode/질량은보존하며 정책복원772/lost_policy_updates1976을명시한다. 과거772run/수동심사요청을되살리지않는다.

평지25% 연습 초기거리.1m→0m로 도착상태낮추기를 직접 학습한다. 75%와 정식500/10000은전체2m다. GUI는0m낮추기연습과전체미션거리를구분한다. 진단3.37/4.30cm·1초유지는낮추기능력근거이며 전체2m성공/승급이아니다. 다음새3000증거에서2m접근·정지·실제관절굽힘·배높이·1초유지를확인한다. 공식보행전체정책으로반복리셋해검증된굽힘까지지우지않는다.
