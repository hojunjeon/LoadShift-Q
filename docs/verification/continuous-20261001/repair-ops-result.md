# Repair ops result: probe exclusivity/drift/pointer, promotion and physics docs, launcher prompt

Written 2026-10-01 about 11:20 KST on branch `codex/belly-docking-curriculum` by the operations worker (claude-sonnet-5-5, effort max). The first CLI was cut off by the calling session during the AGENTS.md context update; this report is from the resumed run, which re-read the disk, found every earlier patch in place and finished the rest.

Hard limits kept: no Git operation, no worktree, no delegation, no GPU, **not even a passive `nvidia-smi` call** (the probe self-test uses a fake GPU), no production learning, state or pointer, no automation touch (`automation.toml` unread-only, heartbeat stays PAUSED), `configs/gui_learning.json` and `imgui.ini` untouched, no devlog or Trainlog entry (root's). Files outside my ownership were read only.

Evidence levels: **CPU-fake** (self-test with fake children and a fake GPU), **parse/DryRun** (launcher), **grep** (docs hygiene), **UNVERIFIED** (not run).

## 1. Opus review items: what is mine and what is done

| Item | Owner | State |
|---|---|---|
| B1 promotion route (docs), M2 final stage, M3 command sequences | docs/skill (me) | done: AGENTS.md, SKILL.md, BELLY doc (new paragraphs, CLI block, heartbeat bullets), README, IMPLEMENTATION_STATUS, DELIVERY table rows, CURRICULUM, launcher controller prompt |
| B1 unlock timing, handoff consumed, non-live descendant delivery | core | documented as the agreed contract; **not yet visible in code at 11:14** (section 6) |
| B2 stop on exited run / `train --checkpoint`, B3 crash recovery, B4 missed evidence, B5 framebuffer | core | documented as contract; B3 rollback record and B5 pin are visible on disk, the rest see section 6 |
| H1 smoke writes production pointer | core (skip) + me (defense) | core skips pointer writes for smokes (visible at `delivery_workflow.py` `not self.schedule.smoke`); probe side done |
| H2 probe exclusivity, hashes | me | done (section 2) |
| M1, M4, M5 | core | not mine |
| L1 reward, L2 rough wording, L3 friction note | physics/docs | documented (section 4): corrected relative velocity, synchronized rough fallback with unmeasured ceilings, tray friction .08 |

## 2. `scripts/resource_probe.py` (rewritten, runtime)

- **Exclusive GPU gate**, at preflight and again between probes (after the cooldown, polled up to `--gate-wait-seconds`): no foreign compute process (`nvidia-smi --query-compute-apps`), median utilization at most `--max-idle-util-pct` (25), VRAM already in use at most `--max-baseline-vram-mib` (1536). A failed or unparsable query counts as not proven exclusive. The tool never stops a foreign process; it only reads.
- **One project GPU job**: refuses beside a `delivery_workflow.py` or another `resource_probe.py` python process, a held `controller.lock`, a live `active-run.json` PID or a held `gpu.lock`. It holds `gpu.lock` itself through preflight and every gap and releases it only around each probe launch, so no controller can start a job in the cooldown.
- **Foreign compute PID in any sample** (checked every sample, own process tree excluded): that probe is `non_comparable`, gets a cooperative stop, the sequence ends (`non_comparable`), nothing is recommended, the foreign process is left running (the test proves it stays alive).
- **Human stop of a probe** (GUI save-stop or closed window recorded as `user_stopped` while the tool sent no stop, an operator Ctrl+C, or a stop file): `human_stopped`, the next candidate is not launched, no recommendation. The tool's own safety stops (timeout, VRAM, temperature, RAM, foreign PID) are not mistaken for human stops.
- **Hashes**: profile, `delivery_workflow.py`, `delivery.py`, `docking.py`, `training_gate.py`, `build_asset.py`, `terrain_lookup.py` and the generated asset `assets/generated/anymal_c_box.usda`. The asset is truthful: recorded as `initial: missing|present`, only the first probe may change it (`setup()` builds a missing or stale asset), later probes must equal the hash seen after probe 1. A missing code file is a preflight problem.
- **Drift never loses data**: checked before launching each probe and after each probe; the sequence ends as `invalid_drift`, the partial report, every sample and the reason stay on disk, the drifted probe is `non_comparable`, no recommendation, exit code non-zero. The old behavior (`SystemExit` that dropped all NVIDIA samples) is gone; the report and samples are also rewritten after every probe, and an unexpected exception ends as `error` with the finished probes preserved.
- **Pointer (H1)**: the helper no longer restores unconditionally. It writes nothing when the pointer is unchanged, restores the previous bytes only when the pointer points into this probe's own output folder, and preserves any newer foreign or production pointer (`unchanged`, `restored-probe-pointer`, `preserved-foreign-pointer`, `pointer-missing-left-alone`).
- Report `status`: `complete`, `refused`, `gate_failed`, `human_stopped`, `invalid_drift`, `non_comparable`, `probe_failed` (baseline unclean), `error`; exit codes 0, 2, 5, 130, 3, 4, 6, 1. `recommend()` returns no recommendation for any status other than `complete`, any non-comparable probe, any human stop or fewer than two probes. An unclean last candidate is still rejected normally, so a candidate that runs out of memory yields "keep the baseline".

**Check run once, CPU only**: `vendor/IsaacLab/.venv/Scripts/python.exe scripts/resource_probe.py --self-test` -> **35/35 passed** in 55 s. The self-test replaces `nvidia()` with a fake GPU (no `nvidia-smi`, no GPU). The fake child has a runaway guard (more than 200 updates exits), every probe has a 1 min timeout and the whole self-test a 420 s deadline (per the bounded-harness lesson). It covers: normal two-probe sequence with a truly missing asset built by probe 1, own-process exclusion, pointer untouched (bytes and mtime), GUI responding and blocked, timeout abort, human stop with 2000 never launched, operator Ctrl+C, foreign PID at preflight / mid-probe / between probes (the foreign stand-in process survives all three), busy VRAM and busy utilization refusals, held `gpu.lock`, code drift (names `terrain_lookup.py`, partial report and samples preserved, exit code non-zero), asset drift on probe 2, own pointer restored, foreign pointer preserved, injected error with probe 1 preserved, and the `recommend()` cases (faster safe candidate, VRAM, GUI, gain, failed baseline, non-comparable, human stop, non-complete status). No leftover processes or temp directories afterwards.

Not run: `--plan` or a real probe (both call `nvidia-smi`, which I did not do). No real GPU number exists.

## 3. `scripts/gui_learning.ps1`

Only the controller prompt text (`$Instruction`) changed: reviewing live evidence never stops the pipeline (concrete defects go as a `repair --run <run>` handoff), canonical `<run>/model_<N>/current-stage|full-sweep` paths with `verify`, the promotion handoff (`awaiting_stage_change` is not an error; `resume --gui --run <resume_run>` through `-Mode Detach`; check the handoff is consumed; never twice), stage 9 completion with decision maintain, and the crash-rollback rule. Lifecycle code was not touched, so the 24 fake-process checks were **not** repeated. Checks: PowerShell parser clean, `-Mode DryRun` prints model, stdio and grace as before, source stays ASCII.

## 4. Docs and skill

Files: `AGENTS.md`, `.agents/skills/loadshift-gui-learning/SKILL.md`, `docs/BELLY_DOCKING_WORKFLOW.md`, `README.md`, `docs/IMPLEMENTATION_STATUS.md`, `docs/CURRICULUM_DESIGN.md`, `docs/DELIVERY_WORKFLOW.md`, `docs/CHECKPOINT_WORKFLOW.md` (`DESIGN.md` and `agents/openai.yaml` got no further edit this round; both already carry their earlier-round changes). Line endings preserved per file (README and IMPLEMENTATION_STATUS CRLF, the rest LF).

Exact agreed handoff (also in AGENTS.md, SKILL.md step 4, BELLY doc, launcher prompt):

```text
verify  --run <run>/model_<N>/full-sweep          # read-only: READY.json, frozen pt
(write visual-review.json after watching every mission)
review  --run <run>/model_<N>/full-sweep          # gate; passed true only for a complete reviewed 10000 sweep
promote --run <run>/model_<N>/full-sweep          # stage < 9; prints resume_run
   live pipeline: next update boundary -> saves newest checkpoint -> stage-handoff.json -> state awaiting_stage_change (not an error)
resume --gui --run <resume_run>                    # start through gui_learning.ps1 -Mode Detach; never continue/correct/train on that run
   check: new stage-* run at stage-local count 0, lineage carried, handoff records the consuming child; a second resume of the same handoff is refused
```

Current-stage evidence (500): `verify` then `review --run <run>/model_<N>/current-stage`; its `passed` stays null and `promote` refuses it. Concrete defect: `repair --run <run>` (saves at the next update boundary, `awaiting_correction`), fix, restart with `continue`/`correct` through Detach. Final stage 9: a passing 10000 sweep is reported as curriculum completion with decision maintain; never `promote`, never stop.

Other content added: crash recovery keeps the actual known stage-local count and records an older durable policy as a `rollback` (lost updates, restored-policy count versus actual count), never presented as current weights; restarts regenerate missing or failed scopes of earlier same-stage boundaries; a stop recorded in the source run is a human stop; `train --checkpoint` is official-teacher only; incomplete or resized recordings never get `READY.json`. New BELLY section "물리·제어 수정 (2026-10-01, production 미적용)": brake radius `.15 -> .075 m` (shared `BRAKE_RADIUS`, phase entry and `_command`; the unchanged .35 m/s approach runs down to it), height potential referenced to the real ground (base height .115 m = `PAD_BOTTOM`, was .135 flat / .155 rough; marker +.02 / +.04), `cargo_motion` on the corrected relative velocity, tray friction 1.0 -> .08 (asset v2), 49-input layout and Adam shapes unchanged, success circle .25 m and every physical stop/fold/contact/hold criterion unchanged, Trainlog only when a production run actually trains with it, effect UNVERIFIED. The near-goal training start (.1 m) is now .025 m outside the stop radius (noted). Rough: synchronized fallback (finished worlds absorbing, one fresh batch map after all are terminal, no truncation of healthy missions, events paid once, GUI world follows a live world); global geometry build cost and memory remain unmeasured; `terrain_lookup.surface_heights` replaces the per-goal scan (terrain worker: bit-identical to the old function, 36 CPU cases; one synthetic 8192-goal batch 1.75 s against about 36 min extrapolated; no real-terrain claim). Resource capacity is flat stage 1 only, recommendation pending root's final measurement, fixed 8192 profile unchanged, no all-nine-stage maximum claimed. Stale statements removed: "explicit timeout truncation" (BELLY, CURRICULUM, SKILL), the old `evaluate/review/promote --run my-evaluation` sequence, "15cm" stop entry.

Hygiene checks: `git diff --check` on all owned files shows no whitespace error (only the existing LF/CRLF notices), no em dash added (the one in `CHECKPOINT_WORKFLOW.md` is a pre-existing heading in HEAD), stale-phrase grep clean, `resource_probe.py` compiles.

## 5. Native API update (heartbeat prompt) for root

Apply through the native automation API only. Keep `status = PAUSED`, `rrule = FREQ=MINUTELY;INTERVAL=30`, `target_thread_id` unchanged; do not edit `automation.toml` by hand. Suggested name: `LoadShift-Q 500·10000 증거 판정·교정 재시작`. This text replaces the one in `operations-result.md` section 7.

```text
C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q의 AGENTS.md, .agents/skills/loadshift-gui-learning/SKILL.md, docs/BELLY_DOCKING_WORKFLOW.md를 따르고 powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Heartbeat로 실질 작업을 전달한다. 실행기는 gpt-6.1-sol/high/service_tier=default를 사용한다. 이미 ControllerLauncher면 -Mode Start/Heartbeat를 다시 실행하지 않는다. 한 컨트롤러/한 GPU 작업만 사용하고 턴이 끝나지 않은 컨트롤러는 회수하거나 중복 실행하지 않는다. GPU 작업(train/continue/correct/resume/evaluate)은 항상 런처의 -Mode Detach로 시작하고(파이프 상속 없음) 시작과 첫 업데이트/네이티브 frame을 제한 시간 안에 확인한 뒤 반환한다. 계속 지켜보거나 500/10000 경계까지 기다리지 않는다. 학습 파이프라인은 지속 실행되며 경계에서 끝나거나 하트비트를 기다리지 않는다. 완료 PPO 업데이트는 단계별(stage-local)로만 센다(전체 누적 카운터 없음). 파이프라인은 단계별 500의 배수마다 동결 pt와 현재 단계 새 시드 전체 2m 미션 2개의 완전한 영상/시계열/수치를, 10000의 배수마다 추가로 같은 pt의 단계 1..현재 두 번 평가 증거를 만들고 판정과 승급은 하지 않는다. 판정은 하트비트가 한다. 가장 최근 완료된 500 증거는 현재 단계의 유지 또는 교정에만, 가장 최근 완료된 10000 증거만 유지/교정/승급에 쓴다. evidence-index.json과 active-run.json의 latest_complete를 참고하되 정식 경로 <run>/model_<N>/current-stage 또는 full-sweep에 verify로 READY.json 해시를 직접 확인하고 완전한 증거만 읽으며 아직 쓰는 중인 영상/pt는 읽거나 복사하지 않는다. 더 새로운 경계가 쓰는 중이면 기다리지 말고 이전 완료본으로 판단한다. 증거 검토는 학습을 멈추지 않는다. 구체적 결함이 있을 때만 repair --run <run> 핸드오프를 보내고(다음 업데이트 경계에서 저장, awaiting_correction), 수정과 영향 검사 뒤 continue/correct를 Detach로 실행해 같은 단계에서 재시작한다. 결함이 없으면 아무것도 보내지 않는다. 승급은 10000 증거(<run>/model_<N>/full-sweep)에서 단계 1..현재 두 순회 전 미션의 영상과 수치가 모두 통과하고 단계가 9 미만일 때만 review 후 promote 한 번이다. 파이프라인이 요청을 받아 awaiting_stage_change로 끝나는 것은 오류가 아니다. 그 run에는 continue/correct/train을 쓰지 말고 promote가 출력한 resume_run에 resume --gui --run <resume_run>을 Detach로 실행한다(사용자 stop이 남아 있으면 명시적 재개 뒤에만 --resume-user-stop). 시작 뒤 새 단계 run의 단계별 카운터 0, 계보 보존, 핸드오프 소비 기록을 확인하고 같은 핸드오프를 두 번 resume하지 않는다. 다음 단계 해금(curriculum-state.json)은 유효한 핸드오프/resume 시점에 기록되므로 promote 직후에 없어도 정상이다. 단계 9의 10000 증거가 통과하면 교육과정 완료로 보고하고 유지하며 promote도 stop도 하지 않는다. 실패/불확실/보류는 같은 단계에서 계속 학습한다. 성공 기준은 불변이다: 목표 원(반경 .25m) 안에서 발 3개 이상 지지로 .5초 정지, 다리 굽힘, 원 안의 실제 부드러운 배 패드 지면 접촉, 화물 보존 1초 안정 유지. 영상은 전체 시간대를 확인하고 표본검사와 연속 재생을 구분하며 수치나 대표 프레임만으로 성공을 만들지 않는다. 학습용 25% 목표 근거리 연습은 성공 증거가 아니다. configs/gui_learning.json은 고정이다: 8192 training environments, rollout32, epochs4, minibatches4, LR .0001 fixed, clip .1, entropy .001, CPU threads8, nconmax64/njmax256. 하트비트는 환경 수나 하이퍼파라미터를 바꾸지 않는다. 자원 측정(scripts/resource_probe.py)은 root가 하며 GPU가 유휴/독점이 아니거나 외부 compute 프로세스가 있으면 측정하지 않고, 추천은 root의 실제 최종 측정 전까지 보류다. resource-probe-*는 교정/재시작 대상이 아니다. active-run.json의 최신 실제 학습 run만 따르고 consumed 요청이나 취소된 복구를 되살리지 않는다. 새 작업도 같은 단계의 실제 단계별 완료 수/seed/episode/질량/원본 해시 계보를 보존한다. 비정상 종료 복구는 state.json의 마지막 durable 체크포인트와 그 업데이트 수를 쓰되 실제로 알려진 완료 수를 유지하고, 더 오래된 정책은 child의 rollback 기록(잃은 업데이트 수, 복원 정책 수)으로 남기며 오래된 가중치를 현재 가중치처럼 쓰지 않는다. 재시작은 같은 단계의 증거가 없거나 실패한 이전 경계도 다시 만든다. 오직 사용자만 학습을 중단할 수 있다. 에이전트는 stop을 발행하지 않는다. 반복 낙상/정체/불확실/심사 실패/게시 오류/교정 횟수로 포기하거나 승인 대기하지 말고 문제 수정 후 같은 단계 GUI로 재시작한다. 코드/물리/자산 교체는 repair handoff로 저장한 뒤 GPU 종료 후에만 변경한다. 실제 user_stopped/GUI save-stop/사용자 stop/Ctrl+C는 명시적 재개 지시 전까지 존중한다. 정책이 퇴행하면 공식 보행 또는 검증된 정상 정책으로 correct하고, 도착 미학습이면 continue 또는 보상/제어 문제를 수정한다. 2026-10-01의 정지 반경(.15에서 .075m)/지면 기준 높이 잠재값/보정된 상대 속도 보상/트레이 마찰(1.0에서 .08) 수정은 production run이 실제로 그 코드로 학습할 때에만 Trainlog에 기록한다. 완료된 모든 500 경계(와 10000 경계)의 동결 pt와 성공/실패 증거의 mp4/시계열/수치/리뷰를 학습이 도는 중에도 artifacts/training/<run-name>/stage_<S>/model_<N>/에 원본 해시/크기/상대경로 publication.json과 함께 보관한다. pt가 완성됐으면 증거 pending을 명시해 먼저 게시하고 영상 완성 후 추가 게시하며 실패도 보존한다. 한글 헤더/빈줄/바디 커밋, 매 Git 변경 직전 현재 브랜치 확인, 관련 파일만 stage, 푸시 후 원격 SHA 일치를 확인한다. 게시 실패는 보존/재시도하고 학습 재시작도 수행한다. Trainlog는 실제 적용한 정책/설정/보상/관측/제어/물리/자산 수정(이전/이후 값, 이유, 적용 run과 단계별 count, 검증)만 docs/trainlog에 기록하고 시작/진행/증거/심사/게시 항목은 만들지 않는다. 코드 구현 수정은 AGENTS.md의 devlog 규칙을 따른다. 중복 기록/게시, unrelated 변경, worktree, 다른 채팅 메시지, 추가 위임은 하지 않는다. 변경이나 조치가 없으면 조용히 대기하고 실제 교정/재시작/완료/복구 장애/필요한 사용자 결정만 알린다.
```

Prompt statements that depend on core's still-pending runtime (section 6): the unlock-at-handoff sentence, the consumed-handoff check, `evaluate`/stop/regeneration behaviors. If core lands differently, adjust those sentences before applying.

## 6. Core dependency snapshot (11:14, not polled, core is still finishing)

`scripts/delivery_workflow.py` last written 11:05, `training_gate.py` 11:01. Visible on disk: `stage-handoff.json`/`awaiting_stage_change`, `promote` printing `resume_run`, `consumed_by` helpers (`handoff_consumer`, `mark_consumed` exist in `training_gate.py` and are imported), the durable-checkpoint `rollback` record (`actual_count`, `restored_policy_count`, `lost_policy_updates`, kinds `crash-rollback`/`bootstrap-rollback`), smokes skipping the production pointer, the 1280x720 framebuffer pin, `terrain_lookup` use in `place_goals`, `set_goal_ground_height` wiring, `defer_rough_reset`, `locked_stage_smoke`.

**Not visible yet** (the docs state them as the agreed contract; root should grep after core reports, and fix the doc sentence if core chooses otherwise):

1. Unlock written at valid handoff/`resume` instead of in `promote` (`delivery_workflow.py` still writes `curriculum-state.json` inside `promote`, around line 1247).
2. `promote` delivering to the newest same-stage descendant even when not live (`live_descendant` still requires status `training`/`starting`).
3. `resume` calling `handoff_consumer`/`mark_consumed` (imported, not yet used), i.e. the consumed record and the refused second resume.
4. Standalone `evaluate --checkpoint <frozen pt>` writing the canonical `<pt dir>/model_<N>/<scope>` (still `args.run/<scope>`).
5. `train --checkpoint` limited to the official teacher, and `checkpoint_workflow.py` no longer forwarding `--checkpoint` (still forwarded).
6. A stop recorded in the source run honored by `continue`/`correct`/`resume`, and `stop` on an exited run stamping `user_stopped`.
7. Regeneration of missing evidence scopes of earlier same-stage boundaries from the source and its ancestors on every start.

Also for core: the physics worker reports two tests in `tests/test_training_gate.py` (lines about 303 and 340) use `distance=.1` as the supported-stop precondition, which is now outside the .075 m brake radius; use a distance inside it (for example `.05`).

## 7. Remaining limitations and UNVERIFIED

- No real GPU result exists for the probe or for any of the physics/control changes; the probe's real `nvidia-smi` path (compute-app listing format, WDDM `[N/A]` memory) is exercised only through fakes that use the same line format. Under WDDM the compute-app list may name processes that are harmless to the measurement; the gate refuses them by design and the operator clears them (the tool never does).
- Gate thresholds (25 percent utilization, 1536 MiB baseline, 83 C, 85 percent VRAM, 5 percent gain) are my defaults, not measured values.
- The heartbeat prompt is written, not applied; the automation is untouched and PAUSED.
- Doc sentences tied to the pending core items in section 6; the physics statements follow `repair-physics-result.md` and are unmeasured on the GPU.
- Launcher: real controller-turn behavior and `-Mode Detach` job survival under the Codex desktop job remain as listed in `operations-result.md` section 9.
- Scratch `docs_patch_*.py` helpers were removed from `experiments/`; the reproduction scripts from the first round stay there.
