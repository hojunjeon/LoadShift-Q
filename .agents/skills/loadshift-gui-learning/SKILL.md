---
name: loadshift-gui-learning
description: Run LoadShift-Q actual GPU GUI learning continuously; review every500-update all-stage twice evidence, proactively repair repeated failures and promote only after full video/metric checks. Only the user may stop.
---

# LoadShift-Q GUI learning

Use C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q. Read AGENTS.md, docs/legacy/BELLY_DOCKING_WORKFLOW.md and docs/ARTIFACT_PATHS.md. These are the current contract; docs/legacy/DELIVERY_WORKFLOW.md and old logs are historical. Install the tracked skill with scripts/gui_learning.ps1 -Mode Install.

## Controller and start

External Start/READY events run scripts/gui_learning.ps1 -Mode Start/Artifact, which selects gpt-6.1-sol/high/service_tier=default. Verify controller-state.json settings. Inside ControllerLauncher, work directly and never recurse. One controller and one GPU job. A live controller turn is never duplicated/reclaimed for silence. The launcher releases its lock after turn.completed/failed and a bounded exit grace; don't kill completed descendants.

After an explicit human resume of a user-stopped run, pass `-Mode Start -Run <logicalrun> -ResumeUserStop`. This conveys authorization to the controller for that run's `continue --gui --resume-user-stop`; the switch is rejected in Artifact mode. It is not automatic authorization for another run.

Start every GPU train/continue/correct/resume/evaluate through -Mode Detach with stdout/stderr in logs/learning/<session_id>/launches/<yyyymmdd-hhmmss>-<label>/ (the execution id does not exist yet). No Start-Process/Start-Job inherited pipes. Console hidden, nativeGUI visible. Verify first completed update and actual same-PID native frame, then return. Never watch to a boundary. Controller prompt/stdout/stderr live in logs/controllers/; controller-state.json and controller.lock stay in runs/delivery/.

## Pipeline

Stage-local completed PPO counts only; new stage0. The pipeline stays running independently of heartbeat and never judges/promotes. Every500 exact frozen model_N.pt generates ONE full-sweep:1..current twice, fresh seed/map/cargo per full5..8m mission. The current stage's two missions are already in this sweep; no duplicate evaluation. No10000 waiting. At stage1 this means two videos, not four.

Evidence: runs/delivery/<session_id>/stage_S/model_N/{model_N.pt,freeze.json,full-sweep/}. The sweep contains evaluation.json, READY.json and trial-i/{mission_0000.mp4,mission-labeled.mp4,timeseries.json}. READY is written last. verify --run <logicalrun>/stage_S/model_N/full-sweep checks frozenpt/manifest/READY/filesSHA. Never read/copy writing/partial/unready files. Keep failed partial records and retry; a pt may be published pending first.

## One bounded READY event

Every complete500 full-sweep READY enqueues a durable event and starts the existing single operator with gui_learning.ps1 -Mode Artifact. No30minute heartbeat or model polling; the old automation was deleted. Terminal nonhuman failures emit recovery-handoff events for the same operator (not500 exams). Desktop thread CLI resume was rejected by its active-writer lock; Artifact uses codex exec --ephemeral, creates no extra saved chat/reviewer, and resumes operational context from project files. See docs/legacy/ARTIFACT_EVENT_REVIEW.md. The original user explicitly authorized stage2 update1988 continuation with the new corner-5to8-v1 contract. Preserve the checkpoint/optimizer/count; do not restart stage2 at0. New human stops still take precedence.

1. Follow active-run.json's latest actualrun, state, controller-state and GPUlock timeout0. A lock file alone is not liveness. Resource-probe/CPUpreview/diagnostic are not recoverytargets. Respect human stops until explicitresume; repair/crash are recovered automatically. Reconcile recovery requests and never resurrect consumed ones.
2. Review the latest COMPLETE500 full-sweep not already reviewed by the sameSHA/contract. Inspect full timeseries and videos across every stage twice, clearly distinguish sampled frames from continuous playback. Write exact-SHA visual-review.json and review gate. Outcomes:maintain/repair/promote. Never certify with representativepictures or0mpractice.
3. Repeated/critical trouble requires a concrete reward/strategy/control/observation/policy correction, even without a codebug. Read real full5..8m history, separate25%0mpractice, identify the smallest cause/repair. Code/physics/assets change only after repair saves and GPUlock releases. Preserve latestpolicy/optimizer/count/seed/episode/mass; prefer continue for learnedgait/crouch, correct only for evidencedrollback. Do not erase good crouching with repeated cold walking resets. No retry ceiling/approvalwait for failure. Check firstupdate/nativeframe and then effects in new evidence.
4. If integrity holds and stage-gate-v2 passes (AGENTS.md; src/loadshift_q/promotion_rule.py: large-sample training success plus >=75 % calibrated formal missions, no fall/cargo loss, >=1 of 2 current-stage missions) and stage<9, review/promote the500 full-sweep once. Await awaiting_stage_change and use returned resume_run with resume --gui throughDetach. Check consumedhandoff and newstage0. Nevercontinue/correct/train around thehandoff. Stage9pass:report curriculumcomplete andmaintain, neverstop. Completed772/852manualexams remain completed.
5. Publish everycompletedunpublished500, ptpendingfirst then allvideos/series/metrics/review. Use artifact-paths.json's stable session archive, neverrestartfoldernames. Koreanheader/blank/body commits; branchcheckbeforeeachGitmutation, relatedfilesonly, push/remoteSHA. LargefilesLFS, originalbytes/hashpreserved, failuresretained/retried. No unrelatedchanges/worktrees/otherchatmessages/extraagents/repeatedtests. Trainlog only actualappliedtrainingchanges; implementation/devlog separate.

## Fixed contract

Actual selectedGPUenv(default0), same_training_state=true, separate_physics=false, policy_replay=false and ViewerPID=learnerPID. NoCPU replay asGUI. Physics5ms/control20ms/49inputs. Frozen12288/rollout32/epochs4/minibatches4/LR.0001fixed/clip.1/entropy.001/CPU8/nconmax64/njmax256; verifyvalues/SHA and don't retune.

Corner start, uniformly sampled5..8m horizontal straight-line distance; brightyellow radius.25m72segment4px destinationring. Full5..8m approach+>=3feet supportedstop.5s within(8+1.5*(stage-1))*(actual_distance/2)s. Then legsfolded, circle.25m, realquaternion/pad-bottom-centre groundclearance<=10cm(-.5cmnumericaltolerance), lowvelocity/<=10deg posture, stable1s/cargo retained. belly-near-ground-v2/heightrewardtarget8cm; physicalcontactoptional.25%arrived0mpractice isnot5..8m success. The8s budget excludeslowering/hold. Don't reinterpret old evidence as anewcontract.

## One logical run

The logical run is runs/delivery/<session_id>/. Every500 belongs to its stage_S/model_N/, with the pt and sweep together. Restarts create only sibling metadata directories runtime/<execution-id>/; never create another run inside an execution. run.json.active_execution selects current metadata. State, manifest, artifact-paths, viewer-status, GUI frame, interruptions and lineage stay in that execution directory. CLI run arguments may identify the logical run or an execution; use execution_path/run_root/boundary_root from src/loadshift_q/run_paths.py, not string concatenation.

Migration preserves old evidence bytes and records runs/delivery/path-redirects.json entries {from,to}. Resolve old recorded absolute paths with resolve_path; don't recreate legacy directories or rewrite immutable freeze/READY/evaluation records. run-link.json connects each runtime execution to its logical run/session/stage. Diagnostics attach to the policy they test (stage_S/<model_N|manual-exam_N>/diagnostics/<id>/; logicalrun/diagnostics/ only for unfrozen policies) and are never formal500 evidence. PPO logs live in logs/learning/<session_id>/<execution-id>/, operator files in logs/operator/, finished sessions in runs/archive/<session_id>/, experiments and probes in runs/experiments/. AGENTS.md "산출물 경로 규칙" is the authority.

Publication (2026-10-11 user layout): people read only training/<run>/stage<S>/u<NNNN>-v<trainlog>/ (summary.md, mission-<k>.mp4, model.pt, data/). Publish with python scripts/training_tree.py publish runs/delivery/<session>/stage_<S>/model_<N> [--window ...] after READY and again after the review. Name checkpoints in reports by run/stage/u-v, never by runs/ paths. Old artifacts/training moved per training/migration-20261011.json. Don't duplicate already-published same-hash outputs.


## 명시적 오푸스카운터

기본은 총괄 단독이다. 사람이 `오푸스카운터`를 요청한 심사에만 ../opus-counter/SKILL.md를 적용해 Opus5.5/high 읽기 전용 적대 검토 하나를 추가한다. Opus의 실패 원인 제거 수정안을 총괄의 독립 의견과 종합하고 적용/최종판정을 총괄이 담당한다. 이후500n 반복 적용은 사람이 범위를 명시한 경우에만 허용한다.

2026-10-03 인간의 지속 호출이 활성화됐다: 중단 전까지 모든 이후500n 심사에 opus-counter를 적용한다. review-dispatch.json의 유효한 counter_authorization이 활성인 동안은 기본 단독 규칙을 적용하지 않는다. 교정/재개/승급 후에도 유지하며 인간 중단 때만 종료한다. Artifact 영수증은 정확한 Opus5.5/high/READY와 synthesis를 검증해야 완료다.

Latest human override2026-10-04: background GPU learning without a visible realtime GUI. Do not pass --gui to learning restart. Keep native hidden-renderer500 full-sweep videos. Verify completed PPO/GPU/PID and exact startup preservation instead of a visible training frame. phase-bridge-v1 and joint design are authoritative in AGENTS.md.

Latest human hardware/max authorization2026-10-04: measured compute-capacity profile changes may be applied with --profile-change, preserving policy/optimizer/count/seed/episode. Keep learning algorithm and mission invariants. Newly created500 READY events pin Opus5.5 max; legacy queued/in-flight high events retain high. One counter supplies both adversarial review and causal learning advice, no extra agents or heartbeat.

Visual-review repair2026-10-04: the human challenged repeated inaction/pending_visual. Prepare exact-policy CPU every-frame pages and recorded-video playback with scripts/video_review.py. Its prepare/zoom preserve source video SHA and every frame, with crops explicitly heuristic and source-wide context authoritative. Browser playback receipts record actual start/end/presented/drop/seek facts, not a visual verdict. Inspect all chronological pages and full timeseries, separately documenting actual observations; complete visual pass/fail where supported. Do not mark watched/pass from a timer, decode-only proof or sampled frames. Concrete capability/content blockers remain pending with their exact cause, not as a default fallback. No exam/counter re-run of completed same READY; this infrastructure test does not change the6000 decision.

Latest human contract alignment2026-10-05: use belly-near-ground-v3-foot-stop-3d and docs/legacy/CONTRACT_ALIGNMENT_20261005.md. Verify the pre-lower0.5s from actual individual foot positions/contact/3Dspeed, body3D/angular motion and before-full-fold state; compare the same fields in video. Unknown measurements never pass. v2 success rates/certificates cannot certify the new spatial/order contract; first new baseline starts after8826. Preserve old records and no duplicate review.

Latest human correction2026-10-05: numeric and visual assessments are independent, not fixed AND or automatic OR. If one passes and the other fails/pends, inspect the opposing measurement/criterion/interpretation and the passing assessment for missed task failures. Preserve raw verdicts; use evidence-bound two-sided adjudication (docs/GATE_ADJUDICATION.md) for the final outcome. Fix evaluator errors rather than training to satisfy an invalid proxy; fix the learner for actual task failure. A HUD cannot replace independent visual judgment. Actual evidence/identity/integrity and approved counter completion still apply. This supersedes older blanket both-pass and tool-receipt veto wording.


Latest direct human definition2026-10-05: body/belly inside the destination circle; at least3 individually contacting stationary feet may be outside. Use belly-near-ground-v4-body-stop-3d and docs/legacy/CONTRACT_BODY_STOP_20261005.md. This supersedes the v3 individual-foot circle requirement. Keep body7.5cm/3D motion/angular/tilt/before-fold/0.5s and near-ground1s hold. Individual foot-circle counts are diagnostics, not a stop prerequisite or reward. Preserve old failures and use both independent assessments/adjudication.9307 preserved-policy application/9308 startup are verified; success effect awaits fresh500.

## Grounded criteria first (user 2026-10-08, overrides older wording)

Never fail a mission on a threshold without a basis. When a mission fails, find the value that failed it and its source (user definition, measurement, or none). For a value without a basis: compute its distribution over video-judged formal missions and training records, take the mean as the first criterion, then move it only as far as the video stays natural and no fall, cargo loss or circle exit appears. Record value, statistics and video trials with `scripts/gate_calibration.py ground` and a new contract name; repair, apply and continue if training uses the value. Current bases and decisions: docs/legacy/CRITERIA_BASIS_20261008.md (contract v6 stop zone 0.12 m, touchdown diagnostic, legal contact in the docking context; v7 tilt 12.5 deg).

## Every-500n criterion calibration and stage-gate-v2 (2026-10-06, overrides older review wording)

The manager is the agent the user assigns (Claude or Codex). AGENTS.md defines the role.

Numeric pass + wrong motion on video means the numeric criterion is too loose. Video pass + numeric fail means it is too strict. A disagreement is a criterion problem first, never a training problem. Run for every READY 500n, before any decision:

1. `python scripts/gate_calibration.py sheets --evidence <stage_S/model_N/full-sweep>`; look at every sheet.
2. Write `operator-review/visual-trials.json`: one pass/fail, observation and (for fail) defect per trial. Never "pending"; frame sheets suffice when continuous playback is unavailable.
3. `vendor/IsaacLab/.venv/Scripts/python.exe scripts/gate_calibration.py calibrate --evidence <...>`. Its `required_action` (promote, criterion_change, recheck_video, user_decision, train) and `stage_gate` are the manager's evidence, not orders. The manager decides; an override records its reason. Resolve criterion disagreements before reward changes.
4. Act on `promotion_candidates` (earlier sweeps of this stage that pass under the current criteria) and `needs_visual`.
5. `training_health` reverts or re-checks a criterion change that stopped training success.

Criteria live only in src/loadshift_q/criteria.json and change only through `apply`. An agent cannot make a clause gating without video trials. `docking.stop_trigger` (control, dock_phase input, lowering reward, numeric gate) reads only the gating clauses.

Hardware modes (2026-10-06): the user names 고성능모드 or 저소음모드. Pass `--power-mode <name>` to train/continue/correct/resume; configs/power-modes.json and the AGENTS.md "하드웨어 모드" section hold the values. The PPO profile never changes with the mode.

## Latest direct human routing override (2026-10-07)

The human explicitly requested: "학습 재개 시키고 500n 승급심사는 백그라운드에서 하지말고 이 세션에서 해."
The current desktop session is the sole model manager. With review-dispatch transport=desktop-session, the CPU outbox worker only validates and sends the exact READY/recovery request to this chat; it never launches a model. Background Codex Artifact review is forbidden. On receipt this session reports the start, checks existing receipts/locks/human stops, directly completes the video/numeric/training-safety review and authorized correction/promotion, and reports the verified result. Keep headless GPU learning independent. No background reviewer, extra chat, polling, heartbeat, duplicate exam or reactivated ended Opus authorization. Use Detach directly for an explicitly authorized resume; do not invoke Start/Artifact to delegate it.
