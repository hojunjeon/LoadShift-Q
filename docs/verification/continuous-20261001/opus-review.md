# Opus review: continuous stage-local pipeline (2026-10-01)

Reviewer: claude-opus-5-5, effort xhigh. Branch `codex/belly-docking-curriculum`, user checkout, read-only except this file.
No delegation, no Git mutation, no worktree, no GPU/sim/training, no change to active-run/user stop/automation, no implementation edits.

Evidence levels used: **INSPECT** (code reading), **CPU** (pytest on fakes, run by me), **NATIVE-ARTIFACT** (read-only look at root's native smoke output, older code), **UNVERIFIED** (nothing covers it). Nothing here claims learned belly docking.

## What I ran

- `vendor/IsaacLab/.venv/Scripts/python.exe -m pytest tests/test_training_gate.py tests/test_continuous_pipeline.py tests/test_checkpoint_workflow.py -q` under `timeout 300`: **45 passed** (4.1 s).
- 8 throwaway CPU reproductions (system temp dir, not the repo; per-run `timeout`, fake loop has its own 80-update guard): **all 8 reproduce the defects named R1..R8 below**. Source is in the appendix so the fix worker can turn them into regression tests.
- Not run by me: `tests/test_cargo_physics_probe.py` (runs a Newton/MJWarp simulation, excluded by the no-sim rule), `gui_learning.ps1 -Mode Check`, `resource_probe.py --self-test`.

Source hashes now: `delivery_workflow.py 0dc44f…`, `delivery.py 36d2f2…`, `docking.py 57e0f8…`, `training_gate.py 917dd0…`, `build_asset.py 8bc87d…`. The native smoke (`artifacts/verification/continuous-20261001/native-continuous.json`) imported `delivery_workflow.py 5604f8…`, `delivery.py 79f541…`, `docking.py 257c9a…`, `build_asset.py 2d8e53…`; only `training_gate.py` is the same. **The final code has no native execution yet**, and `delivery.py` changed again after that collection (`785e9b…` -> `36d2f2…`).

## Verdict

**Blockers present (5).** The normal stage-1 path (continue -> train -> freeze at 500n -> 2 current-stage missions -> rebuild -> keep learning; 10000n adds stages 1..current twice) is correct by inspection and CPU fixtures, and its native analog ran at boundaries 2/4 with older code. The blockers are in the promotion route, user-stop enforcement, crash recovery, missed-evidence retry and the native video source: each is a reachable path that violates an explicit clause of the latest contract.

---

## Blockers

### B1. Promotion route: skill says "continue", promote unlocks before delivery, ancestor promotions dead-end, resume repeats
- `.agents/skills/loadshift-gui-learning/SKILL.md:39` ends promotion with "then continue at the newly unlocked stage"; `SKILL.md:42` (step 6) treats every non-human stopped run as a `continue`/`correct` restart. Neither the skill nor `AGENTS.md` mentions `state.status == "awaiting_stage_change"` or `resume --gui --run <resume_run>`. The code refuses `continue` on such a run (`scripts/delivery_workflow.py:1057`), so a heartbeat that follows the skill hits exit 2 after every promotion, and its likely improvisation is `train --checkpoint …` (see B2), which starts the next stage with the old iteration count and no `stage_entry`.
- `scripts/delivery_workflow.py:1001` writes `curriculum-state.json` (`unlocked_level+1`) **before** anything proves the request can be applied (`:1005` writes control afterwards; the live process may still reject it at `:760-768`). Unlock without handoff is a persistent inconsistent state.
- `live_descendant()` (`:893-900`) only delivers to an active run in `training/starting`. If the certified run R has a non-live descendant (repair left it `awaiting_correction`, or a user stop), the request lands only in R; `resume --run R` refuses because of later children (`:1041-1043`), and `resume --run R/continue-…` resolves back to R via `promotion_run()` (`:902-907`) and refuses again. **Reproduced R8 (CPU):** curriculum unlocked to 2, both resumes exit, no route forward.
- `resume` never marks the handoff consumed and its "later children" check (`:1041`) ignores `stage-*` children. **Reproduced R4 (CPU):** `resume --run <promoted>` twice creates two `stage-2-*` runs, both at count 0; the second silently orphans stage-2 progress, a counter reset outside a promotion.
- Minimal fix: (1) skill step 3/6 + AGENTS: after `promote`, an `awaiting_stage_change` run (or a printed `resume_run`) is started only with `resume --gui --run <resume_run>` through `-Mode Detach` (`--resume-user-stop` only after an explicit user resume); never `continue/correct/train` on it; final stage: see M2. (2) Write the curriculum unlock in `resume` (or record it as `pending` in `promote` and commit it in `resume`), not before delivery. (3) Deliver the request to the newest same-stage descendant found through nested `continue` folders + `lineage.json` regardless of liveness (or refuse `promote` with a named reason when no deliverable target exists). (4) On `resume`, write `consumed_by: <child>` into `stage-handoff.json` and refuse a second resume naming the existing `stage-*` child.

### B2. User stop is not enforced on two reachable paths
- `stop --run R` only merges `control.json` (`scripts/delivery_workflow.py:973-974`); `recovery_metadata()` checks `state.json` only (`src/loadshift_q/training_gate.py:144`), and `continue/correct/resume` never read the source `control.json`. A stop written after the process exited (repair, error, crash) is dropped. **Reproduced R3 (CPU):** run repaired at 3 (`awaiting_correction`), user `stop`, then `continue` without `--resume-user-stop` starts training.
- `train --checkpoint X` (`:1072-1073`, and the wrapper forwards it, `scripts/checkpoint_workflow.py:95-96`) skips `recovery_metadata` entirely: no user-stop check, no stage/count/lineage check, `start_completed=None`, so `prepare()` (`:559-566`) keeps the loaded `iter` (rsl_rl `runner.load` restores it). **Reproduced R5 (CPU):** both `train --checkpoint <user-stopped model_1500.pt>` and `train --stage 2 --checkpoint <stage-1 pt>` start; the stage-2 run would count from 1500, `migration`/`stage_entry` are `None`, and `active-run.json` is repointed to the new run (revives a stopped lineage in a fresh folder).
- Related race (LOW alone, same fix family): `finish()` re-reads `control.json` for the stage request (`:811`); a stop arriving between `poll()` and `finish()` raises `KeyError`, the run ends `awaiting_correction` with `user_stopped: false`.
- Minimal fix: treat `control.json` `action=="stop"` in the source run as a user stop in `continue/correct/resume` (same `--resume-user-stop` gate), and make `stop` on a non-live run also stamp `user_stopped` into `state.json`; refuse `train --checkpoint` for any current-schema policy (direct to `continue/correct`; allow only the official teacher), and have the wrapper stop forwarding `--checkpoint`; keep the validated request in memory from `poll()` and re-check for a stop in `finish()`.

### B3. A hard crash (process kill, segfault, TDR, power) is unrecoverable through the CLI
- `publish_state()` adds `checkpoint` only in the `starting` phase (`scripts/delivery_workflow.py:668`). During training `state.json` has no checkpoint, so `continue`/`correct` crash with `KeyError` at `:1058` before `--checkpoint` is even considered; and `recovery_metadata()` requires `state.completed_updates == infos.completed_updates` (`training_gate.py:142`), which a crash after the last frozen pt always violates. **Reproduced R2 (CPU):** a training-phase `state.json` lacks `checkpoint`; `continue` raises `KeyError`.
- Consequence: AGENTS.md "오류로 프로세스가 종료되면 다음 하트비트가 복구한다" fails for exactly the failures a long persistent run with repeated 8192-world rebuilds is exposed to; the only working workaround is the B2 `train --checkpoint` hole. Pre-existing in HEAD, but the new contract makes the pipeline open-ended.
- Minimal fix: track the latest durable checkpoint (`self.checkpoint` until the first freeze, then the frozen `model_N.pt` set in `freeze()`) and always publish it with its count (`checkpoint`, `checkpoint_completed_updates`); in recovery, validate against that count when the recorded status is `training/starting` and the PID is dead, and record the lost updates (`state.completed_updates - checkpoint count`) in the child manifest. Startup evidence then also covers a crash during evidence because the source becomes `model_N.pt`.

### B4. Missed or failed evidence of an earlier boundary is never regenerated
- The retry queue lives only in memory (`training_gate.py:198-208`); `finish()` merely lists it in `state.json` (`delivery_workflow.py:825`). On restart, `startup_evidence()` (`:723-734`) only looks at `model_<start>` and only when the source **is** that file. Any repair/error/user stop at a non-boundary count drops pending jobs. **Reproduced R1 (CPU):** `model_2` current-stage fails (retry due at 12), repair at 5, the child from `interrupt_5.pt` generates nothing; `model_2/current-stage/READY.json` never appears.
- The out-of-loop path cannot replace it: `evaluate --checkpoint <frozen pt> --run NEW` labels the result `full-sweep` (`:1031-1033`) but writes under `NEW/`, and `verify_frozen_evidence()` requires `base.parent/freeze.json` (`training_gate.py:273`), so review always fails. **Reproduced R7 (CPU):** `gate_scope == "full-sweep"` yet `passed false`, "frozen-checkpoint record missing". It also needs `gpu.lock`, i.e. stopping learning.
- Consequence: a missed 10000 full sweep blocks promotion until 20000 (roughly 18 h at the measured 40.9k transitions/s), and the contract's "missed/pending failures retry" is unmet.
- Minimal fix: on every start, scan the source run (and its same-stage ancestors along the nested folders) for `model_*/freeze.json` whose `scopes_due` lack `READY.json` and enqueue them (writing into that checkpoint's own `model_<N>/<scope>`, as startup evidence already does), then refresh **that** run's `evidence-index.json`; let standalone `evaluate` of a frozen pt write into the canonical `<pt dir>/model_<N>/<scope>` via a fresh partial so its output verifies.

### B5. Video size is fixed only by post-processing; the native frame source is not fixed
- `canonical_frame()` letterboxes any GL framebuffer size into 1280x720 (`scripts/delivery_workflow.py:178-194`); the window is pinned only once at creation (`:262-264`) and Newton's `get_frame()` reads the window's current `_screen_width/_screen_height` (`newton/_src/viewer/viewer_gl.py:1779`). `FrameAudit.summary()` marks a clip complete regardless of `frames_resized` (`:230`).
- **NATIVE-ARTIFACT:** in the smoke, `model_4/current-stage` mission 1 switched mid-clip (`1280x720: 106`, `2880x1659: 221`), and three more clips were 100 % `2880x1659` -> downscaled + pillarboxed, all `complete: true`. **Reproduced R6 (CPU):** four 2880x1659 frames -> `frames_resized 4`, `complete true`.
- Also: a recording that is incomplete (minimized window -> substituted frames) still gets `READY.json` (`:512-515`), is never retried, and can never certify (`promotion_gate` requires `recording.complete`), so one minimize during a 10000 sweep costs a whole sweep.
- Minimal fix: before each evidence mission restore/un-minimize the shared window, `set_size(1280,720)` and lock min/max size to `FRAME_SIZE` for the duration of evidence (restore after); per captured frame assert the framebuffer is exactly 1280x720 (check physical framebuffer size on high-DPI); `complete` requires `frames_resized == 0`; an incomplete mission marks the attempt `FAILED` (files kept as a partial) so the queue retries instead of publishing an uncertifiable READY set.

---

## High

### H1. Smoke and resource-probe runs overwrite the production `active-run.json`
`Trainer.prepare()` writes `runs/delivery/active-run.json` unconditionally (`scripts/delivery_workflow.py:547-548`), and `refresh_index()` keeps updating it (`:673-682`), including `--smoke-updates` runs. Restoration is external (`resource_probe.py:380-384` `finally`; root's smoke driver). A killed probe/driver, or a heartbeat reading during a probe, sees the probe run as production. INSPECT (+ NATIVE-ARTIFACT: the smoke needed `production_pointer_restored`). Fix: skip both pointer writes when `self.schedule.smoke` (the only mode the probe uses); keep smoke state run-local.

### H2. Resource probe does not enforce exclusive GPU use
`preflight()` (`scripts/resource_probe.py:322-359`) refuses only a delivery-workflow process, held `gpu.lock`/`controller.lock` and a live `active-run` PID. It never checks other compute apps, baseline utilization or baseline VRAM, does not hold any lock across the two probes and the 45 s cooldown, and collects `compute_apps` every 5 samples (`:181-182`) without using them. The physics worker observed a foreign process using 6 GB / 100 % of this GPU today. A contaminated run feeds `peak_fraction`/throughput into the advisory recommendation. INSPECT. Fix: preflight + between-probe gate on `nvidia-smi --query-compute-apps` (no foreign PIDs), idle utilization and baseline VRAM thresholds; mark a probe non-comparable (and never recommend it) if a foreign compute PID appears in any sample; also hash `scripts/build_asset.py` and `assets/generated/anymal_c_box.usda` in `CODE_FILES`/report (`:31`).

---

## Medium

- **M1. Provenance hashes are read from disk at write time, not from the code that runs.** `code_hashes()` (`delivery_workflow.py:32-33`) is called at freeze/evaluate/manifest time (`:504`, `:582`, `:717`). NATIVE-ARTIFACT: smoke `model_4/freeze.json` records `delivery_workflow.py 0dc44f…` (the edited file) while the process ran `5604f8…`. Fix: compute once at process start (module import) and reuse; record both if they differ.
- **M2. Final stage routing.** `promote` exits 2 at level 8 (`:989`) after writing `gate.json`; the skill only says "not on the final implemented stage" (`SKILL.md:39`), so an automated heartbeat may treat the exit as a failure to repair. `docs/BELLY_DOCKING_WORKFLOW.md:75` says learning continues. Fix: skill/AGENTS line: at stage 9 a passing full sweep is recorded and reported as curriculum completion, decision is maintain, `promote` is not called.
- **M3. Documented CLI sequence does not work.** `docs/BELLY_DOCKING_WORKFLOW.md:69-72` shows `evaluate … --run my-evaluation` -> `promote --run my-evaluation` -> `resume --run my-evaluation`; standalone evaluation never verifies (R7) and `resume` needs the run holding `promotion-request.json`. Fix: `review/promote --run <run>/model_<N>/full-sweep`, then `resume --gui --run <resume_run printed by promote>`.
- **M4. Startup evidence is invisible to the pointers.** Evidence regenerated for the parent's frozen pt is written into the parent (`:726-731`) but `refresh_index()` scans only the child (`:674`); `active-run.json latest_complete` and the parent's `evidence-index.json` stay stale. The skill tells the heartbeat to verify READY itself, so it is recoverable, but pointer-driven review/publication misses it. Fix: refresh the index of the run that owns each generated `model_<N>`.
- **M5. A non-interrupt failure inside `prepare()` leaves an empty child.** Only `KeyboardInterrupt` is handled (`:839-840`); e.g. the new physics audit `RuntimeError` or an env build failure after `active-run.json` was written (`:547`) leaves the pointer on a dead child with no `state.json`. Fix: catch `Exception` in `run()` around `prepare()`, write `state.json` (`awaiting_correction`, `checkpoint` = source, count = start).

## Low

- **L1.** `cargo_motion` reward still uses the uncorrected `v_cargo - v_robot_root` (`src/loadshift_q/isaac/delivery.py:35-36`), so base rotation (omega x r, measured 0.03-0.22 m/s) is penalized as cargo motion. The new `relative_velocity()` (`:39-42`) is correct (verified by inspection: `v_c - (v_com + w x (p_c - p_com))` rotated into the base frame). Swapping the reward term is a reward change (Trainlog), not required for correctness of this change set.
- **L2.** Rough stages: with 8192 worlds a reset somewhere happens on almost every control step, so `EpisodeEnv.step` (`delivery_workflow.py:331-336`) rebuilds the whole batch nearly every step by construction. Docs say "throughput ceiling UNVERIFIED"; it is not claimed fixed, but "expected impractical until per-world mesh mutation exists" would be the truthful wording. Pre-existing.
- **L3.** No doc mentions the tray friction change (1.0 -> 0.08); it belongs in Trainlog when the first production run uses the new asset (see Trainlog note below).

---

## Checked and correct (by the stated level)

- Loop: update -> safe snapshot -> count+1 -> commit -> poll -> boundary; 500/10000 never end it; only user stop, repair, applied promotion, error or smoke limit end it. Evidence errors are recorded and rescheduled (10/25/50/100/250/500), a failed rebuild ends as `awaiting_correction`; KeyboardInterrupt during evidence propagates without a wasted rebuild. Runner/optimizer/storage persist across rebuild; `self.obs` is replaced; teacher (49-input `convert_legacy_flat`), camera and GUI stop survive; the optimizer render hook resolves the new env dynamically. INSPECT + CPU; NATIVE-ARTIFACT at boundaries 2/4 (older code, 16 worlds).
- Scopes: 500n -> 2 missions of the current stage; 10000n -> current-stage plus stages 1..current twice in order, same frozen pt, distinct deterministic seeds per mission/scope/pt, full 2 m (`cfg.evaluation` disables near-goal sampling), no replay-level sampling in evidence. CPU.
- Atomicity: pt written to temp then renamed, verified, then read-only and never rewritten; evidence filled in `*.partial-N`, `READY.json` (hashed manifest) written last, directory renamed into place, never overwritten, failures kept; reviewers' files excluded from the manifest; relative paths verify in a published copy. CPU.
- Counters: stage-local everywhere, reset only in `resume`; legacy stage-1 migrates as saved, legacy later-stage needs an explicit assertion; production `model_1500` lineage (1500 / seed 20260930 / episode / mass 8 / distance 2) is accepted only with `--resume-user-stop`. Historical 500 exams cannot unlock: `promotion_gate` needs `count % 10000 == 0`, `evidence_scope == full-sweep`, READY + freeze record. CPU.
- Promotion with a live descendant: the newest saved checkpoint starts the next stage, the tested pt certifies only itself, `stage_entry` carries certified/start hashes, curriculum records the certified pt/count/evaluation. CPU.
- Control priority stop > repair > promote; user stop checked per evidence step (control file, GUI flag, closed window) and Ctrl+C maps to a human stop. CPU + INSPECT.
- Launcher: Codex started via `CreateProcessW` with a 3-handle list and file stdio, waits on the process handle, releases `controller.lock` `TurnGraceSeconds` after the turn event without killing anything; only an interrupted launcher terminates an unfinished controller (single process, no tree kill); no reclaim before the turn event. INSPECT (operations worker ran `-Mode Check` 24/24 with fakes).
- Physics: tray floor + 4 walls bound to a physics-purpose material (.12/.08) equal to the cargo; feet and belly pad stay 1.0; cargo stays a free 6-DOF body, box fixed 1 kg; stale asset rebuilt by `ensure_box()` and refused by the init audit; contact force from a Newton sensor in evaluation worlds only, `None` + `UNVERIFIED` label elsewhere; snapshot cost only at resets, one `.cpu()`. INSPECT (physics worker's CPU probe numbers not re-run by me). `docking.py` change is telemetry only: thresholds and logic unchanged; terrain block in `make_cfg` unchanged (diff checked). No threshold weakening, scripted pose or success manufacture found.
- Resource probe: total NVIDIA VRAM vs Torch reserved kept separate, unattributed remainder labeled, thermal/RAM/GUI (`WM_NULL`) sampling, advisory only, flat-only scope stated, profile/code hash change aborts, production pointer restored in `finally`, production stop untouched. INSPECT.
- Production state: `continue-1500-…/state.json` still `stopped`, `user_stopped: true`, control `stop`; `curriculum-state.json unlocked_level 0`. Read-only check.
- Docs/skill/AGENTS: names (`READY.json`, `freeze.json`, `current-stage`, `full-sweep`, `evidence-index.json`, `state.json` fields, artifact path `stage_<S>/model_<N>`) match the code; Trainlog skill restricted to applied changes; no devlog/trainlog entries added (root's). Exceptions: B1, M2, M3.

## Material unverified native behavior (needs GPU proof after fixes)

1. Final code: none of the current five source files has run natively (see hashes above).
2. 8192 worlds: suspend/rebuild cost per boundary, VRAM release/fragmentation over many cycles (Warp pools, GL buffers, Torch storage kept resident), RAM peak with ~1.66 GB of frames per clip, evidence wall time at 10000n (up to 20 missions at stage 9).
3. Real 500/10000 crossings in one process (smoke used `Schedule(2,4)`), and a real `resume` into stage 2 including rough-stage evidence and a full sweep at level > 0.
4. Evidence failure + retry, user stop / window close during evidence, `abort_startup`, startup evidence on a real continuation: CPU only.
5. Window pinning/locking for B5 on this high-DPI display (framebuffer vs logical size).
6. Physics audit and the cargo contact sensor on the GPU path (`delivery.py` changed after the smoke; the smoke did use the new asset `b7d56d…`).
7. Launcher: a real controller turn through the new path; whether a `-Mode Detach` job survives the end of the Codex desktop turn when job breakaway is denied (denied in this harness; Codex job limits unknown).
8. Resource probe: no valid GPU result exists (the first 8192/12288 run self-rejected on code-hash change and must not be used).

## Docking observability/reward gap: does the current scope need a fix?

Not a correctness blocker for this change set (no success clause was touched, and none should be). It is a **requirement risk for resuming production**: the friction fix changes the regime (CPU replay of `model_1500` on the new asset no longer even reaches `lower`), so the resumed stage-1 run needs a Trainlog entry anyway, and the measured stall mechanism is untouched by it: after phase 2 the velocity command is zeroed (`delivery.py:312`) and the only dock input is the binary phase flag, so the policy is blind to where the goal is while lowering; the brake starts at a base distance of 0.15 m (`docking.py:71`, `delivery.py:304`) while the first pad contact can sit ~0.16 m behind the base, against a 0.25 m contact radius; and `dock_potential` measures height against the goal marker (`delivery.py:119`, marker at ground +0.02 flat, +0.04 rough), so its height optimum is a 2-4 cm hover (weak gradient, but pointing away from contact).

Recommended minimal, root-cause-supported change before resuming (each one Trainlog'd; none alters `RADIUS/TILT/TOUCHDOWN/HFE/KFE/hold` or the 49-input layout, so policy and Adam state stay loadable):
1. Make the stop geometry consistent with the contact radius by strengthening it: keep a distance-scaled walking command until a tighter base radius (about 0.06-0.08 m) and use the same radius for phase-1 entry. Stopping closer is still "inside the circle".
2. Reference the height potential to the ground (store the ground height separately from the marker) with its peak at level-pad contact, identical for flat and rough.
3. Only if the next 500 evidence still shows off-circle rear-edge touches: a goal-offset observation for phase >= 2, with an explicit 49 -> N migration that zero-pads both the first-layer weights and the Adam `exp_avg/exp_avg_sq` columns for actor and critic (the existing `convert_legacy_flat` covers only the teacher, without optimizer state).

The physics worker's GPU split of the 22 unexplained `lower` terminals (non-pad base contact vs radius) remains worth doing on the first resumed window.

## Requirement checklist (user items 1-10)

1. Native 501/10001 in one process: analog only (2/4, older code, 16 worlds); evaluation exceptions keep runner valid (INSPECT/CPU). Real 500/10000 at 8192 UNVERIFIED.
2. Scopes and atomicity correct; **missed/pending retry fails across restarts (B4)**; no copying of in-progress recordings.
3. Stage-local migration correct; legacy 500 cannot unlock; later-policy handoff correct with a live descendant; **promotion route/unlock/repeat defects (B1)**; **crash recovery (B3)**.
4. User stop checked in training and evidence, Ctrl+C = human stop, repair distinct; **stop on exited run and `train --checkpoint` bypass (B2)**; **smoke overwrites production pointer (H1)**; final-stage routing undefined (M2).
5. **Video fixed only by post-processing (B5)**; timeline retained (frame index 2k maps to row 2k); 49-input teacher and optimizer persistence correct (INSPECT).
6. Lock release after turn, no tree kill, no reclaim during an active turn: correct (fakes only); Detach survival under the real Codex job UNVERIFIED.
7. Friction binding, stale refresh, MJWarp max mitigated without touching feet/cargo joint: correct (INSPECT; CPU probe by physics worker); relative-velocity formula correct, reward still naive (L1); contact force is a real sensor (evaluation only); batched snapshots.
8. No threshold weakening, scripted pose or success manufacture; terrain unchanged; rough rebuild not claimed fixed (wording L2). Docking gap: see section above.
9. Total vs Torch VRAM distinct, thermal/RAM/GUI evidence, advisory only, no rough claim; **no exclusivity enforcement (H2)**; production stop unchanged.
10. Docs/skill/AGENTS agree on names and scopes except **B1, M2, M3**; Trainlog scope correct; no unrelated dirty changes. Trainlog note: the tray friction change (asset `76894c23…` -> `b7d56d80…`, effective cargo-tray mu 1.0 -> 0.08) needs its Trainlog entry at the first production run on it; devlog for this implementation is root's.

---

## Appendix: CPU reproductions (throwaway; R1-R8 all pass = defect present)

Run from the repo root with the venv python: `timeout 180 python -m pytest <file> -q -p no:cacheprovider --rootdir <dir>`. Reuses fixtures from `tests/test_continuous_pipeline.py`.

```python
import json,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pytest, torch
REPO=Path(r"C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q")
sys.path.insert(0,str(REPO/"tests"))
from test_continuous_pipeline import fake_trainer,run_cli,promoted_run,fake_trial_factory,frozen_checkpoint,evaluation_args,sweep_evidence
from loadshift_q.training_gate import SCHEMA,PIPELINE,CURRENT_STAGE,FULL_SWEEP,Schedule,digest,read_json,write_json,write_control

@pytest.fixture
def workflow(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(REPO/"scripts"))
    import delivery_workflow as module
    monkeypatch.setattr(module,"ROOT",tmp_path);(tmp_path/"runs/delivery").mkdir(parents=True)
    return module

def teacher(workflow,tmp_path,monkeypatch):
    t=tmp_path/"teacher.pt";t.write_bytes(b"t");monkeypatch.setattr(workflow,"setup",lambda:t)

def test_R1_pending_evidence_lost_after_nonboundary_repair(workflow,tmp_path):
    def hook(n,tr):
        if n==5:write_control(tr.folder,"repair")
    tr,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),hook,failures={(2,CURRENT_STAGE):1})
    ck,done=tr.run()
    assert done==5 and ck.name=="interrupt_5.pt" and [j["stage_updates"] for j in read_json(folder/"state.json")["evidence_pending"]]==[2]
    child,_,clog=fake_trainer(workflow,tmp_path,Schedule(2,4),start=5,name="run/continue-6-1",checkpoint=ck,mode="continue")
    child.source_hash=digest(ck);child.completed=5;child.startup_evidence()
    assert clog.generated==[] and not (folder/"model_2"/CURRENT_STAGE/"READY.json").exists()

def test_R2_hard_crash_state_has_no_checkpoint(workflow,tmp_path,monkeypatch):
    snap={}
    def hook(n,t):
        if n==3:snap.update(read_json(t.folder/"state.json"))
        if n==4:write_control(t.folder,"stop")
    tr,_,_=fake_trainer(workflow,tmp_path,Schedule(2,4),hook,name="r2");tr.run()
    assert snap["status"]=="training" and "checkpoint" not in snap
    crashed=tmp_path/"runs/delivery/crashed";crashed.mkdir(parents=True);write_json(crashed/"state.json",snap)
    teacher(workflow,tmp_path,monkeypatch)
    with pytest.raises(KeyError):run_cli(workflow,monkeypatch,"continue","--run",str(crashed))

def test_R3_stop_written_after_exit_is_ignored_by_continue(workflow,tmp_path,monkeypatch):
    def hook(n,tr):
        if n==3:write_control(tr.folder,"repair")
    tr,folder,_=fake_trainer(workflow,tmp_path,Schedule(2,4),hook,name="runs/delivery/r3");tr.run()
    run_cli(workflow,monkeypatch,"stop","--run",str(folder))
    teacher(workflow,tmp_path,monkeypatch);started=[]
    monkeypatch.setattr(workflow,"train",lambda a,f,s,pretrained=False:(started.append(a.start_completed),(s,0))[1])
    run_cli(workflow,monkeypatch,"continue","--run",str(folder))
    assert started==[3]

def test_R4_resume_can_be_repeated_resetting_the_counter_again(workflow,tmp_path,monkeypatch):
    run=promoted_run(tmp_path);teacher(workflow,tmp_path,monkeypatch);children=[]
    def fake_train(a,folder,s,pretrained=False):
        children.append((folder.name,a.start_completed));write_json(folder/"state.json",{"status":"awaiting_correction","completed_updates":700,"level":1});return s,700
    monkeypatch.setattr(workflow,"train",fake_train)
    run_cli(workflow,monkeypatch,"resume","--run",str(run));time.sleep(.01)
    run_cli(workflow,monkeypatch,"resume","--run",str(run))
    assert len(children)==2 and all(c[0].startswith("stage-2-") and c[1]==0 for c in children)

def test_R5_train_checkpoint_bypasses_user_stop_and_lineage(workflow,tmp_path,monkeypatch):
    src=tmp_path/"runs/delivery/stopped";src.mkdir(parents=True);pt=src/"model_1500.pt"
    torch.save({"iter":1500,"infos":dict(schema=SCHEMA,completed_updates=1500,level=0,cargo_mass=8.,mission_distance=2.,next_episode=9)},pt)
    write_json(src/"state.json",{"status":"stopped","user_stopped":True,"completed_updates":1500,"level":0,"checkpoint":str(pt)})
    write_json(tmp_path/"runs/delivery/curriculum-state.json",{"schema":SCHEMA,"unlocked_level":1})
    teacher(workflow,tmp_path,monkeypatch);seen=[]
    monkeypatch.setattr(workflow,"train",lambda a,f,s,pretrained=False:(seen.append((a.level,a.start_completed,a.migration,a.stage_entry,s)),(s,0))[1])
    run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"runs/delivery/fresh"),"--checkpoint",str(pt))
    run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"runs/delivery/fresh2"),"--stage","2","--checkpoint",str(pt))
    assert seen==[(0,None,None,None,pt),(1,None,None,None,pt)]

def test_R6_fully_resized_clip_is_marked_complete(workflow):
    frames=iter([np.zeros((1659,2880,3),np.uint8)]*4);rec=SimpleNamespace(_get_frame=lambda:next(frames))
    audit=workflow.install_canonical_frames(SimpleNamespace(video_recorders=[rec]))
    for _ in range(4):rec._get_frame()
    s=audit.summary(8,2,1200,4,(720,1280,3));assert s["frames_resized"]==4 and s["complete"] is True

def test_R7_standalone_evaluate_of_frozen_pt_can_never_promote(workflow,tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,"run_trial",fake_trial_factory(workflow))
    run,pt,freeze=frozen_checkpoint(tmp_path,10000,1);out=tmp_path/"runs/delivery/re-eval";out.mkdir(parents=True)
    report=workflow.evaluate(evaluation_args(1),pt,out/FULL_SWEEP,scope=FULL_SWEEP,freeze_path=freeze,completed=10000)
    assert report["gate_scope"]==FULL_SWEEP
    r=read_json(out/FULL_SWEEP/"visual-review.json");r.update(verdict="pass",reviewer="agent",evidence=["x"]);write_json(out/FULL_SWEEP/"visual-review.json",r)
    write_json(tmp_path/"runs/delivery/curriculum-state.json",{"schema":SCHEMA,"unlocked_level":1})
    run_cli(workflow,monkeypatch,"review","--run",str(out/FULL_SWEEP))
    g=read_json(out/FULL_SWEEP/"gate.json");assert g["passed"] is False and "frozen-checkpoint record" in g["evidence_reason"]

def test_R8_promotion_of_ancestor_with_stopped_descendant_dead_ends(workflow,tmp_path,monkeypatch):
    run,evidence,report=sweep_evidence(workflow,tmp_path);child=run/"continue-10000-1";child.mkdir()
    infos=dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=10200,level=1,recovery_attempts=1,cargo_mass=8.,mission_distance=2.,next_episode=77,master_seed=7)
    torch.save({"infos":infos,"iter":10200},child/"interrupt_10200.pt")
    write_json(child/"manifest.json",{"operation":"continue"});write_json(child/"lineage.json",{"operation":"continue"})
    write_json(child/"state.json",{"status":"awaiting_correction","level":1,"completed_updates":10200,"checkpoint":str(child/"interrupt_10200.pt")})
    write_json(tmp_path/"runs/delivery/active-run.json",{"run":str(child),"operation":"continue"})
    write_json(tmp_path/"runs/delivery/curriculum-state.json",{"schema":SCHEMA,"unlocked_level":1})
    write_json(run/"state.json",{"status":"awaiting_correction","completed_updates":10000,"level":1,"checkpoint":str(run/"model_10000.pt")})
    run_cli(workflow,monkeypatch,"promote","--run",str(evidence))
    assert read_json(tmp_path/"runs/delivery/curriculum-state.json")["unlocked_level"]==2 and not (child/"promotion-request.json").exists()
    teacher(workflow,tmp_path,monkeypatch);monkeypatch.setattr(workflow,"train",lambda *a,**k:pytest.fail("must not start"))
    for target in (run,child):
        with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(target))
```
