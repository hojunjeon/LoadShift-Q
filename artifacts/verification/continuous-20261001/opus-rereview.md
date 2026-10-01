# Opus re-review after the four Sonnet repairs (2026-10-01)

Reviewer: claude-opus-5-5, effort xhigh, read-only. Inputs: `opus-review.md`, `repair-{core,physics,ops,terrain}-result.md`, current diffs, the AGENTS.md re-read at the start of this session (it supersedes the earlier copy).
No edits to source, production state, automation, config, Git or `imgui.ini`; no delegation, GPU or production launch. Only this file was written. Throwaway repros lived in the system temp dir and were deleted.

Evidence levels: **INSPECT** (code reading, including pyglet 2.1.15 and Newton sources in the venv), **CPU** (pytest or a script run by me, CUDA hidden), **UNVERIFIED** (only a native/GPU run can prove it). Nothing here claims learned belly docking.

## Commands run (each once)

| Command | Result |
|---|---|
| `CUDA_VISIBLE_DEVICES= timeout 600 vendor/IsaacLab/.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider` | **152 passed** (34 s), includes the CPU-simulator tests `test_dock_alignment.py` and `test_cargo_physics_probe.py` |
| `CUDA_VISIBLE_DEVICES= timeout 420 … scripts/resource_probe.py --self-test` (fake GPU, fake children) | **35/35 passed** |
| My first-review R1-R8 repros (appendix of `opus-review.md`), unchanged, `timeout 180` | 7 now fail **for the right reason**: R1 the child regenerates `model_2` evidence; R2 state carries `checkpoint`; R3 "user-stopped run requires an explicit user resume"; R4 "already resumed into …stage-2-…"; R5 "train --checkpoint accepts only the official teacher"; R6 `complete False`; R8 failed only on my old fixture (it lacked the now-required `requested_by:"user"` unlock), so re-tested as N0. Old R7 still passes because it calls the inner `evaluate()` function directly with a non-canonical folder; the repair is in the CLI route, which core's `test_r7_*` exercises (CLI `evaluate` -> canonical `model_<N>/<scope>` -> `verify` 0 -> `review passed true`). |
| New repros N0-N3 (appendix), `timeout 180` | **4 passed**: N0 confirms the R8 fix; N1, N2, N3 reproduce the remaining defects below |

Production read-only: `continue-1500-…/state.json` `stopped`, `user_stopped true`, 1500; `control.json` `stop`; `curriculum-state.json` `unlocked_level 0`, `requested_by user`; `active-run.json` still the production run (mtime 10:07, before the repairs); `configs/` unmodified.

## Verdict

**Two remaining blockers (N1, N2), both small, both outside the stage-1 path.** All first-review blockers B1-B5, H1/H2 and M1-M5 are resolved at their root cause (table below). Remaining blockers:

- **N1** lets a second `resume` start a stage again after the human stopped the first stage child before its first update (human-only-stop invariant).
- **N2** stops renewing rough geometry once a 20 % replay batch draws stage 1 (flat), which also falsifies the documented 80/20 mix.

**Before stage-1 production (root-supervised)?** Neither N1 nor N2 blocks resuming stage 1 under root supervision once the user explicitly resumes. Both should be fixed before the heartbeat is allowed to promote into stage 2 unattended. Native behavior of the final code remains UNVERIFIED until root's GPU checks.

## First-review items: root cause resolved?

| ID | Verdict | How it is fixed (file:line) | Evidence |
|---|---|---|---|
| B1 skill route | **resolved** | AGENTS "승급·핸드오프"; SKILL steps 4-5 (`SKILL.md:40-41`); BELLY CLI block (`docs/BELLY_DOCKING_WORKFLOW.md:95-99`); launcher prompt (`gui_learning.ps1:488`): `awaiting_stage_change` is not an error, `resume --gui --run <resume_run>` via Detach, never continue/correct/train | INSPECT |
| B1 unlock timing | **resolved** | `promote` writes only a `pending` record (`delivery_workflow.py:1287`, `training_gate.py:469-476`); `resume` commits after a valid handoff and child folder (`:1354-1356`); `unlock_level` honors only `requested_by:user` or a committed full-sweep (`training_gate.py:458-467`) | CPU (core tests, N0) |
| B1 non-live newest descendant | **resolved** | `newest_same_stage_run` (`training_gate.py:385-402`) receives request + control (`:1279-1288`); `promotion_source` (`:1163-1171`) | CPU **N0**: stopped child gets the request, `resume --run <child>` starts stage 2 from `interrupt_10200.pt` at count 0, unlock 1->2 only at resume |
| B1 double resume | **mostly resolved** | `consumed_by` + refusal when the consumer made progress (`:1341-1343`, `training_gate.py:437-456`) | CPU old R4 now refused. **Gap: N1** |
| B2 stop after exit / late stop | **resolved** | `stop` stamps state when no process holds the lock (`:1255-1259`, `training_gate.py:185-192`); `recovery_metadata` and `resume` read `control.json` too (`training_gate.py:143-146,172-175`, `:1337`); `finish()` re-checks a late stop and uses the request validated at `poll()` from memory (`:1010`, `:1026-1033`, `:1049`) | CPU (old R3 refused; core race test) |
| B2 `train --checkpoint` | **resolved** | teacher only (`:1301-1302`); wrapper no longer forwards it | CPU (old R5 refused) |
| B3 crash recovery | **resolved** | every state publish carries the durable checkpoint, its own count, `restored_policy_count`, `rollback`, `lineage`, `pid` (`:876-886`); `freeze()` moves the pointer (`:950`); `crash_recovery` keeps the actual count and records `actual_count/restored_policy_count/lost_policy_updates` (`training_gate.py:152-170`); a state without a durable checkpoint is refused with guidance (`:1363`) | CPU (old R2; core R2 test). Edge: **N3** (low) |
| B4 missed evidence | **resolved** | `startup_evidence` scans the same-stage lineage for frozen pts with missing scopes (`:953-964`, `training_gate.py:404-427`), writes into each pt's own `model_<N>/<scope>`, refreshes the owner's index (`:976-979`, `:897-910`); CLI `evaluate` of a frozen pt targets the canonical folder and skips READY scopes (`:1317-1330`) | CPU (old R1 now generates; core R7 CLI test) |
| B5 native frame source | **resolved in code, runtime UNVERIFIED** | `WindowPin` restores min/max state, `set_size`, verifies `get_framebuffer_size()`, locks min = max, re-applied at every mission's env open (`:284-348`, `:396-399`), released in `evaluate`'s `finally` (`:678`); `complete` requires `frames_resized == 0` (`:264`); an incomplete clip raises before annotation, stays a FAILED partial and is retried, never READY (`:622-626`) | CPU (old R6 now `complete False`; core pin tests with stand-ins) |
| H1 smoke pointer | **resolved** | `prepare` and `refresh_index` skip the production pointer for smoke runs (`:731`, `:906`); probe restores only its own pointer | CPU |
| H2 probe exclusivity | **resolved** | preflight and between-probe gate (no foreign compute PID, idle util, baseline VRAM), holds `gpu.lock` across gaps, foreign PID in any sample -> `non_comparable`, drift ends as `invalid_drift` with report and samples preserved, asset + `build_asset.py` + `terrain_lookup.py` hashed | CPU self-test 35/35 (fake GPU only) |
| M1 source-start hashes | **resolved** | `provenance()` captured once in `_main` before lazy imports (`:42-62`, `:1233`); every record reuses it; `code_drift` reports later disk edits | CPU (core test) |
| M2 final stage | **resolved** | AGENTS + SKILL step 5 + BELLY: stage-9 passing sweep = curriculum completion, decision maintain, no `promote`, no stop; `promote` refuses at level 8 (`:1274`) | INSPECT |
| M3 docs routes | **resolved** | BELLY CLI block uses `<run>/model_<N>/full-sweep` and the printed `resume_run`; the `my-evaluation` sequence is gone | INSPECT |
| M4 pending visibility | **resolved** (minor gap below) | owner index refreshed; child index has `lineage_runs`/`lineage_latest_complete`; pointer carries the combined view | CPU (core tests) |
| M5 bootstrap failure | **resolved** (edge N3) | `run()` catches `Exception` around `prepare()`, writes recoverable `awaiting_correction` + `bootstrap_failed` state, re-raises (`:1086-1092`, `:1070-1084`) | CPU (core M5 test) |

## Remaining blockers

### N1. A second `resume` revives a stage child the human stopped before its first update
- Where: `scripts/delivery_workflow.py:1337` checks the human stop of the **source** run only; `:1341-1343` refuses a second resume only when the consumer `run_has_progress` (`training_gate.py:437-440`). A stage child stopped during startup (`abort_startup`, `:1078-1080`: `stopped`, `user_stopped`, count 0) has no progress, so `resume --run <source>` without `--resume-user-stop` starts the stage again in a new `stage-*` folder.
- Why it is reachable: the code deliberately allows a retry after a failed start, and a Detach startup check sees a stopped child as "exited early", so a heartbeat doing the documented retry takes exactly this path.
- Reproduction (CPU, **N1** in the appendix): `promoted_run`; first `resume` whose fake train writes `{"status":"stopped","user_stopped":true,"completed_updates":0}`; second `resume` with no flag -> two starts.
- Minimal fix: in `resume`, when `consumer` exists, also refuse if `human_stop(read_json(consumer/"state.json"), read_json(consumer/"control.json"))` unless `--resume-user-stop` (keep the no-progress retry for bootstrap failures only).

### N2. A rough-stage replay batch that draws stage 1 never rebuilds, so the "fresh random geometry" and 80/20 mix fail
- Where: `make_cfg` enables the synchronous batch only when the post-replay `cfg.level` is non-zero (`delivery_workflow.py:126-135`). The 20 % replay draw sends stage-2 batches to level 0 (flat), where `defer_rough_reset` stays False. `EpisodeEnv.step`'s non-deferred path (`:449-456`) resets natively and never calls `suspend/resume`.
- Consequence: the batch stays flat until the next evidence boundary or retry re-opens the env. A rough batch lasts until its longest world ends, at most 1200 control steps (about 37.5 updates), so about 13 batches fit between 500-update boundaries. The expected share of a stage-2 window spent flat is then about 60 % rather than 20 %. That is an estimate from the geometric first-flat draw, not a measurement.
- This contradicts `docs/BELLY_DOCKING_WORKFLOW.md:158` ("모든 세계가 종료된 뒤 새 seed의 … batch 지도를 다시 만든다", "현재 단계 80%, 이전 열린 단계 20%를 유지한다").
- Pre-existing pattern (HEAD keyed the rebuild on `cfg.level` too), but it is the "all-terminal fresh random geometry" behavior this round asked for. Stage 1 is unaffected; stage ≥3 replays to level ≥1 stay deferred.
- Reproduction (CPU, **N2**): (a) about 20 % of `random.Random(scenario_seed(…,"train")).random()<.2` draws replay; (b) a real `EpisodeEnv.step` with `deferred=False` and every world `done` for 50 steps never calls `suspend/resume` (episode counter 200, no rebuild).
- Minimal fix: key deferral on the stage, not the draw: `if args.level>0 and record_dir is None and not baseline: cfg.defer_rough_reset=True` (`:132`). The flat replay batch then also waits for all worlds and redraws. `DeliveryEnv` deferral, the marker lift (.02 at level 0) and `place_goals` (rough only) already handle level 0.

## Not blockers (fix when convenient)

- **N3 (low): rollback provenance lost on an early bootstrap failure.** `init_durable()` runs after the profile check (`:726` before `:730`). If `prepare()` fails before it, `durable_fields()` falls back with `lost_offset 0` (`:878`): state records `restored_policy_count = start` beside a non-null `rollback`, and `crash_recovery` then returns `rollback None`, dropping the earlier lost updates. Repro **N3**: start 523 with a 23-update rollback, profile-mismatch failure -> restored 523, next rollback `None`. Fix: set `lost_offset` from `args.rollback` in `__init__` (or call `init_durable` first).
- **Partial `EpisodeEnv.open()` failure leaks the simulation context.** If anything raises after `context.__enter__()` (for example the pin's `fit()` raising, or the physics audit), `is_open` stays False and nothing exits the context (`:369-399`, `:527-534`). The evidence attempt then fails and the training rebuild may fail too, ending as `awaiting_correction`. That is fail-closed, but it can loop if the pin raises every time. Fix: try/except in `open()` that closes the env and exits the context.
- **Canonical `evaluate` refreshes no index.** It also still creates an empty default `--run` folder (`:1231`). `verify` reads disk, so this is cosmetic.
- **Newton upstream PBO.** `viewer_gl.get_frame` allocates its PBO once at the first capture size and never reallocates on resize (`_invalidate_pbo` only on a device change). Evidence frames are pinned to 1280x720; the GUI preview (`:812`) reads the user-sized window and could overrun a PBO first allocated smaller. This is pre-existing and not part of this change; the preview is wrapped in try/except, but a CUDA fault is not.
- **Fresh `train` and the human stop.** A fresh non-smoke `train` from the teacher is not gated by another run's human stop. A per-run stop is the contract as written; a global stop flag was not requested.

## Root's integration concerns

**WindowPin `fit` logical size vs min/max = FRAME_SIZE: consistent, not a bug.**
- In pyglet 2.1.15 win32, `set_minimum_size/set_maximum_size` store raw values. `WM_GETMINMAXINFO` converts them with `_client_to_window_size_dpi`, which only adds the frame (`AdjustWindowRectExForDpi`) and applies no `scale`. So the track limits are physical client pixels in every `dpi_scaling` mode. Locking FRAME_SIZE (physical) matches the physical framebuffer that `get_framebuffer_size()` returns (`self._width/_height`). Locking the smaller logical size from `fit()` would be the bug, because it would pin the framebuffer to that many physical pixels.
- Under the default `dpi_scaling="platform"` (pyglet default; Newton does not change it), logical equals physical: `set_size(1280,720)` is exact and `fit()` never runs.
- `set_size` -> `SetWindowPos` delivers `WM_SIZE` synchronously, then `_on_internal_resize` -> Newton `_on_window_resize` -> `resize()` re-reads `get_framebuffer_size()` and rebuilds `_frame_fbo`, from which `get_frame` reads (INSPECT).

**Per-capture protection: per-mission pin plus per-frame audit, which fails closed.**
- The pin is re-applied at every mission's env open, not before every capture.
- A mid-mission user maximize, drag (prevented by the min = max track limits) or monitor DPI change (`WM_DPICHANGED` resizes the client in platform mode) changes the framebuffer size. Those frames are counted as resized, the mission raises "Recording incomplete", the attempt stays a FAILED partial and is retried; nothing gets READY.
- Whether Windows also caps a maximize by the max track size is UNVERIFIED; the audit covers it either way.
- Minimize keeps pyglet's size (`SIZE_MINIMIZED` does not update `_width`), so frames keep 1280x720. Whether their content is live or stale while minimized is UNVERIFIED and not detected by a size audit. This is an optional check, not a blocker.

**Rough absorbing rows: counts are not inflated; the costs below are real.**
- **Not inflated (INSPECT + core CPU test):**
  - history entries, `episode` and `Delivery/mission_success` use only the first terminal step of each world (`fresh = dones & ~previous`, `:466-476`), matching the rows `DeliveryEnv._reset_idx` snapshots (`delivery.py:381-390`);
  - the RSL logger gets `fresh` as its done mask and restarts its accumulators after a rebuild (`:789-794`);
  - `needs_correction` reads that same history;
  - terminal ±200 events are masked for waiting worlds (`delivery.py:155-160`) and their rewards zeroed (`:480`).
- **PPO effect (by design, state it in Trainlog when stage ≥2 trains):**
  - absorbing rows enter storage as held terminal obs, reward 0, `done=1`, `time_outs=False`, with the sampled action stored although zeros were applied;
  - the critic learns V(held)≈0; until it does, the actor gets advantage −V(held) on actions that had no effect (plus the entropy term);
  - the absorbing share of a rough batch is about 1 − mean episode length / longest episode length, roughly half if mean episodes are near 600 of 1200 steps (estimate).
- **Throughput:** the console `transitions_per_s` (`:815`) counts all 8192×32 rows including absorbing ones, so it overstates useful samples on rough stages (flat stage 1 unaffected); the per-batch global mesh rebuild cost stays unmeasured.
- **Episode logs:** IsaacLab per-term `Episode_Reward/*` appears only at the rebuild's native reset.
- No per-world mesh infrastructure is requested; these are ceilings, not defects.

## Category verdicts

| Category | Verdict |
|---|---|
| Continuous loop, 500n frozen pt + 2 fresh current-stage 2 m missions, 10000n + stages 1..current twice, generation only | PASS (INSPECT/CPU; native final code UNVERIFIED) |
| External judge only, 500 maintain/repair, 10000 maintain/repair/promote, stage-local counters | PASS |
| Promotion to newest non-live descendant, pending unlock, consumed handoff | PASS except **N1** |
| Human-only stop: stamp after exit, control-file stop, late-stop race, Ctrl+C/GUI | PASS except **N1** |
| Restart routes (continue/correct/resume; train teacher-only; smoke policy cannot seed production; locked-stage smoke only) | PASS |
| Recovery: actual_count vs restored_policy_count, rollback kinds, handoff lost updates | PASS (N3 edge, low) |
| Bootstrap failures recoverable from state | PASS (N3 edge, open() leak optional) |
| Pending evidence owner + child visibility, canonical standalone evaluate | PASS |
| Native framebuffer pin and fail-closed audit | PASS in code; runtime **UNVERIFIED** |
| Resource probe: exclusivity, drift preserving evidence, pointer, advisory only, fixed 8192 profile untouched | PASS (fake GPU only; no real measurement exists) |
| Source-start provenance | PASS |
| Final stage completion-maintain; docs command routes | PASS |
| Rough synchronous batch: absorbing zero-reward, no duplicate history, no truncation, timeout/done buffers, eval independent, GUI world, ground tensor + marker setter | PASS except **N2** (flat replay never rebuilds) and the documented ceilings above |
| `terrain_lookup.surface_heights` (indexed, bit-identical to the old scan, one batch query wired through `set_goal_ground_height`) | PASS (CPU tests; real-terrain cost UNVERIFIED) |
| Docking: success radius .25, tilt, touchdown .15, force 1800, fold, .5 s stop, 1 s hold unchanged; brake .15 -> .075 shared by phase entry and command; height potential on real ground peaking at PAD_BOTTOM .115 (audited against the asset); `cargo_motion` uses v_c − (v_COM + ω×r); 49-input layout and Adam shapes unchanged; no scripted pose or threshold weakening | PASS (INSPECT + CPU simulator tests) |
| Physical friction .08 vs old 1.0 documented; Trainlog only when production trains with it | PASS (docs); Trainlog is root's at the first production run |

## Limits / UNVERIFIED (root GPU)

- The window pin on this display, real 1280x720 clips, and the behavior when a mission is minimized.
- 8192-world: evidence suspend/rebuild cycles, VRAM over many cycles, rough-batch mesh rebuild cost, absorbing-row share, and the new per-step `cargo_relative_velocity` tensor ops.
- Policy behavior with the .075 m stop (overshoot/dither at the boundary) and with the changed rewards. The training-only near-goal start (.1 m) now begins outside the stop radius.
- A real controller turn and Detach job survival under the Codex desktop job (unchanged from the first review).
- No resource-probe GPU result exists; the recommendation stays pending root's measurement.

## Appendix: new CPU repros (N1-N3; N0 is the passing R8-fix check)

Same fixture module as before (`tests/test_continuous_pipeline.py`); run with `CUDA_VISIBLE_DEVICES= timeout 180 python -m pytest <file> -q -p no:cacheprovider --rootdir <dir>`. Each passing test demonstrates the defect.

```python
import json,random,sys,time
from pathlib import Path
from types import SimpleNamespace
import pytest,torch
REPO=Path(r"C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q")
sys.path.insert(0,str(REPO/"tests"))
from test_continuous_pipeline import fake_trainer,run_cli,promoted_run,teacher_file,Schedule
from loadshift_q.training_gate import read_json,write_json,crash_recovery,scenario_seed

@pytest.fixture
def workflow(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(REPO/"scripts"))
    import delivery_workflow as module
    monkeypatch.setattr(module,"ROOT",tmp_path);(tmp_path/"runs/delivery").mkdir(parents=True)
    return module

def test_N1_second_resume_bypasses_a_stage_child_stopped_by_the_user_before_its_first_update(workflow,tmp_path,monkeypatch):
    run=promoted_run(tmp_path);teacher_file(workflow,tmp_path,monkeypatch);starts=[]
    def first(a,f,s,pretrained=False):  # the user presses GUI save-stop while the new stage is still starting (abort_startup)
        starts.append(f.name);write_json(f/"state.json",{"status":"stopped","user_stopped":True,"completed_updates":0,"level":1,"checkpoint":str(s)});return s,0
    monkeypatch.setattr(workflow,"train",first)
    run_cli(workflow,monkeypatch,"resume","--run",str(run))
    time.sleep(.01)
    run_cli(workflow,monkeypatch,"resume","--run",str(run))     # no --resume-user-stop
    assert len(starts)==2                                        # a second stage-2 run started although the first one is user-stopped

def test_N2_a_rough_batch_that_replays_flat_never_rebuilds(workflow,monkeypatch):
    draws=[random.Random(scenario_seed(20260930,e*8192,"train")).random()<.2 for e in range(2000)]
    assert .17<sum(draws)/len(draws)<.23                         # ~20% of stage-2 batches replay level 0 (make_cfg:126-128), defer stays False
    env=workflow.EpisodeEnv.__new__(workflow.EpisodeEnv)
    env.args=SimpleNamespace(gui=False);env.deferred=False;env.history=[];env.episode=0;env.scenario={}
    calls=[];env.suspend=lambda *a,**k:calls.append("suspend");env.resume=lambda *a,**k:calls.append("resume")
    env.env=SimpleNamespace(last_episodes=[{"arrived":False,"cargo_lost":False}],sim=SimpleNamespace(visualizers=[]))
    env.wrapped=SimpleNamespace(step=lambda a:({"policy":torch.zeros(4,1)},torch.zeros(4),torch.ones(4,dtype=torch.long),{"log":{}}))
    for _ in range(50):env.step(torch.zeros(4,12))
    assert calls==[] and env.episode==200                         # no fresh rough map until an evidence boundary suspends the batch

def test_N3_bootstrap_failure_before_init_durable_drops_the_recorded_rollback(workflow,tmp_path):
    rollback={"kind":"crash-rollback","actual_count":523,"restored_policy_count":500,"lost_policy_updates":23,"checkpoint":"x"}
    trainer,folder,_=fake_trainer(workflow,tmp_path,Schedule(2,4),start=523,mode="continue",rollback=rollback)
    def boom(self=trainer):raise ValueError("Frozen training profile changed; restore the saved profile before recovery")
    trainer.prepare=boom
    with pytest.raises(ValueError):trainer.run()
    state=read_json(folder/"state.json")
    assert state["bootstrap_failed"] and state["rollback"]==rollback and state["restored_policy_count"]==523   # should be 500
    assert crash_recovery(state)["rollback"] is None                                                          # the 23 lost updates vanish
```
