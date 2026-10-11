# Opus final targeted review: five final repairs (2026-10-01)

Reviewer: claude-opus-5-5, effort xhigh, read-only. Inputs: current `AGENTS.md`, `final-repair-prompt.txt`, `final-repair-result.md`, my `opus-rereview.md` (N1, N2, N3, partial `open()`, PBO), the final diff of `scripts/delivery_workflow.py` (sha256 `b13a7fa7251d2471…`, 1451 lines) and its tests.

Constraints held: no source, state, pointer, config, automation, Git or `imgui.ini` edits; no delegation, GPU or production. Only this file was written. Throwaway repros lived in the system temp dir and were deleted. `training_gate.py` (`c5f4d3e0…`), `delivery.py` (`c6b3e238…`) and `docking.py` (`6c8c6188…`) are unchanged since my re-review. The vendor Newton/pyglet files were last modified 2026-09-30 (not edited).

Evidence levels: **INSPECT** (code reading, including installed Newton/pyglet), **CPU** (pytest run by me, CUDA hidden), **UNVERIFIED** (needs root's native run).

## Commands (each once)

| Command | Result |
|---|---|
| `CUDA_VISIBLE_DEVICES= timeout 300 vendor/IsaacLab/.venv/Scripts/python.exe -m pytest tests/test_training_gate.py tests/test_continuous_pipeline.py tests/test_checkpoint_workflow.py -q -p no:cacheprovider` | **103 passed** (11.3 s) |
| Three new throwaway repros (appendix), `timeout 180` | **3 passed**: my original N1 repro is now refused (one start); my original N3 repro now keeps actual 523 / restored 500 / lost 23 through state and `crash_recovery`; the N1 explicit-retry lineage nuance **reproduces** (see Remaining gap) |

I did not re-run the full tree: only `delivery_workflow.py` and its test changed, and the physics/terrain tests do not import the workflow. The established 152-test and fake-35 resource-probe results stand. No changed-path regression showed up that would warrant a full run.

## Verdict

**All five fixes are correct at the shared root cause and wired into every owned caller.** No blocker for root's planned native checks (final GUI capture/resume, stage-2 redraw, resource comparison).

**One small requirement gap remains (N1 lineage nuance):**
- It is reachable, but no PPO work, count, weights, seed, mass or evidence is lost.
- Only the next-episode index of a zero-update stage run is reverted on an explicit retry.
- Fix it before the heartbeat is unpaused (one line, below).

## The five fixes

### 1. N1: a zero-progress, human-stopped consumer is never restarted implicitly. PASS
- `resume` checks the consumer's progress first and refuses any consumer with a completed update, flag or not (`delivery_workflow.py:1386-1388`). It then refuses a zero-progress consumer whose **state or `control.json`** is a human stop unless `--resume-user-stop` is given, and names the consumer (`:1389-1393`, using the shared `human_stop`).
- Both entry points are covered:
  - `resume --run <source>`;
  - `resume --run <stage-child>`, which `promotion_source` resolves back to the source holding the request (stage-* folders are not same-stage descendants).
- A zero-progress consumer that is not human-stopped (bootstrap failure) is still retried without a flag.
- An explicit retry moves `consumed_by` and keeps the earlier consumer in `previous_consumers` (`mark_consumed`, `:1404`); the curriculum is re-committed by the new child.
- Evidence: CPU. My unchanged original repro (`len(starts)==2`) now exits with the refusal and one start. Core's tests cover the control-only stop, the bootstrap-failure retry, and a stopped run with progress that is refused even with the flag.

### 2. N2: synchronized batches follow the requested stage. PASS
- `make_cfg` defers when `args.level>0 and record_dir is None and not baseline` (`:130-137`), after the replay draw (`:126-128`). A stage-2 batch whose replay drew stage 1 is now deferred, waits for every world, and its rebuild calls `make_cfg` again with `scenario_seed(master, advanced episode, "train")`. That redraws both the seed and the stage mix.
- Stage 1 never defers. Evidence and baseline envs (`record_dir` / `baseline`) stay native. The missing-contract `RuntimeError` applies to stages ≥2 only.
- `DeliveryEnv` handles a deferred level-0 batch:
  - `_reset_idx` keys on the cfg flag;
  - the marker lift is .02 at level 0;
  - `place_goals` and the terrain-origin copy run only for `cfg.level`;
  - the ground tensor stays at the env origin.
- Evidence: INSPECT, plus core's tests that drive the **real** `make_cfg` with a forced replay seed (flat-replay `(level 0, defer True)`; stage 1 `(0, False)` across seeds; evidence/baseline `(1, False)`) and a real `open/step/absorb` all-terminal redraw to a rough batch with no early `done` for healthy worlds.
- Per root's note, 80/20 is the per-batch draw probability. Each batch now redraws, so a flat draw no longer persists. My earlier "about 60 % flat" figure described the old sticky behavior and no longer applies.

### 3. N3: an early profile failure keeps actual 523 / restored 500 / lost 23. PASS
- `Trainer.__init__` calls `init_durable()` before anything that can fail (`:758`), so `lost_offset` comes from `args.rollback` and `restored = start - lost` (`:904-907`).
- `prepare()` refreshes it later with the real file count (`:771`).
- The `durable_fields()` fallback that reported `restored = start` is gone (`:921-925`).
- Evidence: CPU. My original N3 repro (profile-mismatch failure before the durable record) now yields state `completed 523`, `restored_policy_count 500`, and `crash_recovery` → `rollback {actual 523, restored 500, lost 23}`. Core's test runs the real `prepare()`.
- Limit: `checkpoint_sha256` / `checkpoint_completed_updates` are null for such an early failure (the file was never read); recovery does not use them.

### 4. Partial `EpisodeEnv.open()` failure: cleanup, single exit, original exception. PASS
- `open()` clears `env/wrapped`, enters the context, sets `entered`, then runs the former body as `build(cfg)` under `try/except BaseException`. On failure it calls `close()` and re-raises the original; a cleanup error is printed, never raised over it (`:386-400`).
- `close()` returns unless `entered`, clears it first, closes the env only if it exists, and exits the context in `finally` (`:562-575`). That makes it single-exit, idempotent, and safe after a failed open.
- The successful-close order is unchanged, and the context now exits even if `env.close()` raises.
- Callers: `resume()` / absorb rebuild / `run_trial` (constructor failure, so the `finally` never sees an unassigned `env`) / `Trainer.close()`. `late_stop()` reads `env.env` via `getattr`. All are consistent.
- Evidence: INSPECT, plus core's stand-in-context tests (5 failure points, failing cleanup, idempotent close).
- Limit: a `KeyboardInterrupt` raised inside the cleanup itself propagates.

### 5. Shared PBO size guard before every owned `get_frame` caller. PASS
- `guard_capture(viewer)` (`:230-244`) frees Newton's PBO via `renderer._make_current()` + the no-argument `ViewerGL._invalidate_pbo()` only when a PBO exists and the framebuffer size differs from the size it last recorded (or the PBO's origin is unknown, once). It then records the size.
- Owned callers:
  - the evidence video wrapper (`FrameAudit.wrap` capture, `:264`, before `original()`);
  - the GUI preview (`Trainer.gui_preview`, `:855-861`, called from `commit`, `:850`).
- There are no other owned `get_frame` callers. Vendor sources are not edited.
- Invalidation between reads is safe: `get_frame` unmaps the CUDA PBO at the end of every read (`viewer_gl.py:1853-1855`).
- Fail-closed is preserved:
  - a guard error inside a clip propagates and fails the mission (FAILED partial, retried); in the preview it is a reported skip;
  - `FrameAudit` still requires `frames_resized == 0`, and an incomplete clip never gets READY.
- **Correction to my re-review:** installed Newton already frees the PBO on window resize events. `ViewerGL.on_resize` is registered via `renderer.register_resize` (`viewer_gl.py:264`) and calls `_invalidate_pbo()` (`:2129`). `_screen_width/_screen_height` change only in `RendererGL.resize()` (`opengl.py:1412`), which runs only inside `_on_window_resize` before those callbacks. So "never reallocated except on device change" was wrong, and the guard is defense in depth rather than a fix for an observed overrun path. It is harmless: at most one extra reallocation for a PBO of unknown origin.

## Remaining gap: N1 explicit retry reverts a zero-update stage run's later episode index

**Reachable:**
- A stage run started by `resume` is stopped by Ctrl+C or a closed window during its first rollout, before update 1 completes (about 32 control steps). `run()` catches it and `restore()` reverts to the initial weights.
- `finish()` then saves `interrupt_0.pt` (count 0, `:1080-1084`) with state `stopped`, `user_stopped`, and `next_episode`/`lineage.next_episode` advanced by the episodes that finished in that partial rollout.
- A GUI save-stop is not affected: it is polled only after an update completes, so it leaves progress 1 and is refused.
- The same applies to a hard crash in that window: the retry needs no flag because the run is not human-stopped.

**Handler:**
- The explicit `resume --resume-user-stop` retry takes `args.episode_start = handoff["lineage"]["next_episode"]` (`:1399`).
- Seed, mass and distance are identical (same handoff), and so are weights and optimizer (the stopped run's start policy) and the count (0). Only the next-episode index reverts.
- Consequence: the first few training scenario seeds repeat those of the discarded partial rollout.
- No completed PPO work, evidence or stage count is affected. It still contradicts AGENTS.md's rule to preserve the episode lineage on restarts, which root explicitly asked about.

**Repro:** CPU, appendix `test_N1_nuance…`. The child records `next_episode 68` (handoff 28); the explicit retry starts at 28.

**Minimal fix:** when retrying a zero-progress consumer, set `args.episode_start = max(lineage["next_episode"], int(consumer state ["lineage"]["next_episode"] or ["next_episode"]))`. Keep everything else from the handoff and record the consumer's value in the new manifest.

## Native scope still UNVERIFIED (root's runs)

Root's earlier native results are pre-final-code identity:
- stage 1, 16 worlds: the same PID continued across boundaries 2/4 to update 5, 3 READY sets, 6 full clips at source 1280x720 with zero resize/missing and distinct seeds, no pointer write;
- stage 2, actual 50 updates: exposed N2.

Not yet proven on the final code:
- **Window pin + audit:** pinned 1280x720 evidence clips on this display; a resized GUI preview (small → large → same) with the guard; the behavior while minimized.
- **N2 at stage 2:** a flat-replay batch waiting and then redrawing to a fresh seed/stage at 16 and 8192 worlds; absorbing-row share; global rebuild cost.
- **Partial open:** a forced native `open()` failure leaving no live Isaac Lab context or singleton.
- **Resume path:** final `resume` and handoff consumption on a real run.
- **8192 vs 12288:** the advisory resource comparison with source-fixed hashes. The fixed 8192 profile stays until root selects.
- **Policy behavior:** under the .075 m stop and the changed rewards; no learned belly-docking success is claimed.
- **Production and heartbeat:** both stay user-stopped and paused.

## Appendix: CPU repros (run with `CUDA_VISIBLE_DEVICES= timeout 180 python -m pytest <file> -q -p no:cacheprovider --rootdir <dir>`)

```python
import sys,time
from pathlib import Path
import pytest
REPO=Path(r"C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q")
sys.path.insert(0,str(REPO/"tests"))
from test_continuous_pipeline import fake_trainer,run_cli,promoted_run,teacher_file,Schedule
from loadshift_q.training_gate import read_json,write_json,crash_recovery

@pytest.fixture
def workflow(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(REPO/"scripts"))
    import delivery_workflow as module
    monkeypatch.setattr(module,"ROOT",tmp_path);(tmp_path/"runs/delivery").mkdir(parents=True)
    return module

def test_old_N1_is_now_refused(workflow,tmp_path,monkeypatch):
    run=promoted_run(tmp_path);teacher_file(workflow,tmp_path,monkeypatch);starts=[]
    def first(a,f,s,pretrained=False):
        starts.append(f.name);write_json(f/"state.json",{"status":"stopped","user_stopped":True,"completed_updates":0,"level":1,"checkpoint":str(s)});return s,0
    monkeypatch.setattr(workflow,"train",first)
    run_cli(workflow,monkeypatch,"resume","--run",str(run));time.sleep(.01)
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(run))
    assert len(starts)==1

def test_N1_nuance_explicit_retry_reverts_a_zero_update_childs_later_episode(workflow,tmp_path,monkeypatch):
    # Ctrl+C / window close during the first rollout of a new stage: finish() saves interrupt_0.pt, count 0, user_stopped, next_episode advanced.
    run=promoted_run(tmp_path);teacher_file(workflow,tmp_path,monkeypatch);seen=[]
    def first(a,f,s,pretrained=False):
        seen.append(a.episode_start)
        write_json(f/"state.json",{"status":"stopped","user_stopped":True,"completed_updates":0,"level":1,"checkpoint":str(s),"next_episode":a.episode_start+40,
            "lineage":{"level":1,"cargo_mass":a.cargo_mass,"mission_distance":a.distance,"master_seed":a.seed,"recovery_attempts":0,"next_episode":a.episode_start+40}});return s,0
    monkeypatch.setattr(workflow,"train",first)
    run_cli(workflow,monkeypatch,"resume","--run",str(run));time.sleep(.01)
    run_cli(workflow,monkeypatch,"resume","--run",str(run),"--resume-user-stop")
    assert seen==[28,28]          # the retry restarts at the handoff's episode 28, not the child's recorded 68

def test_old_N3_now_keeps_the_rollback(workflow,tmp_path):
    rollback={"kind":"crash-rollback","actual_count":523,"restored_policy_count":500,"lost_policy_updates":23,"checkpoint":"x"}
    trainer,folder,_=fake_trainer(workflow,tmp_path,Schedule(2,4),start=523,mode="continue",rollback=rollback)
    def boom(self=trainer):raise ValueError("Frozen training profile changed; restore the saved profile before recovery")
    trainer.prepare=boom
    with pytest.raises(ValueError):trainer.run()
    state=read_json(folder/"state.json")
    assert state["bootstrap_failed"] and state["completed_updates"]==523 and state["restored_policy_count"]==500
    r=crash_recovery(state)["rollback"];assert (r["actual_count"],r["restored_policy_count"],r["lost_policy_updates"])==(523,500,23)
```
