# Final repair result: N1, N2, N3, partial `open()` cleanup, capture buffer guard

Written 2026-10-01 on branch `codex/belly-docking-curriculum` by claude-sonnet-5-5 (effort max) through `claude -p`, after `AGENTS.md`, `opus-rereview.md`, `final-repair-prompt.txt` and a read of the callers named below.

Constraints kept: no GPU and no simulator; no change to the production run, pointer, curriculum, config, automation or `imgui.ini`; no Git, worktree or delegation; thresholds, reward weights, the frozen 8192 profile and `training_gate.py` untouched (its hash is still `c5f4d3e01a52a245`). Only `scripts/delivery_workflow.py` and `tests/test_continuous_pipeline.py` changed. Docs and skills were not touched. Deferred as asked: the cosmetic standalone `evaluate` empty folder and index item, a global user-stop latch, per-world mesh work, goal-observation widening.

Evidence levels: **CPU-test** (pytest; native modules replaced by stand-ins, the workflow code itself is real), **INSPECT** (installed pyglet 2.1.15 / Newton source), **UNVERIFIED** (needs root's native run).

## Result

All five items are implemented, and each has CPU tests that fail when the fix is reverted (section 8). Affected tests: **103 passed** in 8.3 s (`test_training_gate.py`, `test_continuous_pipeline.py`, `test_checkpoint_workflow.py`; 18 of them are new). Nothing here has run natively.

| # | Item | Change (`scripts/delivery_workflow.py`) | New tests |
|---|---|---|---|
| 1 | N1 second `resume` revived a user-stopped stage run | `resume` refuses when the consumed stage run is `human_stop(state or control.json)` and no `--resume-user-stop`, naming the consumer | 4 |
| 2 | N2 flat replay batch never rebuilt | `make_cfg` defers on `args.level > 0` (requested stage), not the post-replay `cfg.level` | 3 |
| 3 | N3 rollback lost on an early failed start | `Trainer.__init__` calls `init_durable()`; the `durable_fields()` fallback that reported `restored = start` is gone | 1 |
| 4 | Partial `EpisodeEnv.open()` leaked the context | `open()` = setup + enter + guarded `build(cfg)`; `close()` releases what exists, once | 3 (7 cases) |
| 5 | Newton capture buffer vs framebuffer size | `guard_capture(viewer)` runs before the video reader and the GUI preview read a frame | 3 |

## 1. N1: a stopped stage run is not revived through its parent

`resume` kept its progress check (`run_has_progress(consumer)` refuses a consumer that completed any update, with or without `--resume-user-stop`) and gained one check after it: a zero-progress consumer whose state **or** `control.json` is a human stop is refused unless the user explicitly resumes. The message names the consumer (`The stage run <path> that consumed this handoff was stopped by the user before its first update; ...`). A zero-progress consumer that is **not** human-stopped (a bootstrap failure) is still retried without a flag.

With `--resume-user-stop` the retry is the documented recovery and the consumed handoff is preserved: `consumed_by` moves to the new child, the old one is appended to `previous_consumers`, and `lineage`, `stage_counter`, `start`, `certified`, `rollback`, `from_level`, `to_level` are exactly what they were (the new start receives the same `episode_start`, `seed`, `cargo_mass`, `stage_entry`, count 0). The curriculum is re-committed by the new child; the earlier record stays under `previous`.

Tests:
- `test_n1_a_stage_run_the_user_stopped_before_its_first_update_is_not_revived_by_a_second_resume`: the Opus N1 repro with its fake `train` unchanged (`stopped`, `user_stopped`, count 0). The Opus assertion `len(starts)==2` is now `len(starts)==1` plus a refusal naming the consumer, asked through the parent and through the stage run's own folder; handoff and curriculum are byte-identical after the refusals; then the explicit retry and the preserved-lineage assertions above.
- `test_n1_a_control_file_stop_on_the_stage_run_is_honored_the_same_way`: state `starting`, stop only in `control.json`.
- `test_n1_a_start_that_failed_without_any_stop_may_still_be_retried`: `bootstrap_failed`, no stop, second `resume` needs no flag.
- `test_n1_progress_of_a_stopped_stage_run_is_never_hidden_by_an_explicit_resume`: count 7, stopped: refused with and without the flag.

Exact limit: a stage run stopped before its first update cannot be recovered with `continue` (checked with `recovery_metadata`: "Recovery state/count/level does not match saved checkpoint", because its only checkpoint is the previous stage's policy). The explicit `resume --run <source> --resume-user-stop` is therefore the only way back, which is what the refusal message says. I did not change `continue`. The skill and docs say a second `resume` is refused naming the existing child; that stays true, with this nuance for a zero-progress, non-human start failure.

## 2. N2: synchronized batches follow the requested stage

`make_cfg` sets `defer_rough_reset` when `args.level > 0 and record_dir is None and not baseline`. A stage-2 batch whose 20 % replay draw gave stage 1 (flat) now waits for every world, then `open()` is called again with the seed of the advanced episode counter, which redraws the replay mix and builds a fresh map. Stage 1 batches, evidence worlds and baseline worlds stay native. The missing-field `RuntimeError` is kept (stage ≥ 2 only). `DeliveryEnv` already handled level 0 (`_reset_idx` keys on the cfg flag, the marker lift is .02 at level 0, `place_goals` runs only for rough builds).

Tests (the real `make_cfg`, `EpisodeEnv.open/step/absorb/suspend/resume/close`; stand-in modules for Isaac Lab, the terrain configs, `pxr`, the env and its wrapper):
- `test_n2_make_cfg_defers_by_the_requested_stage_so_a_flat_replay_batch_waits_too`: forced replay seed gives `level 0` and `defer True` (was False); a non-replay draw is rough and deferred; stage 3 replaying to stage 1 or 2 is deferred either way; stage 1 never defers (several seeds, including replay-shaped ones); evidence and baseline worlds do not defer at a rough stage; a physics config without the field raises for stage 2 and not for stage 1.
- `test_n2_a_flat_replay_batch_waits_for_every_world_and_the_rebuild_redraws_seed_and_stage_mix`: master seed chosen so batch 1 is a flat replay and batch 2 (after four finished worlds) is rough. Batch 1: `level 0`, `family flat`, deferred. Three scripted steps (one world fell, two finished) never rebuild and the healthy world's `done` stays 0. The step where the last world finishes gives exactly `enter, env-close, exit, enter`; batch 2 uses `scenario_seed(master, 4, "train")`, is rough and deferred, its goals are placed through `set_goal_ground_height`, its terrain hash differs from `flat-plane`, `episodes.jsonl` logs levels `[0, 1]`, and the next step runs with nobody waiting.
- `test_n2_stage_one_evidence_and_baseline_worlds_stay_native`: six all-terminal steps at stage 1 reset natively (24 episodes counted, no `exit`); rough evidence and baseline envs are not deferred.

Exact limits: stand-ins only. The rough branch of `make_cfg`/`open()` ran against a generic terrain-config object and a flat fake mesh, so terrain contents are not real. Native flat deferral at 8192 worlds is unmeasured. A flat replay batch now lasts as long as its longest world (at most 1200 control steps, about 37.5 updates), the same ceiling a rough batch has; the resulting share of flat versus rough time per window was not measured.

## 3. N3: the rollback survives an early failed start

`Trainer.__init__` now calls `init_durable()` right after its attributes exist, so `lost_offset` comes from `args.rollback` and `restored = start_completed - lost` is in place before any step that can fail (`torch.load`, the frozen-profile check, the pointer write). `prepare()` still calls `init_durable(raw_count)` later with the real file count and hash. `durable_fields()` lost its `self.durable or {...}` fallback, the path that reported `restored = start` and dropped the loss.

Test: `test_n3_a_failure_before_the_durable_record_keeps_the_rollback_in_state_and_in_the_next_recovery` runs the real `prepare()` (native pieces stubbed) on a source saved under another frozen profile, with `start_completed 523` and a 23-update rollback. The profile check raises first. State: `bootstrap_failed`, `completed_updates 523`, `restored_policy_count 500`, `rollback` and `lineage.rollback` intact. Then `continue --run` gives `start_completed 523`, `episode_start 900`, `rollback {bootstrap-rollback, actual 523, restored 500, lost 23}`, not `restored 523` and not `None`.

Exact limit: for such an early failure `checkpoint_completed_updates` and `checkpoint_sha256` are `null` (the file was not read or hashed yet); recovery does not use them. `restored_policy_count` trusts `args.rollback`, which a crash recovery computes from the state it recovered.

## 4. `EpisodeEnv.open()` cleans up after itself

`open()` resets `self.env` and `self.wrapped` to `None`, creates and enters the context, sets `entered`, and runs the unchanged former body (moved verbatim into `build(cfg)`) inside `try`. On any `BaseException` it calls `close()` (whatever was created is closed, the context exits once) and re-raises the original error; an error inside that cleanup is printed to stderr, never raised over the original. `close()` returns at once unless `entered`; it closes the environment only if one exists and exits the context in a `finally`. The successful path keeps its order (UI callbacks, `visualizers.clear()`, `env.close()`, `context.__exit__`), and a second `close()` does nothing. `entered` is a class default, so partly built objects are safe.

Tests (stand-in context, env, wrapper and pin):
- `test_a_failed_open_closes_what_it_created_and_exits_the_context_once` (5 cases): context enter fails (log `[]`), env constructor fails (`enter, exit`), the rough-batch contract audit fails, the wrapper fails, the window pin fails (each `enter, env-close, exit`); the caller always sees the original error and exactly one environment close where one existed.
- `test_a_failing_cleanup_never_masks_the_original_error_and_the_context_still_exits_once`: `env.close()` itself raises during cleanup; the wrapper error still surfaces, `exit` still happens once, stderr says the cleanup also failed.
- `test_close_is_unchanged_on_success_idempotent_and_safe_after_a_failed_resume`: open, suspend, close, close, resume, close, close is `enter, env-close, exit` twice; a rebuild that fails after the context was entered logs `enter, exit` only, the first environment is not closed again, and `env.env is None` afterwards.

Exact limits: stand-ins only; whether Isaac Lab's singletons are fully cleared after a native constructor that fails halfway rests on `context.__exit__`, not checked here. A `KeyboardInterrupt` raised inside the cleanup propagates. After a failed `open()` the `EpisodeEnv.env` attribute is `None`; a failed rebuild ends the run through `finish()`, whose `Trainer.late_stop()` reads it with `getattr`, and `Trainer.close()` is safe on it. Nothing else reads it afterwards.

## 5. The capture buffer follows the framebuffer, for every owned reader

Installed Newton (read, not edited): `ViewerGL._invalidate_pbo(self)` takes **no arguments** (it is a viewer method, not a renderer method), clears `_wp_pbo` and `_pbo_host_buffer`, calls `glDeleteBuffers(_pbo)` and sets `_pbo = None`, so the GL context must be current; `RendererGL._make_current()` does that and ignores a closed window. `get_frame` allocates `_pbo` only when it is `None`, at `renderer._screen_width x _screen_height x 3`, and maps that many bytes on the CUDA path. Newton's own `ViewerGL.on_resize` (registered with `renderer.register_resize`) already calls `_invalidate_pbo()` when a resize event is delivered, so the stale-buffer case is a size change that does not arrive through that callback; the guard closes that gap and, as the task asks, runs before the read.

`guard_capture(viewer)` compares the current framebuffer size with the size the buffer was last made for (kept on the viewer as `_loadshift_capture_size`). If a buffer exists and the size differs, or its size is unknown, it makes the GL context current and calls `_invalidate_pbo()`, so the next `get_frame` allocates at the new size; then it records the size. It returns whether it freed a buffer. `guard_shared_capture()` applies it to `_shared_visualizer._viewer` (a no-op when there is none). Both owned readers use it before reading: the video wrapper in `FrameAudit.wrap` (every captured frame, before `original()`), and the new `Trainer.gui_preview()` that `commit()` calls on the first update and every 50th (the former inline preview code, plus the guard, still wrapped in a reported try/except). A viewer that cannot be guarded raises inside the clip (fail closed, retried) and is a reported skip for the preview, never a silent unguarded read. The pin and the frame audit are unchanged and still fail closed.

Tests (a stand-in viewer with Newton's lazy allocation that raises "PBO overrun" when a read exceeds it):
- `test_the_capture_guard_frees_the_buffer_when_the_framebuffer_size_changed_and_only_then`: unguarded small to large overruns; guarded: first capture nothing to free, same size kept, small to large freed with `context, free` before the read and reallocated, large to same untouched, large to small freed, a buffer of unknown origin renewed exactly once.
- `test_the_video_and_gui_preview_readers_both_guard_the_shared_viewer_before_reading`: evidence at 1280x720, preview at 2880x1659, preview again (same), video again at 1280x720: every size change frees before the read, the preview PNG has the new size, an unpinned size mid-clip is counted as resized and the clip is `complete False`, and a broken viewer fails the clip and skips the preview.
- `test_commit_takes_the_gui_preview_on_the_first_update_and_every_fiftieth_only_with_the_gui`: `commit()` calls `gui_preview` at updates 1, 50, 100 and not with the GUI off.

Exact limits: the guard runs before the video reader's render cycle (`render_rgb_array` renders, then reads); a size change landing inside that cycle is covered only by Newton's own resize callback. I cannot say natively whether a size change without that callback occurs; root's resized-preview run decides. The remembered size is a private attribute on a third-party object. The stand-in models Newton's allocation rule, it is not Newton.

## 6. Files

| File | Lines | sha256 (16) |
|---|---|---|
| `scripts/delivery_workflow.py` | 1451 | `b13a7fa7251d2471` |
| `tests/test_continuous_pipeline.py` | 1686 | `f8680322801371d3` |
| `src/loadshift_q/training_gate.py` (unchanged) | 580 | `c5f4d3e01a52a245` |

## 7. Checks run

- `python -m ruff check --no-cache --select F,E9` on the workflow, the gate and the test file: clean.
- `pytest tests/test_training_gate.py tests/test_continuous_pipeline.py tests/test_checkpoint_workflow.py`: **103 passed** (8.3 s), run once after the last change.
- No full-tree run: the physics and terrain tests do not import the workflow (the last full run before this repair was 152 passed).

## 8. Revert check (six runs, one per fix, not a sweep)

Each fix was reverted alone, only its tests were run (120 s timeout), and the file was restored byte-for-byte with its hash asserted. All were caught: N1 (2 tests fail), N2 (2), N3 (1), N4 (5 of 6 cases fail; the passing one is "context never entered", which needs no cleanup), N5 video reader without the guard (1), N5 preview without the guard (1). The restored file hash is `b13a7fa7251d2471`.

## 9. For root

- Native proof still needed for items 2, 4 and 5: a flat replay batch at stage 2 waiting and redrawing at 8192 worlds, a forced `open()` failure leaving no live context, and the resized GUI preview (small, large, same) plus the 1280x720 evidence clips on this display.
- The documented recovery for a user-stopped stage run is now only `resume --run <source> --resume-user-stop` after an explicit human resume; `continue` cannot take it (section 1).
- Trainlog: item 2 changes which batches are synchronized for stages 2-9 (the flat replay share now waits and redraws like the rough ones); items 1, 3, 4, 5 are workflow mechanics with no training effect.
- Not done: optional benchmarks, a mutation sweep, docs or skill edits (the skill sentence on resuming a handoff once remains correct).
