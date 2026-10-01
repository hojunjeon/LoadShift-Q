# Physics repair result: stop geometry, ground-referenced height potential, corrected cargo reward, deferred rough reset, one GUI world

Written 2026-10-01 on branch `codex/belly-docking-curriculum` by the physics worker (claude-sonnet-5-5, effort max), following `opus-review.md` (docking section, L1, L2) and the latest instructions.

Constraints kept: no Git operation, no worktree, no delegation, no production training/state/automation, `imgui.ini` and `configs/gui_learning.json` untouched (8192 profile intact), production human stop untouched, **no GPU**: every simulator check ran on CPU, and the test's simulator subprocess runs with `CUDA_VISIBLE_DEVICES=""` and a 420 s hard timeout (every loop in it has a fixed bound). Success constants, the 49-wide actor input and the asset friction were not touched (proofs in section 6).

Evidence levels: **measured** (CPU run of the real `DeliveryEnv`, 2 worlds, on the production asset; artifact `repair-physics-worker.json`), **by construction** (pure function check), **UNVERIFIED** (not run).

## 1. Old -> new values

| Item | Old | New |
|---|---|---|
| base stop radius (phase approach -> brake, scalar and batched) | `.15` literal in two places | `docking.BRAKE_RADIUS = .075` |
| walking command stop (`DeliveryEnv._command`) | zero inside `.15` | zero inside the same `BRAKE_RADIUS` |
| approach command | unit direction toward the goal x 0.35 m/s, heading gain 1.5 clamped to +-0.6 | **unchanged formula**, now active down to 0.075 m (measured 0.35 m/s at 0.20 / 0.10 / 0.08 m, 0.0 at 0.07 / 0.03 m) |
| height potential reference | floating marker z (ground + .02 flat, + .04 rough) | real ground height `goal_ground` (per world tensor) |
| height potential peak (base height above real ground) | .135 flat, .155 rough | **.115 flat and rough** = `PAD_BOTTOM`, imported pad bottom measured .114999995 m |
| potential gain stall .160 -> level contact .115 (x weight 8) | flat +.0056 (+0.044), rough **-.0386 (-0.309)** | +.0494 (**+0.395**) on both |
| potential gain stall .160 -> tilted first touch .130 (x8) | flat +.0149 (+0.119), rough -.0149 (-0.119) | +.0438 (+0.350) |
| `cargo_motion` value | `v_cargo - v_robot_COM` (squared, summed) | `cargo_relative_velocity`: `R^T(v_cargo - (v_COM + omega x (p_cargo - p_COM)))`; cargo riding a 1.5 rad/s base rigidly: **0.2474 -> 0.0** |
| reward weights | docking_progress 8, supported_stop 5, cargo_motion -0.05, arrived +200, delivery_failure -200 | **unchanged** |
| terminal event rewards for a world waiting for the rough batch | would repeat every step | masked by `~rough_waiting` (paid once, in the step the world finished) |
| marker lift | +.02 in `_reset_idx`, +.04 set by the workflow for rough | `goal_marker_lift`: .02 flat (`cfg.level == 0`), .04 rough; applied by `_reset_idx` and the setter |

Height potential values (pure function `height_potential`; base height above the real ground):

| h [m] | old flat | old rough | new |
|---|---|---|---|
| 0.100 | 0.9698 | 0.9272 | 0.9944 |
| 0.115 | 0.9900 | 0.9608 | **1.0000** |
| 0.130 | 0.9994 | 0.9845 | 0.9944 |
| 0.135 | 1.0000 | 0.9900 | 0.9900 |
| 0.155 | 0.9900 | 1.0000 | 0.9608 |
| 0.160 | 0.9845 | 0.9994 | 0.9506 |
| 0.180 | 0.9506 | 0.9845 | 0.8998 |

The joint-fold term of `dock_potential` (`exp(-2 * mean sq error to 3.6x default)`) is unchanged.

## 2. Files

| File | Change |
|---|---|
| `src/loadshift_q/docking.py` | `BRAKE_RADIUS = .075`, used by `DockingState.update` and `BatchedDockingState.update`; nothing else (the read-only `allowed`/`holding` telemetry from the previous round stays) |
| `src/loadshift_q/isaac/delivery.py` | `PAD_BOTTOM`, `height_potential`, ground-referenced `dock_potential`, `goal_ground`, `goal_marker_lift`, public `set_goal_ground_height`, `cargo_motion` via `cargo_relative_velocity`, `_command` stop at `BRAKE_RADIUS`, `DeliveryCfg.defer_rough_reset`, `rough_waiting`, deferred `_reset_idx`, `gui_env_index` in `_camera`/`_ui`, pad-bottom check in `physics_audit`/`audit_problems` |
| `tests/test_dock_alignment.py` | new, the one focused alignment file: 8 tests (2 pure, 6 on one CPU simulator subprocess) |
| `tests/test_cargo_physics_probe.py` | pad-bottom assertions added to two existing tests |

Hashes: `delivery.py c6b3e2381e2be6cd...`, `docking.py 6c8c6188cb61613d...`.

## 3. Stop geometry (item 1)

Why: the belly contact point can sit ~0.16 m from the base centre (pad half length 0.15) while the contact must land inside 0.25 m; the old stop at 0.15 m, plus ~0.06 m of outward drift while lowering, left no margin. Tightening the stop does not relax any success clause; no scripted joint or pose.

- Scalar and batched phase entry share one constant. Measured by test: a supported 0.6 s stop at 0.10 m and 0.08 m stays `approach` (they used to enter `brake`), at 0.07 m and 0.03 m reaches `lower`; scalar and batched agree (`[0, 0, 2, 2]`).
- Real env (CPU): the walking command norm is 0.35 at goal distances 0.20, 0.10, 0.08 and 0.0 at 0.07, 0.03.
- Success constants asserted unchanged by `test_stop_radius_is_shared_and_no_success_clause_changed`: `RADIUS .25`, `TILT_DEG 10`, `TOUCHDOWN_SPEED .15`, `CONTACT_FORCE_MAX 1800`, `HFE_MIN .85`, `KFE_MIN 1.7`; the .5 s stop and 1 s hold are untouched code.
- Note: the training-only near-goal sample (25 % of flat resets, goal 0.10 m ahead) now starts 0.025 m outside the brake zone, so those episodes begin with a short walk before stopping. I left it as is (not requested).
- UNVERIFIED: how the existing policy behaves with the command running to 0.075 m (overshoot/dither at the boundary); expected stop about 0.04 m from the earlier replay (zero command at 0.146 stopped about 0.033 m later), not run natively.

## 4. Height potential on real ground (item 2)

- USD: pad centre -0.105, half thickness 0.01 -> bottom 0.115 below the base origin. Measured on the imported model by `physics_audit` (`belly_pad_bottom_m = 0.11499999`); `audit_problems` now refuses an env whose pad bottom differs from `PAD_BOTTOM` by more than 1e-4, so the potential peak cannot drift from the asset. Earlier measured flat pad contact (not re-run): base z 0.11499 with 272 N on the pad (`stall-sweep-cpu-old-asset.json`).
- Pure proof (`test_height_potential_is_ground_referenced_and_peaks_at_level_pad_contact`): for ground 0, .02, .04, .30, -.10 the potential vs real height above ground is identical (atol 1e-6), the argmax is 0.115 +- 1e-3 with peak > 0.9999; the old curves peaked at .135 / .155.
- Real env wiring (measured): `dock_potential - fold term == height_potential(base z, goal_ground)` with error 0.0; lifting the marker by 5 m changes the potential by 0.0; raising the real ground of one world by 0.30 m changes it by 0.422; marker z is ground + .02 flat and ground + .04 once `cfg.level > 0` (checked `[.14, .34]` for grounds `[.10, .30]`).
- `_reset_idx` sets `goal_ground = scene.env_origins[:, 2]` and the marker from it. **API for the workflow:** `env.set_goal_ground_height(indices_or_None, height)` takes the *real surface height* (scalar, list or tensor, one per world when `None`); it updates the ground tensor and the marker. **The workflow must pass `surface_height(...)` without its current `+ .04`** and drop the manual `env.goal[i,2] = ... + .04` / `goal_marker.visualize` lines (`delivery_workflow.py:295-296`), otherwise rough worlds keep the origin height as the potential reference. Until it does, rough potential uses the env origin (same as flat semantics, approximate on a sloped patch).
- UNVERIFIED: a rough terrain mesh was not built on CPU; the potential depends only on `goal_ground`, which the wiring test proves for any value.

## 5. cargo_motion, deferred rough reset, GUI world (items 3 and 4)

- **cargo_motion:** now `env.cargo_relative_velocity.square().sum(-1)`; weight unchanged. Measured with the base spun at 1.5 rad/s and the cargo carried rigidly: new 0.0, legacy 0.2474; also equal to an independently written formula (error 0.0). Computed per step on the GPU batch (a handful of tensor ops); the snapshot telemetry path is unchanged (still only at resets, one `.cpu()`). **This is an actual reward change: it needs its Trainlog entry when production applies it (root); no test/start entry was made.**
- **Deferred rough reset:** `DeliveryCfg.defer_rough_reset = False` (default measured False). With it `True`, the first (initial, native) reset is unchanged; later `_reset_idx` calls capture terminal snapshots **only for ids not in `rough_waiting`**, then return **without a native reset**. Measured on the real env: world 1 finishes -> recorded `[1]`, robot pose and `episode_length_buf` unchanged; with world 1 waiting, `[0, 1]` -> recorded `[0]` only; all waiting -> `[]`; switching the flag off, a native reset records `[1]`, zeroes its `episode_length_buf` and clears its waiting flag (`[True, False]`). Flat, evidence and `evaluation` paths run the old code (flag False).
- **What the workflow must do** (not mine): set `rough_waiting[new_done_ids] = True` after each step, read `env.last_episodes` (it now holds only the newly finished worlds), own rewards/dones/storage for waiting worlds (their `episode_length_buf`, terminations and timeouts keep firing every step), and rebuild all maps when every world waits (a fresh `DeliveryEnv` starts with `rough_waiting` all False). I only masked the two terminal event rewards (`arrived`, `delivery_failure`) so a waiting world does not pay +-200 again every step; other reward terms are not masked.
- **GUI world:** `gui_env_index = 0` attribute; `_camera` follows `root_link_pos_w[i]` / `goal[i]` and `_ui` shows distance, phase and hold of world `i`. Measured with `i = 1`: camera target equals world 1's base, 8 m from world 0's; panel text "1.23 m ... hold" for world 1. The workflow picks `i` and calls `viewer.set_visible_worlds`. `snapshot()` stays index 0.
- `cfg.evaluation` is untouched, so training worlds get no cargo contact sensor and no per-step snapshot.

## 6. What was preserved (checked)

- 49-wide actor input, phase flag last: measured `policy` observation width 49 and `obs[:, -1] == (dock.phase >= 2)` (no goal observation appended; Adam/first-layer shapes unaffected).
- Asset friction and bodies: the existing audit tests still pass on a rebuilt asset: tray floor and 4 walls mu 0.08, cargo 0.08, belly pad 1.0, feet 1.0 x4, cargo FREE / 6 DOF / 8 kg / not kinematic, box FIXED / 1 kg, `physics_audit` problems `[]`; the stale-asset guard is unchanged.
- No threshold, gate or success clause changed; no scripted joints or pose; 8192 profile and `gui_learning.json` untouched.

## 7. Checks run (CPU, no GPU)

- `pytest tests/test_dock_alignment.py tests/test_cargo_physics_probe.py` -> **13 passed** (25 s); after the last small hardening (native reset clears `rough_waiting`) `tests/test_dock_alignment.py` again **8 passed** (20 s).
- Measured numbers: `repair-physics-worker.json` (one run of the worker against the production asset, CUDA hidden, 2 worlds).
- Full suite at the end: **95 passed, 9 failed**. Two failures are caused by this change and sit in a file I may not edit: `tests/test_training_gate.py::test_belly_touch_is_success_only_after_supported_stop_and_gentle_fold` (line 303) and `::test_batched_docking_matches_scalar_and_resets_only_selected_worlds` (line 340) use `distance=.1` as their "supported stop" precondition, which is now outside the 0.075 m brake radius. **Fix for the owner:** use a distance inside the radius, e.g. `distance=.05` (or `docking.BRAKE_RADIUS / 2`) in those two `dict(...)` bases; the rest of both tests is unaffected. The other 7 failures (`test_continuous_pipeline.py` promotion/resume/handoff tests and two stage-handoff/descent tests in `test_training_gate.py`) report stage-routing messages ("Cannot skip a locked stage", "terrain difficulty is locked") from the core worker's concurrent promotion work, not from docking or delivery code.

## 8. For root

- Trainlog when production applies this code (actual applied changes): control (brake/stop radius .15 -> .075), reward (height potential reference marker -> real ground, peak .135/.155 -> .115; `cargo_motion` formula; terminal event mask in deferred mode), and, earlier, the tray friction 1.0 -> 0.08 (asset `76894c23...` -> `b7d56d80...`). `defer_rough_reset`, `gui_env_index` are workflow/UI mechanics, not training changes.
- The two changed rewards and the stop radius shift the value targets the saved critic learned; `model_1500` already faced a regime change from the friction fix. All native behaviour of this code is UNVERIFIED on the GPU (the 8192-world cost of the extra per-step tensor ops, rough batches, the policy's behaviour with the new stop).
- Core must (a) call `set_goal_ground_height` with real surface heights, (b) own the waiting mask and absorbing-state bookkeeping, (c) pick `gui_env_index` with `set_visible_worlds`, (d) fix the two `distance=.1` test bases. After the next 500 evidence only, and only if rear-edge off-circle touches persist, a goal-offset observation (49 -> N with zero-padded weights and Adam moments) remains the option; none was added.
