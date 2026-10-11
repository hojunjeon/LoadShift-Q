# Physics worker result: cargo friction, cargo telemetry, docking-stall diagnosis, standalone probe

Written 2026-10-01 on branch `codex/belly-docking-curriculum` by the physics worker (claude-sonnet-5-5). Coordination note for `delivery.py`, `build_asset.py`, `docking.py`, the probe and its tests.

No Git operation, no commit/push, no worktree, no delegation, no production training, no production run state touched (the stage-1 human stop in `runs/delivery/.../continue-1500-.../state.json` is intact, `user_stopped: true`), `imgui.ini` untouched, heartbeat untouched, no Trainlog/devlog written. Everything I ran was CPU. One disclosure: the very first audit script (before I pinned `wp.set_device("cpu")`) let Warp compile one Newton inertia kernel on `cuda:0` (module load only, no simulation); nothing ran on the GPU after that. `nvidia-smi` showed another process using the GPU (6 GB, 100 %) at the end of my work; it is not mine.

Evidence levels used below: **measured** (CPU run of the real Newton/MJWarp stack or real `DeliveryEnv`, artifact named), **by construction** (read from installed source), **UNVERIFIED** (no run covers it).

## 1. Result in six lines

1. The cargo never slid because MJWarp mixes two geoms with `max(mu)`, and the tray floor/walls imported at the Newton default `mu = 1.0`. Effective cargo-on-tray kinetic mu measured **1.009** (old) vs **0.0799** (new).
2. `build_box` now binds a portable `UsdPhysics.MaterialAPI` material (static .12 / dynamic .08, the cargo's own pair) to the tray floor and all four walls, stamps `boxAssetVersion = 2`, and writes atomically. The generated asset was rebuilt through that function from the official ANYmal USD. Robot feet and belly pad stay at mu 1.0.
3. `DeliveryEnv` audits the importer's real coefficients, masses and DOFs once per env build and **raises** if the tray is stickier or different from the cargo, so a stale asset can never be used silently again.
4. New telemetry: true relative cargo velocity, whole-system COM shift, measured box-on-cargo contact force (evaluation worlds only, `None` + `UNVERIFIED` elsewhere), plus docking diagnostics. No per-physics-tick CPU copy, no sensor added to the 8192 training worlds.
5. Docking stall: **no physical, geometric, actuator or sensor block exists**. A gentle first touch from the policy's natural stall posture lands on the pad's rear edge 0.265 m from the goal and is flagged outside the 0.25 m circle; the same touch passes when the radius is patched (diagnostic only) and a nose-down touch passes unmodified. The policy has no information or reward to find that touch. **No reward/control/observation/docking change was applied**; one sub-population (22 training failures) is still unexplained (section 5.5).
6. The fix changes the physics regime the 1500 trained updates saw: a deterministic CPU replay of `model_1500` with the sliding cargo no longer reproduces the stall (it never completes the supported stop). That is a Trainlog-worthy physics change for root to record.

## 2. Files

| File | State | What |
|---|---|---|
| `scripts/build_asset.py` | modified | `BOX_ASSET_VERSION=2`, `TRAY_FRICTION`, tray material + `physics`-purpose bindings, atomic write, `box_asset_stale()`, `ensure_box()`, CLI `--box [--check]`; also reloads USD's in-process layer cache (a real bug the new test caught) |
| `src/loadshift_q/isaac/delivery.py` | modified | `relative_velocity`, `physics_audit`, `audit_problems`; evaluation-only cargo contact sensor; init audit; telemetry properties and snapshot fields |
| `src/loadshift_q/docking.py` | modified | **no threshold or logic change**: `BatchedDockingState` now also stores the last `allowed` / `holding` masks as read-only telemetry |
| `scripts/cargo_physics_probe.py` | new | the one focused diagnostic script (CPU, one small Newton/MJWarp world, prescribed tray kinematics) |
| `tests/test_cargo_physics_probe.py` | new | 5 tests, about 11 s on CPU: asset versioning/rebuild, importer coefficients, slide-vs-stick, audit guard, relative-velocity formula |
| `assets/generated/anymal_c_box.usda` | regenerated (gitignored) | via `build_box` from `vendor/assets/.../anymal_c.usd` |
| `artifacts/verification/continuous-20261001/cargo-physics-probe.json` | new artifact | full probe report (versions, solver args, every number below); not staged |
| `runs/maintenance/20261001-continuous/` `physics-probe-full.log`, `stall-replay-cpu-{old,new}-asset.json`, `stall-sweep-*.json`, `touchdown-trace-delta0.3-old-asset.json`, `physics-scratch/trace-*.json`, `physics-scratch/` | new artifacts | docking diagnostics and the scratch scripts that produced them (not repo code); `physics-scratch/anymal_c_box_v1-pre-material.usda` is the byte-exact pre-fix asset |

Core worker already calls `build_asset.ensure_box(source, target)` from `setup()` (checked in `delivery_workflow.py`); nothing more is needed there.

Tests: `vendor/IsaacLab/.venv/Scripts/python.exe -m pytest tests -q` -> **68 passed** (14 s), including the other workers' tests. Probe: `... scripts/cargo_physics_probe.py --legacy-asset runs/maintenance/20261001-continuous/physics-scratch/anymal_c_box_v1-pre-material.usda` (83 s wall, CPU; `--quick` about 25 s).

## 3. Material and asset: old -> new physical values

Installed stack: newton 1.5.2, mujoco_warp 3.11.0, warp 1.16.0, Isaac Lab 17.0.2. By construction (read from source): the Newton USD importer takes **`dynamicFriction` as its single `mu`** and ignores `staticFriction`; a shape without a bound material gets `builder.default_shape_cfg.mu = 1.0` (Isaac Lab's `NewtonShapeCfg.mu` default too); `mujoco_warp/_src/collision_core.py::contact_material_params` mixes two geoms with `max(friction)` at equal priority (priority and solmix are unset, so equal).

| Quantity | Old | New | Evidence |
|---|---|---|---|
| tray floor and 4 walls, importer `mu` | 1.0 (no material) | **0.08** (bound material, dynamic .08; static .12 authored but unused by the solver) | measured: Newton importer on both assets, all 5 panels; real `DeliveryEnv` audit |
| cargo importer `mu` | 0.08 | 0.08 | measured: real Isaac Lab spawner USD through the importer |
| effective cargo-tray contact mu (max rule) | 1.0 | **0.08** | measured kinetic mu while slipping: 1.0094 vs 0.0799 |
| slip tilt threshold | atan(1.0) = 45 deg | atan(0.08) = 4.57 deg | measured: tray holds 3-12 deg, see 4.1 |
| slip tray acceleration | 9.81 m/s^2 | 0.785 m/s^2 | measured: stuck at .47/.71, slides at 1.17 (new); stuck at 5.9/8.8, slips at 14.4 (old) |
| belly pad mu / foot mu | 1.0 / 1.0 | 1.0 / 1.0 (unchanged) | measured |
| cargo / box mass, joints | 8 kg free six-DOF / 1 kg fixed to base | unchanged | measured: audit (FREE, 6 DOF, `kinematic False`, joint stiffness+damping 0, gravity -9.81) |
| generated asset sha256 | `76894c23ee9f611226068ea6e9278767de9a0b2e329d2d9c73e1c1ebf95f8813` (equals `asset_sha256` inside `model_1500.pt`) | `b7d56d807783c0d3d4ae5e72599c42f297b9b19760eccbf2db902669237029a9` | `sha256sum` |
| asset version marker | none | `loadshift:boxAssetVersion = 2` on `/Robot` | `build_asset.py --box --check` -> `current` |

The USD diff old->new is only: version customData, the `tray_material` prim, and `MaterialBindingAPI` + `physics` binding on floor/front/rear/left/right. Geometry, masses, joints are byte-identical. No global friction lowering, no new config knob (`TRAY_FRICTION` equals the cargo's `RigidBodyMaterialCfg`; the init audit enforces equality, and the test asserts it).

**Build and staleness:** `python scripts/build_asset.py --box --source <anymal_c.usd> [--check]`. `--check` exits 1 with the reason (`missing`, `asset version None != builder version 2`, `tray panel floor lacks ...`, `source reference ... != ...`). `ensure_box()` rebuilds only when stale, authors `*.building.usda` beside the target and `os.replace`s it. Moving the project changes the absolute source reference and is also detected.

**Guard in the env:** `DeliveryEnv.__init__` (cargo enabled only; baseline skips it) runs `physics_audit(model)` on world 0 and raises `RuntimeError("Delivery physics audit failed: ...")` on: any tray panel mu != cargo mu, cargo not one six-DOF free body, kinematic cargo, stiffness/damping on the cargo joint, cargo mass != `cfg.cargo_mass`, box mass != 1 kg, gravity disabled. A shape the audit cannot find is only listed under `unverified`, never guessed. **Measured:** a real `DeliveryEnv` (CPU, 2 worlds) built on the pre-fix asset raises `Delivery physics audit failed: tray mu {floor: 1.0, front: 1.0, ...} != cargo mu 0.08: rebuild the stale asset ...`, and builds cleanly on the new one (audit: tray .08 x5, cargo .08, pad 1.0, feet 1.0 x4, cargo FREE/6 DOF/8 kg, box FIXED/1 kg). The result is kept in `env.physics_audit` (root/core can add it to `scenario`/`manifest`; I did not touch those files).

## 4. Standalone probe (prescribed kinematics, CPU, solver mechanics only)

Setup: one `SolverMuJoCo` world with the production MJWarp settings (Newton solver, Euler, pyramidal cone, impratio 1, tolerance 1e-6, iterations 100/50, njmax 256, nconmax 64), dt 0.005. The five tray panels are copied from the importer's output for the generated asset (half extents, local poses, mu, ke, kd). Cargo = 8 kg cube density-derived (exact inertia). Tray = 1 kg link on a hinge (pitch) or slider (x) with a position servo (ke 1e5, kd 6e3) and 100 armature standing in for the robot, so it tracks to < 1 mm. This is **not** policy evidence and is labelled so in the JSON.

### 4.1 Tilt holds (cargo placed 0.10 m from the rear wall, 2.5 s hold; threshold for mu .08 is 4.57 deg)

| tilt | new tray: moved | new: friction/normal | old tray (mu 1.0): moved | old: friction/normal |
|---|---|---|---|---|
| 3 deg | 1.1 mm (stuck) | 0.0536 = tan 3 deg | 0.8 mm | 0.0536 |
| 4 deg | 7.2 mm creep (stuck) | 0.0715 | 1.0 mm | 0.0715 |
| 5 deg | slides to the wall (0.27 m), a = 0.075 vs 0.072 predicted | **0.0799** | 1.3 mm | 0.0895 |
| 6 deg | slides, a = 0.250 vs 0.243 | **0.0800** | 1.6 mm | 0.1075 |
| 8 deg | slides, a = 0.613 vs 0.586 | **0.0801** | 2.0 mm | 0.1439 |
| 12 deg | slides, a = 1.400 vs 1.269 | **0.0797** | 3.1 mm | 0.2181 |

The old-tray column is exactly the stage-1 series: `model_1500` evaluation trials show a cargo horizontal span after 1 s of **0.60 / 0.45 mm** and **0.34 / 0.34 mm** (computed from `timeseries.json`), because the cargo needs 45 deg or 9.8 m/s^2 to move. Below threshold the solver creeps (7 mm at 4 deg, 87 % of the cone), so "stuck" means "no sliding", not "zero motion". Impulse-momentum balance of the cargo (measured velocity vs measured contact force plus weight) closes to 1e-5..1e-4 of m g.

### 4.2 Horizontal acceleration and equal/opposite reaction

Tray accelerated along x; cargo force from the Newton contact sensor, and an **independent** estimate from the tray's own equation of motion (servo effort and tray acceleration, no contact sensor): `F_on_tray = (m_tray + armature) a_tray - F_servo`.

| tray | tray accel | limit mu g | cargo accel | force on cargo (sensor) | force on tray (servo side) |
|---|---|---|---|---|---|
| new | 0.47 | 0.78 | 0.47 (stuck) | 3.76 N | -3.75 N |
| new | 0.71 | 0.78 | 0.70 (stuck) | 5.64 N | -5.63 N |
| new | 1.17 | 0.78 | 0.78 (**slips**, mu = 0.0799) | 6.29 N | -6.26 N |
| old | 5.88 | 9.81 | 5.88 (stuck) | 46.99 N | -46.92 N |
| old | 8.81 | 9.81 | 8.81 (stuck) | 70.48 N | -70.37 N |
| old | 14.42 | 9.81 | 9.90 (**slips**, mu = 1.0094) | 75.45 N | -76.09 N |

Reaction agrees to <= 1 %. Newton's contact accounting is equal-and-opposite by construction (`accumulate_contact_forces_kernel` adds +F/-F); the servo-side column is the independent check. Sensor normal force at rest = 78.48 N = m g.

### 4.3 Material combination (max rule confirmed empirically)

For each pair, accelerate at 0.6x and 1.5x of the max-rule limit: it was stuck at 0.6x and slipped at 1.5x in all five pairs. Observed kinetic mu when slipping: (tray 1.0, cargo .08) **1.009**; (.08, .08) .0799; (.02, .08) **.0799** (min rule would be .02, mean .05); (.08, .5) .487; (.5, .5) .487. Min and mean rules are ruled out; max matches.

### 4.4 Relative-velocity formula (the `delivery.relative_velocity` function itself)

Tray pitching at 0.34-0.60 rad/s about a pivot 0.2 m below its COM. Reference = time derivative of the cargo position in the tray frame (no velocity channel involved).

| case | true relative speed max | naive `v_cargo - v_robot_COM` max | formula vs position derivative (RMS) |
|---|---|---|---|
| cargo carried (tray mu 1.0), pitch 0.34 rad/s | 0.022 m/s (contact jitter, 0.29 mm peak displacement) | 0.106 m/s | 1.2 mm/s |
| cargo sliding (tray mu .08), pitch 0.60 rad/s | 0.694 m/s | 0.521 m/s | 16.8 mm/s (2.4 % of peak) |

The existing `cargo_motion` reward uses the naive difference, so it blames robot rotation on the cargo (omega x r: the stage-1 walk has base angular speed 0.1-0.7 rad/s and the cargo sits 0.31 m above the base, so 0.03-0.22 m/s of pure rotation). **I did not change that reward** (no speculative retune); the corrected quantity is in the telemetry for root to judge.

## 5. Docking stall (model_1500, stage 1)

Facts first, then what is and is not proven. All "replay" runs: deterministic actor from `model_1500.pt` (loaded into a plain MLP), real `DeliveryEnv` on CPU with 2 worlds, evaluation mode, **scripted offsets are diagnostics, never learned evidence**.

### 5.1 The stall is reproduced

CPU replay on the pre-fix asset: base z 0.1601, min HFE/KFE 1.32/2.36, 4 feet supported, goal distance 0.170 at t = 12 s. GPU evaluation trials: z 0.159-0.162, 1.29-1.33/2.34-2.38, 4 feet, 0.155-0.167. The first 1 s also matches the GPU series to 1 mm (z 0.5514 vs 0.551, distance 1.7356 vs 1.735). Files: `stall-replay-cpu-old-asset.json`.

### 5.2 Nothing physical blocks the last 4.5 cm

- **Actuators:** worst fold-joint torque at the stall 40.3 Nm (LH_KFE; others 37.1 / 28.6 / 12.6), limit 80. Effective actuator stiffness about 85 Nm/rad. The policy's PD targets are *less* folded (|KFE target| 1.88-2.25) than the joints actually sit (2.36-2.57): the body sags below the command under load. It is not commanding a deeper fold.
- **Joint limits:** HFE/KFE are +-540 deg in the USD.
- **Reachability** (constant fold offset added to the policy's own fold actions, 75 steps each; `stall-sweep-cpu-old-asset.json`, `stall-sweep-pairs-cpu-old-asset.json`):

| extra fold (raw action / PD target) | base z | belly force | pad contact |
|---|---|---|---|
| 0 | 0.160 | 0 | no |
| +0.05 / 0.025 rad | 0.136 | 0 | inside the contact margin |
| +0.10 / 0.05 rad | 0.131 | 20 N | yes |
| +0.30 / 0.15 rad | 0.121 | 133 N | yes |
| +0.50 / 0.25 rad | 0.115 | 272-280 N | flat on the pad |

  Contact pairs in these slow sweeps are pad, feet, one grazing thigh (<= 41 N) and cargo/tray. **No leg-to-base self-collision pair appears.** The abrupt +0.3 descent adds a one-sample 1171 N thigh-ground impact spike. The last 3 cm is statically unstable (about 1 m of height per rad of target).
- **Pad geometry:** pad bottom is 0.115 m below the base origin; with the stall tilt the lowest corner touches at z ~0.13.

### 5.3 The first touch fails the 0.25 m contact-radius test

A slowly ramped descent (3 s ramp, touchdown 0.012-0.033 m/s, far below the 0.15 limit), natural stall posture (pitch -3.8..-5.2 deg, roll -4.3..-6.6 deg; the pad's **rear** edge is lowest):

- Posture A: base 0.169 m from goal, contact point (5.776, -0.142) = base + (-0.16, +0.015): **0.265 m from the goal**.
- Posture B: base 0.151 m from goal, contact point 0.262 m from goal.
- At that very step `failed` flips True. Every other `allowed` clause passes (tilt 5.2/6.6 deg <= 10, speed 0.005-0.009 m/s, folded, belly history > 1 N). The only failing clause is `recent_inside` (radius .25).
- **Intervention (in-memory constant only, never written to the repo):** `RADIUS = 0.30` on the identical trajectory -> `lower -> hold` at the first contact step (z 0.134, belly 11.6 N, touchdown 0.032 m/s), `done` 0.98 s later (held-time counter reaches 1 s), `failed` never True. `physics-scratch/trace-f0-h0.4-radius0.30.json`.
- **Counter-case, no patch:** nose-down touchdown (front legs fold 1.0 raw, hind -0.2, 3 s ramp; pitch +2.3 -> +9.3 deg, roll about -6 deg) puts the first contact on the goal-facing front edge, **0.041 m from the goal**: `hold` at first contact (z 0.131, belly 57 N, touchdown 0.033 m/s), `done` 1.08 s later, max tilt during hold/done 9.26 deg (< 10), `failed` never True (`physics-scratch/trace-f1.0-h-0.2.json`). So the contract is satisfiable from the learned stall posture; which pad edge touches first decides it. (Margin note: 9.26 deg is close to the 10 deg tilt limit.)
- Abrupt descent (+0.3 offset in one step) touches at 0.243 m/s and fails by speed instead.

### 5.4 Why the policy hovers (mechanism, mostly measured, partly by reading the reward)

- The 0.15 m stop test applies to the base centre; the 0.25 m radius applies to the contact point, which sits up to ~0.16 m from the centre. Worst case contact distance = stop distance + 0.16, so a stop beyond ~0.09 m can already fail. The supported stop begins at ~0.11 m but lowering drifts the base outward to ~0.17 m (replay: 0.108 -> 0.170).
- After phase 2 the velocity command is zeroed (`cmd.vel_command_b[phase>=2]=0`) and the only dock input is the binary phase flag: no goal offset, no pad clearance, no pitch target is observed.
- `dock_potential` is evaluated at height above the goal marker (z = ground + 0.02), so its peak is base z = 0.135, pad 2 cm above ground, not at contact. Measured potential P = P_fold + P_height: 1.801 at the stall, 1.871 at flat contact. One-off shaped gain 8 x 0.07 = **+0.56**, against **-200** for a flagged touch (break-even failure probability 0.28 %).
- Learned exploration std per action is 0.06-0.12 (about 0.03-0.06 rad of target): the same size as the 0.05 rad needed, but zero-mean per step, so it rarely produces a persistent lowering.

### 5.5 Proven, not proven, applied

- **Proven (CPU, intervention):** the stall is not a joint-limit, torque, self-collision, belly-pad-geometry or sensor defect; a gentle first touch at the natural posture fails purely on the contact-radius clause and passes under a patched radius or a nose-down approach.
- **Not proven:** that this clause is the dominant cause across training. Of 106,509 terminal episodes (updates 1000-1500): 0 successes, 0 terminal belly > 1 N, 33 unsafe terminals. **22 of them are at z 0.127-0.133 in `lower`, belly force 0, `belly_contact_position` None, `touchdown_speed` ~0, `body_contact` True, base 0.07-0.21 m from goal, pitch +3..+6 deg (nose-down)**; several are close enough to the goal that the radius test should pass. I could not reproduce that mechanism (bounce/sensor-sampling vs a non-pad base contact are both open). Terminal z median fell 0.177 -> 0.155 and plateaued at 0.152-0.159 for the last ~350 updates.
- **Applied: nothing.** No reward, control, observation, gate, threshold or radius change. `docking.py` only gained read-only telemetry.

### 5.6 Diagnostic plan (GPU, root)

1. After the next stage-1 window, count terminal states by `base_contact_force_n > 1` with `belly_force_n == 0` (non-pad base contact) vs `dock_allowed == False` with `contact_point_goal_distance_m > 0.25`. That splits the 22-event population and the radius share.
2. If a non-pad base contact shows up, dump contact pairs with the `pairs()` snippet in `physics-scratch/touchdown_trace.py` at that posture.
3. Options for root/user once (1) is in (each is a speculative change until trained and needs a Trainlog entry): append a goal-relative observation column for phase >= 2 with zero-initialised weights (as was done for `dock_phase`); bring the stop budget in line with the contact radius (tightening the brake distance, which strengthens rather than weakens the contract); measure the potential height against the ground rather than the goal marker. I recommend none of them before step 1.

## 6. Cargo telemetry (names, units, availability)

| Field | Unit | Meaning | Available |
|---|---|---|---|
| `cargo_relative` (existing) | m | cargo link position in the base frame | always |
| `cargo_relative_velocity` | m/s | `v_cargo_COM - (v_robot_COM + omega x (p_cargo - p_robot_COM))` in the base frame; probe-validated 4.4 | training terminal snapshots and evaluation series |
| `cargo_relative_speed` | m/s | its norm | same |
| `system_com_shift` | m | whole-system COM (robot articulation bodies incl. the 1 kg box, plus cargo) minus robot-articulation COM, base frame; model masses and measured body positions, **no sensor** | same |
| `cargo_contact_force_n`, `_normal_n`, `_friction_n` | N | measured box-on-cargo contact force from a Newton contact sensor; normal = total minus tangential | **evaluation worlds only**; otherwise `None` and `cargo_contact_source = "UNVERIFIED: no sensor"` |
| `base_contact_force_n` | N | net measured contact force on the base body (all shapes), to compare with the pad-only `belly_force_n` | always |
| `contact_point_goal_distance_m` | m | belly contact point to goal, horizontal; `None` without contact | always |
| `dock_allowed`, `dock_holding` | bool | last `allowed` / `holding` masks | always |
| `env.physics_audit` | dict | section 3 audit | once per env build |

Efficiency: nothing was added to `step()`. Training worlds get no new sensor (a third contact sensor costs a solver-contact pass every env step; it exists only in the 1-world evaluation env). Snapshots run at resets and add about 25 tiny GPU ops and ~15 floats per terminal row to the existing single `.cpu()`. Cost to know about: new keys add **~460 bytes per terminal sample in `write_json(indent=2)` files** (about +36 %, about +49 MB per 500-update stage-1 window); training-time floats are rounded to 6 decimals to limit it. **UNVERIFIED:** 8192-world GPU timing and the GPU path of the new sensor (verified only on CPU with 2 worlds).

**Reaction at the base-box joint: UNVERIFIED.** Isaac Lab's `JointWrenchSensor` excludes FIXED joints, so the `box_attach` reaction cannot be measured there. What is verified: box-on-cargo contact force (sensor), and equal/opposite reaction on the tray in the probe (4.2). I did not report any force inferred as mass x g.

## 7. Notes for root

- **Trainlog candidate (an actual applied physics change):** tray floor/wall friction 1.0 -> 0.08, effective cargo-tray contact friction 1.0 -> 0.08, generated asset `76894c23...` -> `b7d56d80...`. `model_1500.pt` stored the old asset hash in its `infos`. Evidence: sections 3-4.
- **Regime shift:** CPU replay of `model_1500` on the new asset (single seed, deterministic, UNVERIFIED on GPU/other seeds): cargo horizontal span x 0.337 m, y 0.123 m (vs 0.0006 m), it parks in the front-left tray corner (+0.17, +0.10) from t = 7 s and loads the robot unevenly; the dock stays in `brake` with 0-2 feet supported at z ~0.21 and never reaches `lower`. The stage-1 policy was trained against a bolted cargo; continuing it is a distribution shift, and terrain (static, randomized) is not a cause or a cure for it.
- Native checks I could not run (GPU busy, rule: no concurrent GPU workers): one real `DeliveryEnv` on the GPU at small `num_envs` in evaluation mode (confirms the audit passes, `env.physics_audit` contents, cargo sensor), then log `env.physics_audit` into the run manifest. Expected audit: tray mu 0.08 x5, cargo 0.08, pad 1.0, feet 1.0 x4, cargo `FREE`/6 DOF/mass 8, box `FIXED`/mass 1.
- If you change the cargo friction in `DeliveryCfg`, change `build_asset.TRAY_FRICTION` too; the init audit will refuse to start otherwise.
- Not touched: `delivery_workflow.py`, `training_gate.py`, GUI launcher, docs, skills, tests of other workers, `configs/gui_learning.json` (8192 profile intact).
