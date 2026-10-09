"""CPU checks for the docking repair: stop radius, ground-referenced height potential, corrected cargo reward,
deferred rough reset and the single GUI world.

The pure checks run in-process. The simulator checks run once in a subprocess (own SimulationContext, CUDA hidden so no
GPU is touched) under a hard timeout; every loop in the worker has a fixed bound.
"""
import json
import math
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pxr")
pytest.importorskip("newton")
pytest.importorskip("isaaclab")
torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SOURCE = next((ROOT / "vendor/assets").rglob("anymal_c.usd"), None)
needs_source = pytest.mark.skipif(SOURCE is None, reason="local ANYmal-C USD is not downloaded")
WORKER_TIMEOUT_S = 420
SUCCESS_CONSTANTS = dict(RADIUS=.25, TILT_DEG=12.5, TOUCHDOWN_SPEED=.15, CONTACT_FORCE_MAX=1800., HFE_MIN=.85, KFE_MIN=1.7)


def settled(distance, state, steps=30):
    """Feed a stable, supported stop at `distance` for steps*0.02 s (> .5 s); bounded by `steps`."""
    base = dict(distance=distance, speed=0., linear_speed=0., previous_linear_speed=.03, angular_speed=0., roll_deg=0., pitch_deg=0.,
                feet_supported=4, body_contact=False, belly_force_n=0., belly_contact_position=None, goal=[0., 0., 0.],
                min_hfe_abs=.4, min_kfe_abs=.8, cargo_lost=False)
    for _ in range(steps):
        state.update(base, .02)
    return state.phase


def test_stop_radius_is_shared_and_no_success_clause_changed():
    import loadshift_q.docking as docking
    assert docking.BRAKE_RADIUS == .075
    for name, value in SUCCESS_CONSTANTS.items():
        assert getattr(docking, name) == value, name
    cases = ((.10, "approach"), (.08, "approach"), (.07, "lower"), (.03, "lower"))  # .10 and .08 used to enter brake (limit was .15)
    for distance, phase in cases:
        assert settled(distance, docking.DockingState()) == phase
    batch = docking.BatchedDockingState(4, "cpu")
    count = 4
    sample = dict(distance=torch.tensor([c[0] for c in cases]), speed=torch.zeros(count), tilt=torch.zeros(count),
                  feet_supported=torch.full((count,), 4), belly_force_n=torch.zeros(count), min_hfe_abs=torch.full((count,), .4),
                  min_kfe_abs=torch.full((count,), .8), point=torch.full((count, 3), float("nan")), goal=torch.zeros(count, 3),
                  recent_point=torch.full((count, 3), float("nan")), recent=torch.zeros(count, dtype=torch.bool),
                  body_contact=torch.zeros(count, dtype=torch.bool), previous_linear_speed=torch.full((count,), .03),
                  cargo_lost=torch.zeros(count, dtype=torch.bool), linear_speed=torch.zeros(count), angular_speed=torch.zeros(count))
    for _ in range(30):
        batch.update(sample, .02, torch.ones(count, dtype=torch.bool))
    assert batch.phase.tolist() == [0, 0, 2, 2]


def test_height_potential_is_ground_referenced_and_peaks_at_level_pad_contact():
    from loadshift_q.isaac.delivery import height_potential, PAD_BOTTOM
    assert PAD_BOTTOM == .115
    heights = torch.linspace(0., .4, 4001)  # base height above the real ground [m]
    reference = height_potential(heights, torch.tensor(0.))
    for ground in (0., .02, .04, .30, -.10):  # flat plane, marker lifts, a raised rough patch, a sunken one
        value = height_potential(heights + ground, torch.tensor(ground))
        assert torch.allclose(value, reference, atol=1.e-6)  # same real height, same potential, wherever the ground is
    assert abs(float(heights[reference.argmax()]) - PAD_BOTTOM) < 1.e-3 and float(reference.max()) > .9999
    old = lambda z, marker: torch.exp(-25. * (z - marker - PAD_BOTTOM).square())  # the previous reference: the floating marker
    assert abs(float(heights[old(heights, .02).argmax()]) - .135) < 1.e-3 and abs(float(heights[old(heights, .04).argmax()]) - .155) < 1.e-3


def test_approach_speed_contract_fast_passes_slow_fails_and_the_clock_resets_per_world():
    from types import SimpleNamespace
    from loadshift_q.docking import BatchedDockingState
    from loadshift_q.isaac.delivery import DeliveryCfg, approach_time_cost
    from loadshift_q.mission_speed import ApproachClock, approach_deadline, speed_for_level
    # commands helper: stage 1 walks at .55 m/s, later stages slower; the deadline grows with the stage
    assert speed_for_level(0) == .55 and [speed_for_level(n) for n in (1, 5, 8)] == pytest.approx([.55 / 1.08, .55 / 1.4, .55 / 1.64])
    assert [approach_deadline(n) for n in (0, 1, 4, 8)] == [8., 9.5, 14., 20.]
    # three worlds on the real docking machine: A stops at 3 s (fast), B at 8.5 s (slow for stage 1), C never gets inside the stop radius
    count, dt = 3, .02
    batch, clock = BatchedDockingState(count, "cpu"), ApproachClock(count, "cpu")
    assert clock.time_s.isnan().all() and not clock.verified(0).any()
    sample = dict(speed=torch.zeros(count), tilt=torch.zeros(count), feet_supported=torch.full((count,), 4), belly_force_n=torch.zeros(count),
                  min_hfe_abs=torch.full((count,), .4), min_kfe_abs=torch.full((count,), .8), point=torch.full((count, 3), float("nan")),
                  goal=torch.zeros(count, 3), recent_point=torch.full((count, 3), float("nan")), recent=torch.zeros(count, dtype=torch.bool),
                  body_contact=torch.zeros(count, dtype=torch.bool), previous_linear_speed=torch.full((count,), .03),
                  cargo_lost=torch.zeros(count, dtype=torch.bool), linear_speed=torch.zeros(count), angular_speed=torch.zeros(count))
    for step in range(1, 501):  # 10 s, fixed bound
        sample["distance"] = torch.tensor([1. if step < 150 else .03, 1. if step < 425 else .03, 1.])
        batch.update(sample, dt, torch.ones(count, dtype=torch.bool))
        clock.update(batch.phase, torch.full((count,), step * dt))
    fast, slow, never = clock.time_s.tolist()  # supported stop = brake .5 s after entering the stop radius; the worlds sat in lower for seconds afterwards
    assert fast == pytest.approx(3.5, abs=.05) and slow == pytest.approx(9., abs=.05) and math.isnan(never)  # recorded once, never overwritten
    assert clock.verified(0).tolist() == [True, False, False]  # stage 1 deadline 8 s: fast passes, slow and never-stopped fail
    assert clock.verified(1).tolist() == [True, True, False]  # stage 2 deadline 9.5 s admits the slow one
    clock.reset(torch.tensor([0]))  # a new episode in world A only
    assert clock.time_s.isnan().tolist() == [True, False, True] and clock.time_s[1] == slow
    clock.update(torch.tensor([2, 2, 2]), torch.full((count,), .6))
    assert clock.time_s.tolist() == pytest.approx([.6, slow, .6])  # A records its new episode; B keeps its first stop
    # the time cost applies only while approaching or braking (still worlds; walking worlds pay only for missing progress since 2026-10-09)
    still = SimpleNamespace(dock=SimpleNamespace(phase=torch.tensor([0, 1, 2, 3, 4])), command_manager=SimpleNamespace(get_command=lambda _: torch.zeros(5, 3)),
                            goal=torch.zeros(5, 3), scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_pos_w=SimpleNamespace(torch=torch.tensor([[2., 0., .5]]*5))))},
                            previous_distance=torch.full((5,), 2.), step_dt=.02)
    assert approach_time_cost(still).tolist() == [1., 1., 0., 0., 0.]
    cfg = DeliveryCfg()
    cost = cfg.rewards.approach_time.weight * approach_time_cost(still)
    assert cost.tolist() == [-4., -4., 0., 0., 0.], 'strengthen late approach without penalizing learned lowering/hold'


@pytest.fixture(scope="module")
def sim(tmp_path_factory):
    asset = tmp_path_factory.mktemp("asset") / "anymal_c_box.usda"
    runpy.run_path(str(ROOT / "scripts/build_asset.py"))["build_box"](SOURCE.resolve(), asset)
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}  # CPU only, never the production GPU
    try:
        done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(asset)], cwd=ROOT, env=environment,
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=WORKER_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        pytest.fail(f"CPU simulator worker exceeded {WORKER_TIMEOUT_S} s")
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT_JSON:")]
    assert lines, f"worker exit {done.returncode}\n{done.stderr[-2000:]}\n{done.stdout[-1500:]}"
    return json.loads(lines[-1][len("RESULT_JSON:"):])


@needs_source
def test_actor_input_layout_is_still_49_wide_with_the_phase_flag_last(sim):
    assert sim["policy_input"] == {"width": 49, "last_column_is_dock_phase": True}  # no goal observation appended


@needs_source
def test_walking_command_continues_to_the_inner_stop_radius(sim):
    from loadshift_q.mission_speed import speed_for_level
    speed = sim["command_speed_by_goal_distance"]
    for far in ("0.2", "0.1", "0.08"):  # old stop radius was .15: .10 and .08 used to be zero; stage 1 walks at .55 m/s (was .35)
        assert all(abs(v - speed_for_level(0)) < 1.e-4 for v in speed[far]), speed
    for near in ("0.07", "0.03"):
        assert all(v == 0. for v in speed[near]), speed


@needs_source
def test_height_potential_uses_real_ground_not_the_floating_marker(sim):
    wiring = sim["potential"]
    assert wiring["flat_marker_z"] == pytest.approx([.02, .02], abs=1.e-6) and wiring["flat_ground"] == [0., 0.]
    assert wiring["patch_ground"] == pytest.approx([0., .30], abs=1.e-6) and wiring["patch_marker_z"] == pytest.approx([.02, .32], abs=1.e-6)
    assert wiring["rough_marker_z"] == pytest.approx([.14, .34], abs=1.e-6)  # rough lift is .04
    assert wiring["wiring_error"] < 1.e-6  # dock_potential - fold term == height_potential(base z, goal_ground)
    assert wiring["marker_moved_potential_change"] == 0.  # lifting the marker 5 m changes nothing
    assert wiring["ground_moved_potential_change"] > .1  # moving the real ground does
    assert sim["pad_bottom_from_imported_model_m"] == pytest.approx(.115, abs=1.e-4)


@needs_source
def test_cargo_motion_reward_removes_base_rotation(sim):
    reward = sim["cargo_motion"]
    assert reward["matches_relative_velocity"] < 1.e-6 and reward["matches_independent_formula"] < 1.e-5
    # Cargo riding the rotating base rigidly: no cargo motion at all, yet the old robot-COM difference paid for the rotation.
    assert reward["rotation_speed_rad_s"] > 1. and reward["new_value"] < 1.e-6 and reward["legacy_value"] > .05


@needs_source
def test_deferred_rough_reset_keeps_finished_worlds_and_records_each_once(sim):
    d = sim["deferred"]
    assert d["initial_reset_native"] and not d["initial_waiting"]
    initial = sim["initial"]
    assert initial["done"] and all(.05 < v <= 2.1 for v in initial["goal_distance"]) and initial["goal_ground"] == [0., 0.]
    assert d["first"]["recorded"] == [1] and d["first"]["state_unchanged"]
    assert d["second"]["recorded"] == [0] and d["second"]["state_unchanged"]  # world 1 already waits: not recorded again
    assert d["third"]["recorded"] == [] and d["third"]["state_unchanged"]
    assert d["native_after_switch_off"]["recorded"] == [1] and d["native_after_switch_off"]["episode_length_reset"]
    assert d["native_after_switch_off"]["waiting_after"] == [True, False]
    assert sim["default_defer_rough_reset"] is False


@needs_source
def test_gui_world_index_drives_camera_and_panel(sim):
    gui = sim["gui"]
    assert gui["camera_target_matches_selected_world"] and gui["camera_target_far_from_world_0"]
    assert gui["panel_shows_selected_world"]


def worker(asset):
    import copy
    import types

    sys.path.insert(0, str(ROOT / "src"))
    from isaaclab.app import launch_simulation
    from loadshift_q.isaac import delivery as dm

    cfg = dm.DeliveryCfg()
    result = {"default_defer_rough_reset": cfg.defer_rough_reset}
    cfg.scene.robot.spawn.usd_path = asset
    cfg.defer_rough_reset = True  # the initial reset must still be native
    cfg.scene.num_envs, cfg.scene.env_spacing = 2, 8.
    cfg.sim.physics = copy.deepcopy(cfg.sim.physics.newton_mjwarp)
    cfg.sim.physics.solver_cfg.nconmax, cfg.sim.physics.solver_cfg.njmax = 64, 256
    cfg.sim.visualizer_cfgs = []
    cfg.scene.robot.actuators["legs"].armature = .01
    cfg.sim.device = "cpu"
    with launch_simulation(cfg, {"headless": True, "device": "cpu"}):
        env = dm.DeliveryEnv(cfg)
        env.reset()
        robot = env.scene["robot"].data
        command = env.command_manager.get_term("base_velocity")
        result["pad_bottom_from_imported_model_m"] = env.physics_audit["belly_pad_bottom_m"]
        policy_input = env.observation_manager.compute()["policy"]
        result["policy_input"] = dict(width=int(policy_input.shape[-1]), last_column_is_dock_phase=bool(torch.equal(policy_input[:, -1], (env.dock.phase >= 2).float())))
        result["initial"] = dict(done=env._initial_reset_done, goal_distance=env.distance.tolist(), goal_ground=env.goal_ground.tolist())

        # 1. the walking command goes on until the inner stop radius
        xy = robot.root_link_pos_w.torch[:, :2].clone()
        speeds = {}
        for distance in (.20, .10, .08, .07, .03):
            env.goal[:, :2] = xy + torch.tensor([distance, 0.])
            env._command()
            speeds[str(distance)] = torch.linalg.vector_norm(command.vel_command_b[:, :2], dim=-1).tolist()
        result["command_speed_by_goal_distance"] = speeds

        # 2. height potential: real ground, not the marker
        env.set_goal_ground_height(None, 0.)
        fold = env.fold_ids
        fold_term = lambda: torch.exp(-2. * (robot.joint_pos.torch[:, fold] - robot.default_joint_pos.torch[:, fold] * 3.6).square().mean(-1))
        wiring = dict(flat_ground=env.goal_ground.tolist(), flat_marker_z=env.goal[:, 2].tolist())
        base_potential = dm.dock_potential(env)
        env.set_goal_ground_height([1], .30)
        wiring.update(patch_ground=env.goal_ground.tolist(), patch_marker_z=env.goal[:, 2].tolist())
        potential = dm.dock_potential(env)
        expected = fold_term() + dm.height_potential(robot.root_link_pos_w.torch[:, 2], env.goal_ground)
        wiring["wiring_error"] = float((potential - expected).abs().max())
        wiring["ground_moved_potential_change"] = float((potential - base_potential).abs().max())
        env.goal[:, 2] = 5.  # lifting the marker must not matter
        wiring["marker_moved_potential_change"] = float((dm.dock_potential(env) - potential).abs().max())
        env.cfg.level = 3
        env.set_goal_ground_height(None, torch.tensor([.10, .30]))
        wiring["rough_marker_z"] = env.goal[:, 2].tolist()
        env.cfg.level = 0
        env.set_goal_ground_height(None, 0.)
        result["potential"] = wiring

        # 3. cargo_motion: base rotating about y at 1.5 rad/s with the cargo riding it rigidly (v = omega x offset)
        cargo = env.scene["cargo"].data
        spin = torch.zeros(2, 6)
        spin[:, 4] = 1.5
        env.scene["robot"].write_root_com_velocity_to_sim_index(root_velocity=spin)
        carried_cargo = torch.zeros(2, 6)
        carried_cargo[:, :3] = torch.cross(spin[:, 3:], cargo.root_com_pos_w.torch - robot.root_com_pos_w.torch, dim=-1)
        env.scene["cargo"].write_root_com_velocity_to_sim_index(root_velocity=carried_cargo)
        env.sim.forward()
        new = dm.cargo_motion(env)
        carried = robot.root_com_lin_vel_w.torch + torch.cross(robot.root_ang_vel_w.torch, cargo.root_com_pos_w.torch - robot.root_com_pos_w.torch, dim=-1)
        from isaaclab.utils import math as math_utils
        explicit = math_utils.quat_apply_inverse(robot.root_link_quat_w.torch, cargo.root_com_lin_vel_w.torch - carried).square().sum(-1)
        legacy = (cargo.root_lin_vel_w.torch - robot.root_lin_vel_w.torch).square().sum(-1)
        result["cargo_motion"] = dict(matches_relative_velocity=float((new - env.cargo_relative_velocity.square().sum(-1)).abs().max()),
                                      matches_independent_formula=float((new - explicit).abs().max()),
                                      rotation_speed_rad_s=float(torch.linalg.vector_norm(robot.root_ang_vel_w.torch, dim=-1).min()),
                                      new_value=float(new.max()), legacy_value=float(legacy.min()))
        env.reset()  # drop the injected spin before the reset checks

        # 4. deferred rough reset
        env.cfg.defer_rough_reset = True
        for _ in range(4):
            env.step(torch.zeros(2, 12))
        result["deferred"] = {"initial_reset_native": env._initial_reset_done, "initial_waiting": bool(env.rough_waiting.any())}
        snapshot = lambda: (robot.root_link_pos_w.torch.clone(), env.episode_length_buf.clone())
        unchanged = lambda a, b: bool(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
        record = lambda ids: sorted(e["env_index"] for e in env.last_episodes)
        before = snapshot()
        env._reset_idx(torch.tensor([1]))
        result["deferred"]["first"] = dict(recorded=record(None), state_unchanged=unchanged(before, snapshot()))
        env.rough_waiting[1] = True  # the workflow does this after the step in which world 1 finished
        env._reset_idx(torch.tensor([0, 1]))
        result["deferred"]["second"] = dict(recorded=record(None), state_unchanged=unchanged(before, snapshot()))
        env.rough_waiting[:] = True
        env._reset_idx(torch.tensor([0, 1]))
        result["deferred"]["third"] = dict(recorded=record(None), state_unchanged=unchanged(before, snapshot()))
        env.cfg.defer_rough_reset = False
        env._reset_idx(torch.tensor([1]))  # every world is still marked waiting; a native reset frees world 1 only
        result["deferred"]["native_after_switch_off"] = dict(recorded=record(None), episode_length_reset=int(env.episode_length_buf[1]) == 0,
                                                             waiting_after=env.rough_waiting.tolist())

        # 5. one GUI world: camera and panel follow gui_env_index
        recorded = []
        env.sim.set_camera_view = lambda eye, target: recorded.append((eye, target))
        env.gui_env_index, env.camera_mode = 1, "follow"
        env._camera()
        p1, p0 = robot.root_link_pos_w.torch[1].tolist(), robot.root_link_pos_w.torch[0].tolist()
        target = recorded[-1][1]
        shown = []
        stub = types.SimpleNamespace(TreeNodeFlags_=types.SimpleNamespace(default_open=0), collapsing_header=lambda *a: True,
                                     text=lambda t: shown.append(t), text_wrapped=lambda *a: None, button=lambda *a: False,
                                     same_line=lambda: None, new_line=lambda: None)
        sys.modules["imgui_bundle"] = types.SimpleNamespace(imgui=stub)
        env.distance[0], env.distance[1] = .45, 1.23
        env.dock.phase[0], env.dock.phase[1] = 0, 3
        env._ui()
        result["gui"] = dict(camera_target_matches_selected_world=max(abs(a - b) for a, b in zip(target, p1)) < 1.e-5,
                             camera_target_far_from_world_0=math.dist(target, p0) > 1.,
                             panel_shows_selected_world=any("1.23 m" in t and "hold" in t for t in shown))
        env.close()
    print("RESULT_JSON:" + json.dumps(result), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
