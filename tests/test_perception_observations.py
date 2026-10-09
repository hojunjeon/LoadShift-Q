"""The perceptive observation layout (perceptive-300-v1) on CPU: term order, dimensions, values and the height-scan noise.

Like tests/test_lower_goal_correction.py, the real Isaac Lab ObservationManager runs over the real DeliveryCfg on tensor mocks; no simulator.
Columns: 0..48 are the 49 legacy inputs (7 stock terms, then dock_phase), 49..52 goal_relative, 53..299 height_scan."""
import math
import random
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from isaaclab.managers import ObservationManager, ObservationTermCfg
from isaaclab.envs import ManagerBasedRLEnv
from loadshift_q.height_map import build_height_grid, sample_heights
from loadshift_q.isaac import delivery
from loadshift_q.isaac.delivery import (DeliveryCfg, DeliveryEnv, HeightNoise, MAP_DRIFT, SCAN_NOISE, goal_relative, height_scan, scan_offsets)

NAMES = [f"{leg}_{joint}" for leg in ("LF", "LH", "RF", "RH") for joint in ("HAA", "HFE", "KFE")]
TERMS = ["base_lin_vel", "base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions", "dock_phase"]


def slope_grid(gradient=(.1, 0.)):
    """The surface z = gradient . xy on [-5, 5]^2 as a real elevation grid."""
    corners = np.array([[-5., -5.], [5., -5.], [5., 5.], [-5., 5.]], dtype=np.float32)
    vertices = np.column_stack([corners, corners@np.array(gradient, dtype=np.float32)])
    return build_height_grid(vertices, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32), device="cpu")


def fake_env(positions, yaws, goals, *, goal_ground=None, grid=None, noise=None, perception=True, dtype=torch.float32):
    """A CPU stand-in for DeliveryEnv with just what the observation terms read; every stock input has its own constant so a moved column shows."""
    position, count = torch.tensor(positions, dtype=dtype), len(positions)
    half = torch.tensor(yaws, dtype=dtype)/2
    quaternion = torch.stack((torch.zeros_like(half), torch.zeros_like(half), half.sin(), half.cos()), -1)  # xyzw, yaw only
    default = torch.full((count, 12), .3, dtype=dtype)
    proxy = lambda tensor: NS(torch=tensor)
    data = NS(root_link_pos_w=proxy(position), root_link_quat_w=proxy(quaternion), root_lin_vel_w=proxy(torch.zeros(count, 3, dtype=dtype)),
        root_lin_vel_b=proxy(torch.tensor([[.1, .2, .3]]*count, dtype=dtype)), root_ang_vel_b=proxy(torch.tensor([[.4, .5, .6]]*count, dtype=dtype)),
        projected_gravity_b=proxy(torch.tensor([[.11, .12, -.99]]*count, dtype=dtype)),
        joint_pos=proxy(default+torch.arange(12, dtype=dtype).expand(count, 12)/10), default_joint_pos=proxy(default),
        joint_vel=proxy(torch.arange(12, dtype=dtype).expand(count, 12)/100+.5), default_joint_vel=proxy(torch.zeros(count, 12, dtype=dtype)))
    robot = NS(data=data, joint_names=NAMES, num_joints=12)
    robot.find_joints = lambda requested, preserve_order=False: ([NAMES.index(name) for name in requested], list(requested))
    command = NS(vel_command_b=torch.tensor([[.7, .8, .9]]*count, dtype=dtype))
    goal = torch.tensor(goals, dtype=dtype)
    return NS(cfg=DeliveryCfg(perception=perception), scene={"robot": robot}, num_envs=count, device="cpu", sim=NS(is_playing=lambda: True),
        goal=goal, goal_ground=torch.zeros(count, dtype=dtype) if goal_ground is None else torch.tensor(goal_ground, dtype=dtype),
        dock=NS(phase=torch.full((count,), 2, dtype=torch.long)), height_grid=grid, height_noise=noise,
        command_manager=NS(get_term=lambda _: command, get_command=lambda _: command.vel_command_b), action_manager=NS(action=torch.arange(12, dtype=dtype).expand(count, 12)/50))


def observe(env):
    manager = ObservationManager(env.cfg.observations, env)
    return manager, manager.compute()["policy"]


def test_the_cfg_lists_the_old_terms_then_dock_phase_then_the_two_new_terms():
    active = lambda cfg: [name for name, term in cfg.observations.policy.__dict__.items() if isinstance(term, ObservationTermCfg)]
    assert DeliveryCfg().perception is True
    assert active(DeliveryCfg()) == TERMS+["goal_relative", "height_scan"]
    assert active(DeliveryCfg(perception=False)) == TERMS  # exactly the old 49 inputs: no scan, no goal
    cfg = DeliveryCfg()
    cfg.perception = False;cfg.sync_perception()  # a flag set after construction takes effect when the env is built
    assert active(cfg) == TERMS
    cfg.perception = True;cfg.sync_perception();cfg.sync_perception()  # and the sync is idempotent
    assert active(cfg) == TERMS+["goal_relative", "height_scan"]
    assert cfg.observations.policy.enable_corruption is False  # the noise lives inside height_scan, never in the manager
    from loadshift_q.isaac.rsl_rl_cfg import LoadShiftQPPORunnerCfg
    assert LoadShiftQPPORunnerCfg().obs_groups == {"actor": ["policy"], "critic": ["policy"]}  # actor and critic both read the 300
    no_dock = DeliveryCfg(perception=False)
    no_dock.observations.policy.dock_phase = None;no_dock.perception = True
    with pytest.raises(ValueError, match="dock_phase"):no_dock.sync_perception()  # the baseline has no dock phase and no perceptive layout


def test_a_reassigned_stock_slot_would_have_moved_dock_phase_so_the_new_terms_are_added_last():
    # The reason sync_perception drops height_scan before adding it: AnymalCFlatEnvCfg leaves it as a None slot ahead of any attribute added later,
    # and Isaac Lab orders terms by that dict order.
    from isaaclab_tasks.contrib.velocity.config.anymal_c.flat_env_cfg import AnymalCFlatEnvCfg
    stock = AnymalCFlatEnvCfg().observations.policy
    stock.dock_phase = ObservationTermCfg(func=delivery.dock_phase)
    stock.height_scan = ObservationTermCfg(func=height_scan)  # the naive assignment
    order = [name for name, term in stock.__dict__.items() if isinstance(term, ObservationTermCfg)]
    assert order.index("height_scan") < order.index("dock_phase")  # dock_phase would no longer be column 48
    cfg = DeliveryCfg()
    names = [name for name, term in cfg.observations.policy.__dict__.items() if isinstance(term, ObservationTermCfg)]
    assert names.index("dock_phase") == 7 and names[-2:] == ["goal_relative", "height_scan"]


def test_the_observation_manager_gives_300_inputs_with_the_old_49_in_their_exact_columns():
    state = dict(positions=[[1., 2., .6], [-3., 1., .55]], yaws=[.4, -2.], goals=[[5., 2., .1], [-3., 6., .2]], goal_ground=[.1, .2])
    old_manager, old = observe(fake_env(**state, perception=False))
    new_manager, new = observe(fake_env(**state, grid=slope_grid(), perception=True))
    assert old.shape == (2, 49) and new.shape == (2, 300)
    assert old_manager.active_terms["policy"] == TERMS
    assert new_manager.active_terms["policy"] == TERMS+["goal_relative", "height_scan"]
    assert new_manager.group_obs_term_dim["policy"] == [(3,), (3,), (3,), (3,), (12,), (12,), (12,), (1,), (4,), (247,)]
    assert new_manager.group_obs_dim["policy"] == (300,)
    assert torch.equal(new[:, :49], old)  # columns 0..48 are bit for bit the legacy observation
    expected = {"base_lin_vel": [.1, .2, .3], "base_ang_vel": [.4, .5, .6], "projected_gravity": [.11, .12, -.99], "velocity_commands": [.7, .8, .9]}
    start = 0
    for name in TERMS[:4]:
        assert new[0, start:start+3].tolist() == pytest.approx(expected[name]) and start+3 <= 12;start += 3
    legacy_order = [NAMES.index(f"{leg}_{joint}") for joint in ("HAA", "HFE", "KFE") for leg in ("LF", "LH", "RF", "RH")]  # the official policy's joint order
    assert new[0, 12:24].tolist() == pytest.approx([i/10 for i in legacy_order])  # joint_pos_rel
    assert new[0, 24:36].tolist() == pytest.approx([.5+i/100 for i in legacy_order]) and new[0, 36:48].tolist() == pytest.approx([i/50 for i in range(12)])
    assert new[:, 48].tolist() == [1., 1.]  # dock_phase at column 48, as before
    assert torch.equal(new[:, 49:53], goal_relative(fake_env(**state, grid=slope_grid())))
    assert torch.equal(new[:, 53:], height_scan(fake_env(**state, grid=slope_grid())))


def test_the_scan_points_are_x_major_from_behind_right_to_ahead_left():
    x, y = scan_offsets("cpu")
    assert x.shape == y.shape == (247,)
    assert (x[0].item(), y[0].item()) == pytest.approx((-.5, -.6)) and (x[12].item(), y[12].item()) == pytest.approx((-.5, .6))
    assert (x[13].item(), y[13].item()) == pytest.approx((-.4, -.6)) and (x[246].item(), y[246].item()) == pytest.approx((1.3, .6))
    assert torch.allclose(x.reshape(19, 13)[:, 0], torch.arange(19)*.1-.5, atol=1.e-6) and torch.allclose(y.reshape(19, 13)[0], torch.arange(13)*.1-.6, atol=1.e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_goal_relative_is_the_yaw_frame_goal_distance_and_ground_rise_clipped(dtype):
    flat = build_height_grid(np.array([[-5, -5, .1], [5, -5, .1], [5, 5, .1], [-5, 5, .1]], dtype=np.float32), np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32), device="cpu")
    base = [1., 2., .6]  # the ground under it is z = .1
    cases = [  # yaw, goal xyz, ground under the goal -> clip(x/8), clip(y/8), clip(distance/8), clip(rise/2)
        (0., [5., 2., .4], .3, [.5, 0., .5, .1]),  # 4 m ahead, the destination .2 m higher
        (math.pi/2, [1., 6., .4], .3, [.5, 0., .5, .1]),  # the same goal seen from a base turned 90 degrees is again straight ahead
        (0., [-19., 22., .4], .3, [-1., 1., 1., .1]),  # 20 m behind and 20 m to the left: x and y clip at +-1, the 28 m distance at 1
        (0., [1., -1., .4], -1.5, [0., -3/8, 3/8, -.8]),  # 3 m to the right of the heading; the destination 1.6 m below the base's ground
        (0., [1., 2., .4], 5., [0., 0., 0., 1.]),  # on the base's xy; a destination 4.9 m up clips at 1
        (math.pi, [2., 2., .4], .1, [-1/8, 0., 1/8, 0.])]  # 1 m along world +x is straight behind a base that faces -x
    env = fake_env([base]*len(cases), [c[0] for c in cases], [c[1] for c in cases], goal_ground=[c[2] for c in cases], grid=flat, dtype=dtype)
    got = goal_relative(env)
    assert got.shape == (len(cases), 4) and got.dtype == dtype
    assert torch.allclose(got, torch.tensor([c[3] for c in cases], dtype=dtype), atol=1.e-6)
    assert goal_relative(fake_env([[0., 0., .6]], [0.], [[100., 0., 0.]], goal_ground=[0.], grid=flat))[0, :3].tolist() == [1., 0., 1.]


def test_height_scan_is_base_height_minus_ground_minus_half_a_metre_in_the_yaw_frame():
    grid = slope_grid((.1, 0.))  # the ground rises .1 m per metre along world x
    env = fake_env([[0., 0., .6]], [0.], [[3., 0., 0.]], grid=grid)
    x, y = scan_offsets("cpu")
    scan = height_scan(env)[0]
    assert scan.shape == (247,)
    assert torch.allclose(scan, .6-.1*x-.5, atol=1.e-5)  # base_z - ground - .5, positive where the ground is lower
    turned = fake_env([[0., 0., .6]], [math.pi/2], [[3., 0., 0.]], grid=grid)  # forward is now world +y, left is world -x
    assert torch.allclose(height_scan(turned)[0], .6-.1*(-y)-.5, atol=1.e-5)
    steep = fake_env([[0., 0., .6]], [0.], [[3., 0., 0.]], grid=slope_grid((2., 0.)))  # far steps clip at +-1
    values = height_scan(steep)[0]
    assert values.min().item() == -1. and values.max().item() <= 1. and (values == -1.).any()
    flat_plane = fake_env([[0., 0., .6]], [0.], [[3., 0., 0.]], grid=None)  # a flat plane (no grid) is the ground at z = 0
    assert torch.allclose(height_scan(flat_plane), torch.full((1, 247), .1), atol=1.e-6)


def test_before_the_env_exists_the_terms_return_zeros_of_their_shape():
    early = NS(num_envs=3, device="cpu")  # what the observation manager's first dimension probe sees, before DeliveryEnv.__init__ finishes
    assert goal_relative(early).shape == (3, 4) and not goal_relative(early).any()
    probe = fake_env([[0., 0., .6]]*3, [0.]*3, [[1., 0., 0.]]*3)
    del probe.height_grid, probe.height_noise
    assert height_scan(probe).shape == (3, 247) and torch.allclose(height_scan(probe), torch.full((3, 247), .1), atol=1.e-6)  # no grid, no noise yet


def test_the_same_seed_gives_the_same_noise_and_other_seeds_other_noise():
    def run(seed):
        noise = HeightNoise(6, seed, "cpu")
        env = fake_env([[0., 0., .6]]*6, [0.]*6, [[3., 0., 0.]]*6, grid=slope_grid(), noise=noise)
        return [height_scan(env) for _ in range(3)], noise.offset.clone()
    (first, offset), (again, offset_again), (other, offset_other) = run(11), run(11), run(12)
    assert all(torch.equal(a, b) for a, b in zip(first, again)) and torch.equal(offset, offset_again)  # an evaluation trial is reproducible
    assert not torch.equal(first[0], first[1])  # fresh per-point noise at every observation
    assert not torch.equal(first[0], other[0]) and not torch.equal(offset, offset_other)


def test_worlds_get_different_offsets_and_noise_stays_inside_its_ranges():
    noise = HeightNoise(4096, 3, "cpu")
    assert noise.offset.abs().max() <= MAP_DRIFT+1.e-7 and len(torch.unique(noise.offset[:64])) == 64  # one drift per world, all different
    assert noise.offset.std().item() == pytest.approx(MAP_DRIFT/math.sqrt(3), rel=.1) and abs(noise.offset.mean().item()) < .002
    jitter = noise.points(4096)
    assert jitter.shape == (4096, 247) and jitter.abs().max() <= SCAN_NOISE+1.e-7 and jitter.std().item() == pytest.approx(SCAN_NOISE/math.sqrt(3), rel=.05)
    grid = slope_grid()
    clean = height_scan(fake_env([[0., 0., .6]]*64, [0.]*64, [[3., 0., 0.]]*64, grid=grid))
    noisy = height_scan(fake_env([[0., 0., .6]]*64, [0.]*64, [[3., 0., 0.]]*64, grid=grid, noise=HeightNoise(64, 5, "cpu")))
    assert (noisy-clean).abs().max() <= SCAN_NOISE+MAP_DRIFT+1.e-5  # height noise adds at most the two terms to the scan
    assert (noisy-clean).abs().max() > SCAN_NOISE/2  # and it really is applied
    per_world = (noisy-clean).mean(1)
    assert per_world.std() > .005  # the worlds disagree: each has its own drift


def test_the_height_noise_never_touches_another_random_stream():
    torch.manual_seed(5);np.random.seed(5);random.seed(5)
    before = (torch.get_rng_state().clone(), np.random.get_state()[1].copy(), random.getstate())
    noise = HeightNoise(32, 9, "cpu")
    env = fake_env([[0., 0., .6]]*32, [0.]*32, [[3., 0., 0.]]*32, grid=slope_grid(), noise=noise)
    for _ in range(3):observe(env)  # the real manager, as the env calls it twice per step
    noise.redraw(torch.tensor([1, 5, 7]))
    noise.points(32)
    after = (torch.get_rng_state(), np.random.get_state()[1], random.getstate())
    assert torch.equal(before[0], after[0]) and np.array_equal(before[1], after[1]) and before[2] == after[2]
    expected = torch.rand(3)
    torch.manual_seed(5);assert torch.equal(torch.rand(3), expected)  # the global stream is exactly where it was left


def test_a_restarted_world_redraws_its_drift_and_the_others_keep_theirs(monkeypatch):
    resets = []
    monkeypatch.setattr(ManagerBasedRLEnv, "_reset_idx", lambda self, env_ids: resets.append(env_ids.tolist()))
    env = DeliveryEnv.__new__(DeliveryEnv)
    env.cfg = NS(defer_rough_reset=False, evaluation=False)
    env.height_noise = HeightNoise(8, 21, "cpu")
    before = env.height_noise.offset.clone()
    DeliveryEnv._reset_idx(env, torch.tensor([1, 4], dtype=torch.int32))  # the env passes int32 ids
    after = env.height_noise.offset
    changed = (after != before).nonzero().flatten().tolist()
    assert resets == [[1, 4]] and changed == [1, 4] and after.abs().max() <= MAP_DRIFT
    env.height_noise = None  # an env of the legacy layout has no noise and nothing to redraw
    DeliveryEnv._reset_idx(env, torch.tensor([0]))
    assert len(resets) == 2


def test_the_grid_belongs_to_the_env_and_closing_it_releases_it(monkeypatch):
    closed = []
    monkeypatch.setattr(ManagerBasedRLEnv, "close", lambda self: closed.append(True), raising=False)
    env = DeliveryEnv.__new__(DeliveryEnv)
    env.height_grid, env.height_noise = None, HeightNoise(2, 1, "cpu")
    grid = slope_grid()
    env.set_height_grid(grid)
    assert env.height_grid is grid
    env.close()
    assert closed == [True] and env.height_grid is None and env.height_noise is None  # a closed batch's grid never survives


def test_a_non_finite_pose_gives_a_non_finite_row_never_a_crash_and_chunking_changes_nothing(monkeypatch):
    env = fake_env([[0., 0., .6], [float("nan"), 1., .6], [1., 0., .6]], [0., 0., .3], [[3., 0., 0.]]*3, grid=slope_grid())
    scan, goal = height_scan(env), goal_relative(env)
    assert torch.isfinite(scan[[0, 2]]).all() and torch.isnan(scan[1]).all() and torch.isnan(goal[1]).any()  # the workflow's numerical-failure check sees it
    many = fake_env([[i*.1, -i*.05, .6] for i in range(10)], [i*.2 for i in range(10)], [[3., 0., 0.]]*10, grid=slope_grid())
    whole = height_scan(many)
    monkeypatch.setattr(delivery, "SCAN_CHUNK", 3)
    assert torch.equal(height_scan(many), whole)  # 4 chunks of 3 worlds give the same scan as one pass
