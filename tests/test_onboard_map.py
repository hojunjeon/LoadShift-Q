"""Onboard elevation mapping model (2026-10-23): occlusion, rolling map memory, unknown cells."""
import math
import torch
import pytest
from loadshift_q import onboard_map as om
from loadshift_q.height_map import HeightGrid


@pytest.fixture
def quiet(monkeypatch):
    for name in ('OUTLIER_P', 'DEPTH_NOISE_BASE_M', 'DEPTH_NOISE_QUAD'):monkeypatch.setattr(om, name, 0.)


def wall_grid():
    """Flat ground at z=0 with a 1 m high wall at x in [1.5, 1.7] (0.05 m nodes over -4..8 m)."""
    n = 241;axis = torch.arange(n)*.05-4.
    h = torch.zeros(n, n);h[(axis >= 1.5)&(axis <= 1.7), :] = 1.
    return HeightGrid(h, (-4., -4.), .05)


def test_wall_hides_the_ground_behind_it(quiet):
    grid = wall_grid();rays = om.camera_rays(om.CAMERAS[:1])
    pos = torch.tensor([[0., 0., .55]]);cs = (torch.ones(1, 1), torch.zeros(1, 1))
    pts, valid, _ = om.cast(grid, pos, cs, rays)
    assert valid.any()
    hx = pts[0, valid[0], 0]
    assert (hx <= 1.75).all()  # nothing measured behind the wall
    m = om.RollingMap(1);m.reset(torch.tensor([0]));m.offset.zero_();m.update(pts, valid)
    xy = torch.tensor([[[1.0, 0.], [1.6, 0.], [2.5, 0.]]])
    h, known = m.sample(xy)
    assert known[0, 2].item() is False             # behind the wall: unknown
    assert known[0, 1].item() and h[0, 1] == pytest.approx(1., abs=.05)  # the wall top is seen


def test_map_remembers_cells_out_of_view_and_forgets_after_rolling(quiet):
    grid = HeightGrid(torch.zeros(241, 241), (-4., -4.), .05);rays = om.camera_rays()
    m = om.RollingMap(1);m.reset(torch.tensor([0]));m.offset.zero_()
    pts, valid, _ = om.cast(grid, torch.tensor([[0., 0., .55]]), (torch.ones(1, 1), torch.zeros(1, 1)), rays)
    m.update(pts, valid)
    h, known = m.sample(torch.tensor([[[1.2, 0.]]]))
    assert known.item() and abs(h.item()) < 1e-5
    # a cell 6.4 m away maps to the same slot but is another world cell: unknown, not the remembered value
    h2, known2 = m.sample(torch.tensor([[[1.2+om.MAP_CELLS*om.MAP_RESOLUTION_M, 0.]]]))
    assert known2.item() is False


def test_reset_forgets_and_offset_misplaces_the_map(quiet):
    grid = wall_grid();rays = om.camera_rays(om.CAMERAS[:1])
    m = om.RollingMap(2);m.reset(torch.tensor([0, 1]));m.offset.zero_();m.offset[1] = torch.tensor([.3, 0., .1])
    pos = torch.tensor([[0., 0., .55], [0., 0., .55]]);cs = (torch.ones(2, 1), torch.zeros(2, 1))
    pts, valid, _ = om.cast(grid, pos, cs, rays);m.update(pts, valid)
    h, known = m.sample(torch.tensor([[[1.6, 0.]], [[1.9, 0.]]]))
    assert known.all() and h[0, 0] == pytest.approx(1., abs=.05) and h[1, 0] == pytest.approx(1.1, abs=.05)  # shifted 0.3 m, raised 0.1 m
    m.reset(torch.tensor([0]))
    assert m.sample(torch.tensor([[[1.6, 0.]], [[1.9, 0.]]]))[1][0, 0].item() is False


def test_rays_and_noise_defaults():
    o, d = om.camera_rays()
    assert o.shape == d.shape == (4*32*20, 3) and torch.allclose(d.norm(dim=-1), torch.ones(len(d)))
    assert (d[:, 2] < .3).all()  # tilted down 30 deg, half vfov 29 deg
    assert om.VERSION == 'onboard-depth4-points-map64-v2'


def test_fusion_averages_repeated_noisy_views():
    """Inverse-variance fusion: 50 noisy views of flat ground average to within 2 cm at 2..2.5 m range."""
    grid = HeightGrid(torch.zeros(241, 241), (-4., -4.), .05);rays = om.camera_rays(om.CAMERAS[:1])
    g = torch.Generator().manual_seed(0)
    m = om.RollingMap(1);m.reset(torch.tensor([0]), generator=g);m.offset.zero_()
    pos = torch.tensor([[0., 0., .55]]);cs = (torch.ones(1, 1), torch.zeros(1, 1))
    q = torch.tensor([[[2.0, 0.], [2.5, .3]]])
    for _ in range(50):
        pts, valid, sigma = om.cast(grid, pos, cs, rays, generator=g);m.update(pts, valid, sigma)
    h, known = m.sample(q)
    assert known.all() and h.abs().max().item() < .02


def test_chunked_update_and_sample_touch_only_their_envs():
    grid = wall_grid();rays = om.camera_rays(om.CAMERAS[:1])
    m = om.RollingMap(3);m.reset(torch.tensor([0, 1, 2]));m.offset.zero_()
    pos = torch.tensor([[0., 0., .55]]);cs = (torch.ones(1, 1), torch.zeros(1, 1))
    pts, valid, sigma = om.cast(grid, pos, cs, rays)
    m.update(pts, valid, sigma, env_ids=torch.tensor([1]))
    q = torch.tensor([[[1.6, 0.]]])
    assert m.sample(q, env_ids=torch.tensor([1]))[1].item() and not m.sample(q, env_ids=torch.tensor([0]))[1].item() and not m.sample(q, env_ids=torch.tensor([2]))[1].item()


def test_env_scan_terms_read_the_onboard_map_and_the_critic_keeps_the_truth(monkeypatch):
    """With ONBOARD_PERCEPTION the actor's scans come from the onboard map (unknown points read 0 with known flag 0 before any sweep),
    the truth_scans term is the ground-truth scan, and the believed goal carries the drift."""
    from types import SimpleNamespace as NS
    import loadshift_q.goal_reach as task
    import loadshift_q.isaac.goal_reach as env_module
    monkeypatch.setattr(task, 'ONBOARD_PERCEPTION', True)
    grid = wall_grid()
    robot = NS(data=NS(root_link_pos_w=NS(torch=torch.tensor([[0., 0., .55]])), root_link_quat_w=NS(torch=torch.tensor([[0., 0., 0., 1.]]))))
    env = NS(scene={'robot': robot}, cfg=NS(evaluation=True), height_grid=grid, onboard_map=om.RollingMap(1), goal=torch.tensor([[3., 0., 0.]]),
             goal_drift=torch.tensor([[.2, -.1]]))
    env.onboard_map.reset(torch.tensor([0]))
    assert env_module.scan_known(env).sum().item() == 0 and env_module.height_scan(env).abs().max().item() == 0
    truth = env_module.truth_scans(env)
    assert truth.shape == (1, task.ONBOARD_INPUTS) and truth.abs().max().item() > 0
    pts, valid, sigma = om.cast(grid, robot.data.root_link_pos_w.torch, (torch.ones(1, 1), torch.zeros(1, 1)), om.camera_rays())
    env.onboard_map.update(pts, valid, sigma)
    known = env_module.scan_known(env)
    assert 0 < known.mean().item() < 1
    assert torch.allclose(env_module.observed_goal(env), torch.tensor([[3.2, -.1, 0.]]))


def test_cell_keys_never_equal_the_unseen_sentinel():
    m = om.RollingMap(1)
    xy = torch.tensor([[[0.05, -0.05], [-0.05, 0.05], [-0.05, -0.05], [0., 0.]]])
    key, _ = m._slots(xy)
    assert (key >= 0).all() and not m.sample(xy)[1].any()


def test_expand_onboard_keeps_actions_and_values(monkeypatch):
    """706-input actor / 723-input critic widened to the onboard layout: new actor columns (known flags) and critic columns (flags after the
    policy inputs, ground-truth scans at the end) start at zero, so the outputs do not change; Adam moments widen alike."""
    import loadshift_q.goal_reach as task
    monkeypatch.setattr(task, 'ONBOARD_PERCEPTION', True);monkeypatch.setattr(task, 'LAYOUT', 'goal-reach-1114-onboard-v1')
    g = torch.Generator().manual_seed(1)
    actor = torch.randn(8, 706, generator=g);critic = torch.randn(8, 723, generator=g)
    saved = {'iter': 5, 'infos': {'observation_layout': 'goal-reach-706-v3'},
             'actor_state_dict': {'mlp.0.weight': actor, 'mlp.0.bias': torch.zeros(8)},
             'critic_state_dict': {'mlp.0.weight': critic, 'mlp.0.bias': torch.zeros(8)},
             'optimizer_state_dict': {'state': {0: {'exp_avg': torch.ones(8, 706), 'exp_avg_sq': torch.ones(8, 706)},
                                                2: {'exp_avg': torch.ones(8, 723), 'exp_avg_sq': torch.ones(8, 723)}}, 'param_groups': []}}
    out = task.expand_onboard(saved)
    a, c = out['actor_state_dict']['mlp.0.weight'], out['critic_state_dict']['mlp.0.weight']
    assert a.shape == (8, 1114) and c.shape == (8, 723+816) and out['infos']['observation_layout'] == 'goal-reach-1114-onboard-v1'
    x_policy = torch.randn(3, 706, generator=g);x_priv = torch.randn(3, 17, generator=g)
    flags = torch.rand(3, 408, generator=g);truth = torch.randn(3, 408, generator=g)
    assert torch.allclose(torch.cat((x_policy, flags), 1)@a.T, x_policy@actor.T, atol=1e-5)
    assert torch.allclose(torch.cat((x_policy, flags, x_priv, truth), 1)@c.T, torch.cat((x_policy, x_priv), 1)@critic.T, atol=1e-5)
    assert out['optimizer_state_dict']['state'][2]['exp_avg'].shape == (8, 1539) and saved['actor_state_dict']['mlp.0.weight'].shape == (8, 706)


def test_sense_points_sees_in_front_not_behind_a_wall_nor_under_the_body(quiet):
    grid = wall_grid()
    pos = torch.tensor([[0., 0., .55]]);cs = (torch.ones(1, 1), torch.zeros(1, 1))
    q = torch.tensor([[[1.0, 0.], [1.6, 0.], [2.5, 0.], [0., 0.], [-2.0, 0.], [0., 2.0]]])
    pts, vis, sigma = om.sense_points(grid, pos, cs, q)
    assert vis[0].tolist() == [True, True, False, False, True, True]  # ahead, wall top, behind the wall, under the body, back and side cameras
    assert .5 < pts[0, 1, 2] < 1. and pts[0, 0, 2] == pytest.approx(0., abs=1e-4)  # the 1 m wall reads its highest face point in view
    m = om.RollingMap(1);m.reset(torch.tensor([0]));m.offset.zero_();m.update(pts, vis, sigma, splat=0)
    assert m.sample(q)[1][0].tolist() == [True, True, False, False, True, True]
