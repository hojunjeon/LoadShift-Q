"""Receding-horizon route and footholds on the onboard map (2026-10-28)."""
import math
import torch
from loadshift_q import onboard_map as om, route_field as rf


def mapped(height, center=(0., 0.), seen=None, envs=1):
    """A RollingMap whose every cell around center holds height(x, y) (seen(x, y) False: never measured)."""
    m = om.RollingMap(envs);m.offset[:] = 0.;res = m.resolution;n = m.cells
    c0 = torch.floor(torch.tensor(center)/res)-n//2;k = torch.arange(n, dtype=torch.float32)
    gx, gy = torch.meshgrid(k, k, indexing='ij');x = (c0[0]+gx+.5)*res;y = (c0[1]+gy+.5)*res
    z = height(x, y);ok = torch.ones_like(z, dtype=torch.bool) if seen is None else seen(x, y)
    pts = torch.stack((x, y, z), -1).view(1, -1, 3).expand(envs, -1, -1).clone()
    m.update(pts, ok.view(1, -1).expand(envs, -1), splat=0)
    return m


def feet(base=(0., 0.), z=0.):
    nominal = torch.tensor(rf.fp.NOMINAL_FEET, dtype=torch.float32)
    return torch.cat((nominal+torch.tensor(base), torch.full((4, 1), z)), -1)[None]


def plan(m, goal, **kw):
    return rf.plan(m, torch.zeros(1, 2), feet(), torch.tensor([goal], dtype=torch.float32), **kw)


def test_flat_ground_route_points_at_the_goal_and_every_foothold_is_its_nominal_place():
    out = plan(mapped(lambda x, y:0*x), (2.5, 0.))
    w = out['waypoints'][0]
    assert torch.allclose(w[:, 1], torch.zeros(3), atol=.15) and torch.allclose(w[:, 0], torch.tensor(rf.WAYPOINTS_M), atol=.15)
    assert out['feasible'].all() and abs(float(out['heading'][0])) < .2
    ahead = torch.tensor(rf.fp.NOMINAL_FEET, dtype=torch.float32)+torch.tensor([rf.STRIDE_AHEAD_M, 0.])
    assert torch.allclose(out['footholds'][0, :, :2], ahead, atol=.11)


def test_a_seen_wall_is_gone_around_and_a_low_band_is_crossed():
    wall = lambda x, y:torch.where((x > 1.)&(x < 1.3)&(y.abs() < 1.2), torch.full_like(x, 1.), 0*x)
    out = plan(mapped(wall), (2.5, 0.))
    assert out['waypoints'][0, 1:, 1].abs().max() > .3       # leaves the straight line to pass the wall end
    band = lambda x, y:torch.where((x > 1.)&(x < 1.3), torch.full_like(x, .15), 0*x)  # 0.15 m, 6 m wide: climbing beats going around
    out = plan(mapped(band), (2.5, 0.))
    assert out['waypoints'][0, :, 1].abs().max() < .3 and not bool(out['blocked_ahead'][0])


def test_an_unseen_region_is_passable_and_the_route_goes_to_look():
    seen = lambda x, y:x < .8
    out = plan(mapped(lambda x, y:0*x, seen=seen), (2.5, 0.))
    assert out['waypoints'][0, -1, 0] > 1. and out['waypoints'][0, :, 1].abs().max() < .3
    assert 0. < float(out['known_share'][0]) < 1.


def test_outside_the_operating_area_costs_more_than_a_detour_inside_it():
    # a wall blocks the inside; the fence edge is right beside it: going around through the fenced-out side is shorter, but it costs 4x
    wall = lambda x, y:torch.where((x > 1.)&(x < 1.3)&(y > -.6)&(y < 2.), torch.full_like(x, 1.), 0*x)
    m = mapped(wall)
    free = plan(m, (2.5, 0.))
    fenced = plan(m, (2.5, 0.), fence_lo=torch.tensor([[-3., -.3]]), fence_hi=torch.tensor([[3., 3.]]))
    assert free['waypoints'][0, 1, 1] < 0.          # without a fence: around the near (south) wall end
    assert fenced['waypoints'][0, 1, 1] > 0.        # with the south side outside the area: around the north end


def test_footholds_avoid_a_hole_at_the_nominal_place():
    # a 0.1 m wide, 0.4 m deep crack along x where the left feet would land (nominal y +0.30 m, map cell 0.30-0.40 m); at 0.1 m map
    # resolution the cell on either side of it is an edge, so the foot goes two cells over
    hole = lambda x, y:torch.where((y > .3)&(y < .4), torch.full_like(x, -.4), 0*x)
    out = plan(mapped(hole), (2.5, 0.))
    left = out['footholds'][0, :2]
    assert out['feasible'][0, :2].all() and ((left[:, 1] >= .5)|(left[:, 1] <= .2)).all() and (left[:, 2].abs() < .05).all()


def test_planning_is_batched_per_world():
    m = mapped(lambda x, y:0*x, envs=3)
    out = rf.plan(m, torch.zeros(3, 2), feet().expand(3, -1, -1), torch.tensor([[2.5, 0.], [0., 2.5], [-2.5, 0.]]))
    h = out['heading']
    assert abs(float(h[0])) < .2 and abs(float(h[1])-math.pi/2) < .2 and abs(abs(float(h[2]))-math.pi) < .2
