"""Terrain judgement for deliberate stepping (2026-10-27)."""
import math
import numpy as np
from loadshift_q import foothold_plan as fp


def grid(h, res=.05):
    return fp.Grid(np.asarray(h, float), (0., 0.), res)


def test_plane_fit_reads_a_tilted_plane_and_a_flat_floor():
    x = np.arange(120)*.05
    tilted = np.tan(math.radians(20.))*x[:, None]+0*x[None, :]
    slope, rough = fp.plane_fit(grid(tilted), fp.FOOT_PATCH_M)
    assert abs(slope[60, 60]-20.) < .5 and rough[60, 60] < 1e-6
    s = fp.steppability(grid(np.zeros((60, 60))))
    assert s.min() > .99


def test_an_edge_and_a_steep_face_are_not_steppable_but_the_top_of_a_box_is():
    h = np.zeros((80, 80));h[40:60, 30:50] = .25  # a 1 x 1 m box, 0.25 m tall
    s = fp.steppability(grid(h))
    assert s[50, 40] > .99 and s[20, 20] > .99  # box top centre, open floor
    assert s[40, 40] < .1 and s[39, 40] < .1      # the box edge from above and below


def test_route_climbs_a_low_rock_band_but_goes_around_a_wall():
    n = 160;base = np.zeros((n, n))
    band = base.copy();band[78:84, 20:140] = .15     # a 0.15 m band across the way, 6 m long: climbing beats the detour
    wall = base.copy();wall[78:84, 60:100] = 1.      # a 1 m wall, 2 m long: must go around
    start, goal = (1., 4.), (7., 4.)
    route_band, _ = fp.plan_route(grid(band), start, goal)
    route_wall, _ = fp.plan_route(grid(wall), start, goal)
    assert route_band is not None and route_wall is not None
    length = lambda r:np.linalg.norm(np.diff(r, axis=0), axis=1).sum()
    assert length(route_band) < 6.5  # straight over the band
    assert length(route_wall) > 6.5 and not any(abs(p[0]-4.05) < .2 and 3. < p[1] < 5. for p in route_wall)  # around the wall


def test_footholds_avoid_a_hole_next_to_the_nominal_place():
    n = 160;h = np.zeros((n, n))
    h[:, 84:86] = -.4  # a 0.1 m trench along x (y 4.20-4.25 m) right where the left feet would land (nominal y 4.30 m)
    g = grid(h);route = np.array([[1., 4.], [7., 4.]])
    plan, poses = fp.plan_footholds(g, route)
    left = [p for p in plan if p['foot'] in ('LF', 'LH')]
    assert left and all(p['feasible'] for p in plan)
    assert all(p['xy'][1] >= 4.33 for p in left) and all(p['score'] >= fp.SCORE_MIN for p in plan)  # clear of the trench and its edges
