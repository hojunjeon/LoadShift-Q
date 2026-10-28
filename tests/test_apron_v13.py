"""Terrain v13: the apron stops being an easy road (2026-10-28)."""
import numpy as np
from loadshift_q import goal_terrain as gt
from loadshift_q.geodesic import distance_field


def test_apron_cost_is_one_on_the_tile_and_apron_cost_outside():
    cost = gt.apron_cost(-3., 11.);axis = -3.+np.arange(cost.shape[0])*.1
    x, y = np.meshgrid(axis, axis, indexing='ij');inside = (x >= -1e-9) & (x <= 8+1e-9) & (y >= -1e-9) & (y <= 8+1e-9)
    assert (cost[inside] == 1.).all() and (cost[~inside] == gt.APRON_COST).all()


def test_progress_field_runs_through_the_tile_not_along_the_apron():
    # start and goal both 0.8 m from the same edge: without the cost the shortest way is the same either side of the edge; with it, walking
    # on the apron always loses progress against the tile cell next to it, and the apron still has a finite gradient back into the tile
    goal = np.array([7.2, .8]);cost = gt.apron_cost(-3., 11.)
    field = distance_field(goal, cost=cost, lower=-3., upper=11.)
    at = lambda p:field[tuple(np.rint((np.asarray(p)+3.)/.1).astype(int))]
    assert np.isfinite(at((4., -1.))) and at((4., -1.)) > at((4., .5))+3.  # 1.5 m out costs about 4 x 1.5 m
    assert at((4., -.5)) > at((4., -.2)) > at((4., .2))                   # the gradient points back into the tile


def test_relief_is_zero_at_the_seam_and_has_the_stage_roughness_beyond_the_ramp():
    relief = gt.apron_relief(7, 37);s = np.linspace(0., 8., 81)
    assert np.abs(relief(s, s*0)).max() < 1e-9 and np.abs(relief(s*0+8., s)).max() < 1e-9 and np.abs(relief(s, s*0+4.)).max() < 1e-9
    far = np.linspace(-3., 11., 141);x, y = np.meshgrid(far, np.r_[-2.5, -1.5, 9.5, 10.5], indexing='ij')
    from loadshift_q.mixed_terrain import stage_parameters
    assert .3*stage_parameters(7)['roughness_m'] < np.ptp(relief(x, y)) <= stage_parameters(7)['roughness_m']+1e-9


def test_apron_stones_lie_off_the_tile_inside_the_band():
    stones = gt.apron_stones(7, 37, lambda p:np.zeros(len(p)))
    assert len(stones) > 50
    for m in stones:
        xy = m.vertices[:, :2];c = xy.mean(0);r = np.linalg.norm(xy-c, axis=1).max()
        assert gt.outside_depth(*c) > .05 and gt.outside_depth(*c) < gt.APRON_ROCK_BAND_M
        assert m.metadata['component'] in ('rocks', 'rubble') and m.vertices[:, 2].max() > 0
