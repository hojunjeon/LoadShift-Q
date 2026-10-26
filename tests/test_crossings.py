"""Terrain v12 candidate: crossable curbs and gaps across the route (2026-10-26)."""
import math
import os
import subprocess
import sys
import numpy as np
from loadshift_q import crossings as cx
from loadshift_q.geodesic import distance_field


def test_crossings_span_the_route_away_from_start_and_goal():
    start, goal = np.array([1., 1.]), np.array([5.6, 5.4])
    for stage in range(1, 10):
        for seed in range(20):
            placed = cx.draw(stage, seed, start, goal)
            assert placed == cx.draw(stage, seed, start, goal)  # deterministic per seed
            (lc, lh, gc, gw) = cx.parameters(stage)
            curbs = [c for c in placed if c['component'] == 'curbs'];gaps = [c for c in placed if c['component'] == 'gaps']
            assert len(curbs) <= lc[1] and len(gaps) <= gc[1]
            for c in placed:
                assert min(cx.distance_to(c, start), cx.distance_to(c, goal)) >= cx.CLEAR_OF_ENDS_M
                poly = cx.rectangle(c)
                if c['component'] == 'curbs':assert lh[0] <= c['height_m'] <= lh[1] and (poly >= -2.2).all() and (poly <= 10.2).all()
                else:assert gw[0] <= c['width'] <= gw[1] and (poly >= .4).all() and (poly <= 7.6).all()
    assert cx.draw(1, 0, start, goal) == []


def test_going_around_a_curb_costs_metres_not_centimetres():
    start, goal = np.array([1., 1.]), np.array([5.6, 5.4])
    extra = []
    for seed in range(15):
        placed = cx.draw(7, seed, start, goal)
        base = distance_field(goal, [], lower=-3., upper=11.);blocked = distance_field(goal, placed, lower=-3., upper=11.)
        i, j = np.rint((start+3.)/.1).astype(int)
        extra.append(blocked[i, j]-base[i, j])
    assert np.median(extra) > 1.5  # v11 route obstacles: 0.13-0.38 m


def test_curb_top_follows_a_slope():
    o = dict(component='curbs', xy=[4., 4.], length=5., width=.8, height_m=.2, yaw=math.radians(30.))
    slope = lambda p:np.tan(math.radians(28.))*np.asarray(p)[:, 0]
    mesh = cx.curb_mesh(o, slope);k = len(mesh.vertices)//2
    top, bottom = mesh.vertices[:k], mesh.vertices[k:]
    assert np.allclose(top[:, 2]-slope(top[:, :2]), .2) and np.allclose(bottom[:, 2]-slope(bottom[:, :2]), -.2)


def test_other_obstacles_keep_clear_of_crossings():
    curb = dict(component='curbs', xy=[4., 4.], length=5., width=.8, height_m=.2, yaw=0.)
    wall = lambda x, y:dict(component='walls', xy=[x, y], length=2., width=.2, height_m=1., yaw=0.)
    assert not cx.clear_of(wall(4., 4.6), [curb])  # 0.6 m along the route: closer than half widths + margin
    assert cx.clear_of(wall(4., 5.), [curb]) and cx.clear_of(wall(8., 4.), [curb])


def test_v12_tiles_build_and_v11_has_no_crossings():
    code = ("import math;from loadshift_q import goal_terrain as gt;"
            "m,o,meta=gt.build_obstacles(7,123,math.radians(45),6.,(8.,8.),(1.,1.));"
            "print(gt.CROSSINGS,meta.get('crossings'),sum(x['component'] in ('curbs','gaps') for x in meta['obstacles']),"
            "sum(mm.metadata.get('component')=='curbs' for mm in m))")
    def run(variant):
        env = {**os.environ, 'LOADSHIFT_TERRAIN_VARIANT': variant, 'PYTHONPATH': os.pathsep.join(filter(None, ['src', os.environ.get('PYTHONPATH')]))}
        return subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, timeout=300, check=True).stdout.split()
    on = run('v12');off = run('v11')
    assert on[0] == 'True' and on[1] == cx.VERSION and int(on[2]) >= 1 and int(on[3]) >= 1
    assert off[:3] == ['False', 'None', '0'] and off[3] == '0'
