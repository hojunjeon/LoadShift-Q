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


def test_stone_field_spans_the_route_with_stones_in_the_corridor():
    start, goal = np.array([1., 1.]), np.array([5.6, 5.4])
    assert not any(c['component'] == 'stones' for c in cx.draw(2, 0, start, goal, stones=True))  # no field before stage 3
    for seed in range(20):
        placed = cx.draw(5, seed, start, goal, stones=True)
        fields = [c for c in placed if c['component'] == 'stones']
        assert len(fields) == 1, seed
        o = fields[0];lo, hi = cx.stone_gaps(5)
        assert min(cx.distance_to(o, start), cx.distance_to(o, goal)) >= cx.STONE_CLEAR_OF_ENDS_M
        assert lo <= o['stone_gap'] <= hi and cx.STONE_SIZE_M[0] <= o['stone_size'] <= cx.STONE_SIZE_M[1] and o['height_m'] == -cx.STONE_PIT_DEPTH_M
        stones = cx.stone_cells(o)
        assert len(stones) >= 2*o['stone_rows']
        c, s = math.cos(o['yaw']), math.sin(o['yaw'])
        for k in stones:
            d = np.asarray(k['xy'])-o['xy'];u, v = d@np.array([c, s]), d@np.array([-s, c])
            assert abs(u) <= cx.STONE_CORRIDOR_M and abs(v)+k['width']/2 <= o['width']/2+cx.STONE_JITTER_M+.011  # inside the pit


def test_pit_walls_leave_only_the_stone_corridor():
    start, goal = np.array([1., 1.]), np.array([5.6, 5.4])
    o = [c for c in cx.draw(5, 4, start, goal, stones=True) if c['component'] == 'stones'][0]
    field = distance_field(goal, cx.pit_walls(o), lower=-3., upper=11.)
    cell = lambda p:tuple(np.rint((np.asarray(p)+3.)/.1).astype(int))
    c, s = math.cos(o['yaw']), math.sin(o['yaw']);across = np.array([c, s])
    assert np.isfinite(field[cell(start)]) and np.isfinite(field[cell(o['xy'])])
    assert not np.isfinite(field[cell(np.asarray(o['xy'])+(cx.STONE_CORRIDOR_M+1.)*across)])  # the stoneless pit is a wall


def test_stone_tops_are_capped_planes():
    k = dict(component='stone', xy=[4., 4.], yaw=0., height_m=.02, length=.55, width=.55)
    steep = lambda p:np.tan(math.radians(40.))*np.asarray(p, float)[:, 0]
    top = cx.stone_top(k, steep);g = cx.ground_gradient(top, np.array([4., 4.]))
    assert abs(math.degrees(math.atan(np.linalg.norm(g)))-cx.STONE_TILT_MAX_DEG) < .1 and abs(top(np.array([[4., 4.]]))[0]-steep(np.array([[4., 4.]]))[0]) < 1e-9
    gentle = lambda p:np.tan(math.radians(10.))*np.asarray(p, float)[:, 1]
    assert abs(math.degrees(math.atan(np.linalg.norm(cx.ground_gradient(cx.stone_top(k, gentle), np.array([4., 4.])))))-10.) < .1
    o = dict(xy=[4., 4.], yaw=.3)
    assert abs(cx.field_grade_deg(o, steep)-40.) < .1 and abs(cx.field_grade_deg(o, gentle)-10.) < .1


def test_v14_tiles_carry_stone_fields_on_gentle_ground_only():
    code = ("import math;from loadshift_q import goal_terrain as gt;"
            "m,o,meta=gt.build_obstacles({stage},123,math.radians(45),6.,(8.,8.),(1.,1.));"
            "print(gt.STONES,meta.get('stone_fields'),meta.get('stone_fields_too_steep'),sum(mm.metadata.get('component')=='stones' for mm in m),"
            "min(mm.vertices[:,2].min() for mm in m[:1]))")
    def run(variant, stage):
        env = {**os.environ, 'LOADSHIFT_TERRAIN_VARIANT': variant, 'PYTHONPATH': os.pathsep.join(filter(None, ['src', os.environ.get('PYTHONPATH')]))}
        return subprocess.run([sys.executable, '-c', code.format(stage=stage)], capture_output=True, text=True, env=env, timeout=300, check=True).stdout.split()
    gentle = run('v14', 4)
    assert gentle[0] == 'True' and gentle[1] == '1' and gentle[2] == '0' and int(gentle[3]) >= 4
    steep = run('v14', 8)
    assert steep[1] == '0' and steep[2] == '1' and steep[3] == '0'  # stage-8 ground is steeper than STONE_GROUND_MAX_DEG
    assert run('v13', 4)[:4] == ['False', 'None', 'None', '0']


def test_v14_reachability_reads_the_start_cell():
    # 2026-11-09: the first v14 training map failed on this stage-4 tile; the check read the field 3 m off the start (inside a pit wall)
    code = ("import numpy as np;from loadshift_q import goal_terrain as gt;"
            "o,f,a=gt.draw_obstacles(4,1003212426,np.array([7.2,.8]),np.array([2.4807713987676996,2.648340080444354]));"
            "print(a,sum(x['component']=='stones' for x in o))")
    env = {**os.environ, 'LOADSHIFT_TERRAIN_VARIANT': 'v14', 'PYTHONPATH': os.pathsep.join(filter(None, ['src', os.environ.get('PYTHONPATH')]))}
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, timeout=300, check=True).stdout.split()
    assert int(out[0]) < 100 and out[1] == '1'


def test_full_stone_field_has_stones_along_the_band_and_no_pit_wall():
    # s8 2800 review (terrain v15, stones-v2): the stoneless pit beside the corridor was a trap; the full field keeps the v14 placement
    start, goal = np.array([1., 1.]), np.array([5.6, 5.4])
    for seed in range(10):
        part = [c for c in cx.draw(5, seed, start, goal, stones=True) if c['component'] == 'stones'][0]
        full = [c for c in cx.draw(5, seed, start, goal, stones=True, full=True) if c['component'] == 'stones'][0]
        assert {k: v for k, v in full.items() if k != 'stone_corridor_m'} == {k: v for k, v in part.items() if k != 'stone_corridor_m'}
        assert part['stone_corridor_m'] == cx.STONE_CORRIDOR_M and full['stone_corridor_m'] == full['length']/2
        assert cx.pit_walls(full) == [] and len(cx.pit_walls(part)) == 2
        stones = cx.stone_cells(full);c, s = math.cos(full['yaw']), math.sin(full['yaw'])
        us = sorted(float((np.asarray(k['xy'])-full['xy'])@np.array([c, s])) for k in stones)
        assert len(stones) > 2*len(cx.stone_cells(part))
        for k in stones:assert (cx.rectangle(k) >= -3.+.4-1e-9).all() and (cx.rectangle(k) <= 11.-.4+1e-9).all()
        pitch = full['stone_size']+full['stone_gap'];assert max(np.diff(us)) < pitch+.05  # no stoneless stretch along the band
    field = distance_field(goal, cx.pit_walls(full), lower=-3., upper=11.)
    assert np.array_equal(field, distance_field(goal, [], lower=-3., upper=11.))  # no wall: the pit cells keep their progress values