"""Stepping-v3 (terrain v16, 2026-11-10): the touchdown badness grid, the stones-v3 fields and the v16 tiles."""
import math
import os
import subprocess
import sys
import numpy as np
from loadshift_q import crossings as cx
from loadshift_q import touchdown_quality as tq


def _stones_grid(res=.05, size=.40, gap=.30, depth=.35, slope_deg=0.):
    """A row of square stones (tops at 0 on a plane of slope_deg along x) over a pit `depth` deep, on a res grid."""
    n = int(round(4./res));x = np.arange(n)*res;X, Y = np.meshgrid(x, x, indexing='ij')
    plane = np.tan(math.radians(slope_deg))*X
    pitch = size+gap;u = np.mod(X-gap, pitch);v = np.mod(Y-gap, pitch)
    on = (u < size)&(v < size)
    return np.where(on, plane, plane-depth).astype(np.float32), on, X, Y, pitch


def test_badness_marks_gaps_and_rims_and_spares_stone_centres():
    h, on, X, Y, pitch = _stones_grid()
    b = tq.badness(h, .05)
    u = np.mod(X-.30, pitch);v = np.mod(Y-.30, pitch);inner = (X > .7)&(X < 3.3)&(Y > .7)&(Y < 3.3)  # clear of the grid border
    centre = inner&on&(np.abs(u-.20) < .08)&(np.abs(v-.20) < .08)
    gap_middle = inner&~on&(np.abs(u-.55) < .05)  # the middle of a 0.30 m gap
    assert centre.any() and gap_middle.any()
    assert float(b[centre].max()) == 0.            # a foot 0.12 m in from every rim stands on a hold
    assert float(b[gap_middle].min()) > .99        # in the pit: a hole
    rim = inner&on&((np.abs(u) < .03)|(np.abs(u-.40) < .03))
    assert float(b[rim].mean()) > .9               # on the rim: an edge
    assert tq.badness_u8(h, .05).dtype == np.uint8 and tq.badness_u8(h, .05).max() == 255


def test_badness_ignores_an_even_slope_and_a_ledge_foot():
    n = 80;x = np.arange(n)*.05;X, _ = np.meshgrid(x, x, indexing='ij')
    hill = (np.tan(math.radians(32.))*X).astype(np.float32)
    assert float(tq.badness(hill, .05)[5:-5, 5:-5].max()) == 0.   # stage-8 grade: no placement avoids it, so it is not judged
    ledge = np.where(X > 2.01, .3, 0.).astype(np.float32)  # the rim between the 2.00 m and 2.05 m cells
    b = tq.badness(ledge, .05)
    assert float(b[(X > .5)&(X < 1.85)].max()) == 0.   # below a step: a step is no hole
    assert float(b[(X > 2.15)&(X < 3.5)].max()) == 0.  # on top, away from the rim
    assert float(b[(np.abs(X-2.) < .03)].min()) > .9   # on the rim


def test_stones_v3_fields_follow_the_stage_ranges_and_fill_the_band():
    start, goal = np.array([1., 1.]), np.array([5.6, 5.4])
    assert cx.stone_gaps_v3(2) is None and cx.stone_gaps_v3(3) == (.10, .25) and cx.stone_gaps_v3(8) == (.10, .35)
    for stage in (3, 4, 5):
        lo, hi = cx.stone_gaps_v3(stage)
        for seed in range(20):
            f = [c for c in cx.draw(stage, seed, start, goal, stones=True, v3=True) if c['component'] == 'stones'][0]
            assert lo <= f['stone_gap'] <= hi and cx.STONE_V3_SIZE_M[0] <= f['stone_size'] <= cx.STONE_V3_SIZE_M[1]
            assert f['pit_depth_m'] == cx.STONE_V3_PIT_DEPTH_M == -f['height_m'] and f['stone_corridor_m'] == f['length']/2
            assert cx.pit_walls(f) == [] and len(cx.stone_cells(f)) > 10
    # the v14/v15 draws are untouched
    old = [c for c in cx.draw(4, 7, start, goal, stones=True, full=True) if c['component'] == 'stones'][0]
    assert old['height_m'] == -cx.STONE_PIT_DEPTH_M and 'pit_depth_m' not in old and old['stone_gap'] <= .15


def test_v16_tiles_carry_stones_v3_on_gentle_ground_only():
    code = ("import math;from loadshift_q import goal_terrain as gt;"
            "m,o,meta=gt.build_obstacles({stage},123,math.radians(45),6.,(8.,8.),(1.,1.));"
            "print(meta.get('stones'),meta.get('stone_fields'),sum(mm.metadata.get('component')=='stones' for mm in m),"
            "round(min(mm.vertices[:,2].min() for mm in m[:1]),3))")
    def run(stage):
        env = {**os.environ, 'LOADSHIFT_TERRAIN_VARIANT': 'v16', 'PYTHONPATH': os.pathsep.join(filter(None, ['src', os.environ.get('PYTHONPATH')]))}
        return subprocess.run([sys.executable, '-c', code.format(stage=stage)], capture_output=True, text=True, env=env, timeout=300, check=True).stdout.split()
    gentle = run(4)
    assert gentle[0] == cx.STONES_V3_VERSION and gentle[1] == '1' and int(gentle[2]) >= 10
    steep = run(8)
    assert steep[1] == '0' and steep[2] == '0'
