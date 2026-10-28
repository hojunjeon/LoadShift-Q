"""Does a route exist when the whole tile is known? python full_knowledge.py <stage> <seed0> <count> (2026-10-28).
For each climb limit: share of tiles with a finite cost-to-go at the start, and the median cost over the straight distance."""
import json, os, sys
os.environ['LOADSHIFT_TERRAIN_VARIANT'] = 'v13'
sys.path.insert(0, 'src');sys.path.insert(0, 'tests')
import numpy as np
import torch
import trimesh
from loadshift_q import goal_terrain as gt, route_field as rf, foothold_plan as fp, onboard_map as om
from loadshift_q.goals import corner_mission
from loadshift_q.height_map import build_height_grid, sample_heights

LIMITS = (.30, .40, .50)
stage, seed0, count = (int(v) for v in sys.argv[1:4]);rows = []
for seed in range(seed0, seed0+count):
    m = corner_mission(seed);start = np.array(m['start_xy'])
    meshes, _, meta = gt.build_obstacles(stage, seed, m['heading'], m['distance'], (8., 8.), tuple(start))
    sc = trimesh.util.concatenate(meshes);g = build_height_grid(np.asarray(sc.vertices), np.asarray(sc.faces), .05, 'cpu');goal = np.array(meta['goal_xy'])
    onboard = om.RollingMap(1, cells=128);onboard.offset[:] = 0.;res = onboard.resolution;n = onboard.cells
    c0 = torch.floor(torch.tensor([4., 4.])/res)-n//2;k = torch.arange(n, dtype=torch.float32);gx, gy = torch.meshgrid(k, k, indexing='ij')
    x = (c0[0]+gx+.5)*res;y = (c0[1]+gy+.5)*res;z = sample_heights(g, torch.stack((x, y), -1))
    onboard.update(torch.stack((x, y, z), -1).view(1, -1, 3), torch.ones(1, n*n, dtype=torch.bool), splat=0)
    h, kn, org = rf.window(onboard, torch.tensor([[4., 4.]]))
    X = org[0, 0]+gx*res;Y = org[0, 1]+gy*res;outside = ((X < 0)|(X > 8)|(Y < 0)|(Y > 8))[None]
    row = dict(seed=seed, straight=float(np.linalg.norm(goal-start)))
    for lim in LIMITS:
        fp.STEP_CLIMB_MAX_M = lim;s, c, b, _ = rf.analyse(h, kn, res, outside);rc, rb = rf.coarsen(c, b, 2)
        corner = org-res/2;to = lambda p:(torch.tensor(np.array([p]), dtype=torch.float32)-corner)/rf.ROUTE_CELL_M-.5
        f = rf.cost_to_go(rc, rb, to(goal), rf.ROUTE_CELL_M, iters=200, robot_ij=to(start));st = to(start)[0].round().long()
        row[f'{lim:.2f}'] = float(f[0, st[0], st[1]])/row['straight']
    rows.append(row);print(json.dumps(row))
for lim in LIMITS:
    v = np.array([r[f'{lim:.2f}'] for r in rows])
    print(json.dumps(dict(stage=stage, climb_max=lim, reachable=int(np.isfinite(v).sum()), of=len(v), median_cost_over_straight=round(float(np.median(v[np.isfinite(v)])), 2) if np.isfinite(v).any() else None)))
