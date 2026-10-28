"""Arrival rate of the kinematic receding-horizon walk over v13 tiles: python walk_stats.py <stage> <seed0> <count> [noise 0|1] (2026-10-28)."""
import json, math, os, sys, time
os.environ['LOADSHIFT_TERRAIN_VARIANT'] = 'v13'
sys.path.insert(0, 'src')
import numpy as np
import torch
import trimesh
from loadshift_q import goal_terrain as gt, onboard_map as om, route_field as rf
from loadshift_q.goals import corner_mission
from loadshift_q.height_map import build_height_grid, sample_heights


def walk(stage, seed, noise=True, replans=70, stride=.25):
    m = corner_mission(seed);start = np.array(m['start_xy'])
    meshes, _, meta = gt.build_obstacles(stage, seed, m['heading'], m['distance'], (8., 8.), tuple(start))
    scene = trimesh.util.concatenate(meshes);grid = build_height_grid(np.asarray(scene.vertices), np.asarray(scene.faces), .05, 'cpu')
    goal = torch.tensor(meta['goal_xy'], dtype=torch.float32)[None];rays = om.camera_rays()
    gen = torch.Generator().manual_seed(seed);onboard = om.RollingMap(1);onboard.reset(torch.tensor([0]), gen);trail = rf.TrailMap(1)
    if not noise:onboard.offset[:] = 0.
    xy = torch.tensor(start, dtype=torch.float32)[None];d = goal-xy;yaw = float(torch.atan2(d[0, 1], d[0, 0]));path = [xy[0].numpy()];t = []
    for k in range(replans):
        base = torch.tensor([[xy[0, 0], xy[0, 1], float(sample_heights(grid, xy)[0])+.55]])
        pts, valid, sigma = om.cast(grid, base, (torch.tensor([[math.cos(yaw)]]), torch.tensor([[math.sin(yaw)]])), rays, gen)
        if not noise:pts[..., 2] = sample_heights(grid, pts[..., :2])
        onboard.update(pts, valid, sigma)
        t0 = time.perf_counter();out = rf.plan(onboard, xy, torch.zeros(1, 4, 3), goal, fence_lo=torch.zeros(1, 2), fence_hi=torch.full((1, 2), 8.), trail=trail);t.append(time.perf_counter()-t0)
        if float(torch.linalg.vector_norm(goal-xy)) < .3:break
        xy = rf.along(out['path'], (stride,))[:, 0];yaw = float(out['heading'][0]);path.append(xy[0].numpy())
    path = np.array(path);end = float(np.linalg.norm(path[-1]-goal[0].numpy()))
    return dict(seed=seed, arrived=end < .3, end_m=round(end, 2), walked_m=round(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()), 2),
                straight_m=round(float(np.linalg.norm(goal[0].numpy()-start)), 2), off_tile=float(np.mean([gt.outside_depth(*p) > 0 for p in path])),
                ms=round(1e3*float(np.median(t)), 1))


if __name__ == '__main__':
    stage, seed0, count = (int(v) for v in sys.argv[1:4]);noise = len(sys.argv) < 5 or sys.argv[4] != '0'
    rows = [walk(stage, s, noise) for s in range(seed0, seed0+count)]
    for r in rows:print(json.dumps(r))
    print(json.dumps(dict(stage=stage, noise=noise, arrived=sum(r['arrived'] for r in rows), of=len(rows),
                          walked_over_straight=round(float(np.mean([r['walked_m']/r['straight_m'] for r in rows if r['arrived']] or [0])), 2),
                          off_tile=round(float(np.mean([r['off_tile'] for r in rows])), 3))))
