"""Receding-horizon planning on what the robot has seen, walked kinematically over a v13 tile (2026-10-28).

python walk_preview.py <out.png> <stage:seed> ...
Each replan: the four depth cameras sweep from the current pose into the onboard map, route_field.plan() replans on the map, the body moves
STRIDE along the new route. The picture shows the first plan (what the robot planned at the start from what it saw there), the walked
route, the footholds of every replan and the cells the robot never saw."""
import json, math, os, sys, time
os.environ['LOADSHIFT_TERRAIN_VARIANT'] = 'v13'
sys.path.insert(0, 'src')
import numpy as np
import torch
import trimesh
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from loadshift_q import goal_terrain as gt, onboard_map as om, route_field as rf
from loadshift_q.goals import corner_mission
from loadshift_q.height_map import build_height_grid, sample_heights

STRIDE, BODY_Z, MAX_REPLANS = .25, .55, 150
COLORS = dict(LF='#1f77b4', LH='#17becf', RF='#d62728', RH='#ff7f0e')
torch.manual_seed(0)
cases = [tuple(int(v) for v in a.split(':')) for a in sys.argv[2:]]
fig, axes = plt.subplots(1, len(cases), figsize=(7.5*len(cases), 7.8), squeeze=False);summary = []
for col, (stage, seed) in enumerate(cases):
    m = corner_mission(seed);start = np.array(m['start_xy'])
    meshes, origin, meta = gt.build_obstacles(stage, seed, m['heading'], m['distance'], (8., 8.), tuple(start))
    scene = trimesh.util.concatenate(meshes);grid = build_height_grid(np.asarray(scene.vertices), np.asarray(scene.faces), .05, 'cpu')
    goal = torch.tensor(meta['goal_xy'], dtype=torch.float32)[None];rays = om.camera_rays()
    onboard = om.RollingMap(1);onboard.reset(torch.tensor([0]));trail = rf.TrailMap(1)
    xy = torch.tensor(start, dtype=torch.float32)[None];d = goal-xy;yaw = float(torch.atan2(d[0, 1], d[0, 0]))
    fence_lo, fence_hi = torch.zeros(1, 2), torch.full((1, 2), 8.)
    walked, steps, first, t_plan, seen_xy = [xy[0].numpy().copy()], [], None, [], []
    for k in range(MAX_REPLANS):
        ground = sample_heights(grid, xy)[0];base = torch.tensor([[xy[0, 0], xy[0, 1], float(ground)+BODY_Z]])
        cs = (torch.tensor([[math.cos(yaw)]]), torch.tensor([[math.sin(yaw)]]))
        pts, valid, sigma = om.cast(grid, base, cs, rays);onboard.update(pts, valid, sigma)
        seen_xy.append(pts[0][valid[0]][:, :2].numpy())
        c, s = math.cos(yaw), math.sin(yaw);nom = torch.tensor(rf.fp.NOMINAL_FEET, dtype=torch.float32)
        fxy = xy+torch.stack((c*nom[:, 0]-s*nom[:, 1], s*nom[:, 0]+c*nom[:, 1]), -1);fz = sample_heights(grid, fxy)
        feet = torch.cat((fxy, fz[:, None]), -1)[None]
        t0 = time.perf_counter();out = rf.plan(onboard, xy, feet, goal, fence_lo=fence_lo, fence_hi=fence_hi, path_steps=60 if k == 0 else 0, trail=trail)
        t_plan.append(time.perf_counter()-t0)
        if k == 0:first = out['path'][0].numpy()
        steps.append(dict(footholds=out['footholds'][0].numpy(), feasible=out['feasible'][0].numpy()))
        if torch.linalg.vector_norm(goal-xy) < .3 or bool(out['blocked_ahead'][0]):break
        step = rf.along(out['path'], (STRIDE,))[:, 0];yaw = float(out['heading'][0]);xy = step;walked.append(xy[0].numpy().copy())
    walked = np.array(walked)
    off = float(np.mean([gt.outside_depth(*p) > 0 for p in walked]));reached = float(np.linalg.norm(walked[-1]-goal[0].numpy()))
    straight = float(np.linalg.norm(goal[0].numpy()-start));length = float(np.linalg.norm(np.diff(walked, axis=0), axis=1).sum())
    infeasible = int(sum((~s['feasible']).sum() for s in steps))
    summary.append(dict(stage=stage, seed=seed, replans=len(steps), end_to_goal_m=round(reached, 2), walked_m=round(length, 2), straight_m=round(straight, 2),
                        off_tile_share=off, infeasible_footholds=infeasible, of_footholds=4*len(steps), plan_ms_median=round(1e3*float(np.median(t_plan)), 1)))
    ax = axes[0, col];h = grid.heights.numpy();o = grid.origin;r = grid.resolution
    ext = (o[0]-r/2, o[0]+r*(h.shape[0]-.5), o[1]-r/2, o[1]+r*(h.shape[1]-.5))
    gy_, gx_ = np.gradient(h, r);ax.imshow(np.clip(1-np.hypot(gx_, gy_)*.6, 0, 1).T, origin='lower', extent=ext, cmap='gray')
    seen = np.concatenate(seen_xy);ax.plot(seen[:, 0], seen[:, 1], ',', color='#2ca02c', alpha=.25)
    for ob in meta['obstacles']:
        poly = gt.rectangle(ob);ax.plot(*np.vstack((poly, poly[:1])).T, color={'walls': 'k', 'curbs': 'm', 'gaps': 'c'}.get(ob['component'], 'w'), lw=1.4)
    ax.plot([0, 8, 8, 0, 0], [0, 0, 8, 8, 0], 'y-', lw=1);ax.plot(first[:, 0], first[:, 1], 'b:', lw=2, label='plan at the start')
    ax.plot(walked[:, 0], walked[:, 1], 'w-', lw=3);ax.plot(walked[:, 0], walked[:, 1], 'r-', lw=1.3, label='walked (replanned)')
    for s in steps:
        for f, name in enumerate(rf.fp.FEET):
            p = s['footholds'][f];ax.plot(p[0], p[1], 'o', ms=3.5, mfc=COLORS[name] if s['feasible'][f] else 'none', mec='k', mew=.4)
    ax.plot(*start, 'g^', ms=12, mec='k');ax.plot(*meta['goal_xy'], 'y*', ms=18, mec='k')
    lo = np.minimum(start, meta['goal_xy'])-1.6;hi = np.maximum(start, meta['goal_xy'])+1.6;ax.set_xlim(lo[0], hi[0]);ax.set_ylim(lo[1], hi[1]);ax.set_aspect('equal')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_title(f"v13 stage {stage} seed {seed}: walked {length:.1f} m / straight {straight:.1f} m, end {reached:.2f} m from goal", fontsize=10)
plt.tight_layout();plt.savefig(sys.argv[1], dpi=70);print(json.dumps(summary, indent=1))
