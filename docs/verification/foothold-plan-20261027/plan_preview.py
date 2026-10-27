"""Foothold-plan preview on real goal-reach tiles: python plan_preview.py <variant v11|v12> <out.png> <stage:seed> ... (2026-10-27)."""
import json, math, os, sys, time
os.environ['LOADSHIFT_TERRAIN_VARIANT'] = sys.argv[1]
sys.path.insert(0, 'src')
import numpy as np
import trimesh
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from loadshift_q import goal_terrain as gt, foothold_plan as fp
from loadshift_q.goals import corner_mission

RES, LO, HI = .05, 0., 8.  # the tile only: the v11 apron is a flat training artefact, not terrain
COLORS = dict(LF='#1f77b4', LH='#17becf', RF='#d62728', RH='#ff7f0e')


def height_grid(meshes):
    scene = trimesh.util.concatenate(meshes);ray = trimesh.ray.ray_triangle.RayMeshIntersector(scene)
    axis = np.arange(LO, HI+1e-9, RES);X, Y = np.meshgrid(axis, axis, indexing='ij')
    o = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, 50.)));d = np.tile([0, 0, -1.], (X.size, 1))
    loc, idx, _ = ray.intersects_location(o, d, multiple_hits=False);Z = np.full(X.size, np.nan);Z[idx] = loc[:, 2]
    Z = Z.reshape(X.shape);Z[np.isnan(Z)] = np.nanmin(Z)
    return fp.Grid(Z, (LO, LO), RES)


cases = [tuple(int(v) for v in a.split(':')) for a in sys.argv[3:]]
fig, axes = plt.subplots(2, len(cases), figsize=(7.5*len(cases), 12.5), gridspec_kw=dict(height_ratios=[3, 1]), squeeze=False)
summary = []
for col, (stage, seed) in enumerate(cases):
    m = corner_mission(seed);start = np.array(m['start_xy']);t0 = time.time()
    meshes, origin, meta = gt.build_obstacles(stage, seed, m['heading'], m['distance'], (8., 8.), tuple(start))
    g = height_grid(meshes);goal = np.asarray(meta['goal_xy'])
    score = fp.steppability(g);cost, blocked, step = fp.traversability(g, score)
    route, rcost = fp.plan_route(g, start, goal, cost, blocked)
    plan, poses = fp.plan_footholds(g, route, score) if route is not None else ([], None)
    ax = axes[0, col];ext = (LO-RES/2, HI+RES/2, LO-RES/2, HI+RES/2)
    gy, gx = np.gradient(g.heights, RES);shade = np.clip(1-np.hypot(gx, gy)*.5, 0, 1)
    ax.imshow(shade.T, origin='lower', extent=ext, cmap='gray', vmin=0, vmax=1)
    ax.imshow(score.T, origin='lower', extent=ext, cmap='RdYlGn', vmin=0, vmax=1, alpha=.45)
    ax.contourf(*np.meshgrid(np.arange(g.heights.shape[0])*RES+LO, np.arange(g.heights.shape[1])*RES+LO, indexing='ij'), blocked, levels=[.5, 1.5], colors=['#202020'], alpha=.55)
    for o in meta['obstacles']:
        poly = gt.rectangle(o);ax.plot(*np.vstack((poly, poly[:1])).T, color={'walls': 'k', 'curbs': 'm', 'gaps': 'c'}.get(o['component'], 'w'), lw=1.5)
    straight = np.linalg.norm(goal-start);length = None
    if route is not None:
        length = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum());ax.plot(route[:, 0], route[:, 1], 'w-', lw=2.5);ax.plot(route[:, 0], route[:, 1], 'b--', lw=1.2)
        for p in plan:ax.plot(*p['xy'], 'o', ms=4.5, mfc=COLORS[p['foot']] if p['feasible'] else 'none', mec='k', mew=.6)
    ax.plot(*start, 'g^', ms=13, mec='k');ax.plot(*goal, 'y*', ms=20, mec='k');ax.plot([0, 8, 8, 0, 0], [0, 0, 8, 8, 0], 'k:', lw=.8)
    pad = 1.;lo2 = np.minimum(start, goal)-pad-.5;hi2 = np.maximum(start, goal)+pad+.5;ax.set_xlim(lo2[0], hi2[0]);ax.set_ylim(lo2[1], hi2[1]);ax.set_aspect('equal')
    infeasible = sum(not p['feasible'] for p in plan)
    ax.set_title(f"{sys.argv[1]} stage {stage} seed {seed}: route {length or 0:.2f} m / straight {straight:.2f} m, footholds {len(plan)} (infeasible {infeasible})", fontsize=10)
    axp = axes[1, col]
    if route is not None:
        pts = fp.resample(route, .02);s = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))))
        axp.plot(s, g.sample(pts), 'k-', lw=1, label='ground under route')
        ps = fp.resample(route, fp.STEP_LENGTH_M)
        for p in plan:
            k = p['step'];axp.plot(min(k, len(ps)-1)*fp.STEP_LENGTH_M, p['z'], 'o', ms=4, color=COLORS[p['foot']])
        axp.set_xlabel('distance along route [m]');axp.set_ylabel('z [m]');axp.legend(loc='upper left', fontsize=8)
    summary.append(dict(stage=stage, seed=seed, straight=straight, route=length, footholds=len(plan), infeasible=infeasible,
                        blocked_share=float(blocked.mean()), seconds=round(time.time()-t0, 1),
                        climbed_max_step=float(np.max(step[tuple(g.index(route).T)])) if route is not None else None))
plt.tight_layout();plt.savefig(sys.argv[2], dpi=70);print(json.dumps(summary, indent=1))
