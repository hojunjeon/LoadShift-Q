"""Terrain v13 (rough apron, apron progress cost) check and picture: python preview.py <out.png> <stage:seed> ... (2026-10-28)."""
import json, os, sys, time
os.environ['LOADSHIFT_TERRAIN_VARIANT'] = 'v13'
sys.path.insert(0, 'src')
import numpy as np
import trimesh
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from loadshift_q import goal_terrain as gt
from loadshift_q.goals import corner_mission

RES = .05;LO, HI = -3., 11.
cases = [tuple(int(v) for v in a.split(':')) for a in sys.argv[2:]]
fig, axes = plt.subplots(2, len(cases), figsize=(6.5*len(cases), 12.5), squeeze=False);out = []
for col, (stage, seed) in enumerate(cases):
    m = corner_mission(seed);start = np.array(m['start_xy']);t0 = time.time()
    meshes, origin, meta = gt.build_obstacles(stage, seed, m['heading'], m['distance'], (8., 8.), tuple(start))
    build_s = time.time()-t0
    scene = trimesh.util.concatenate(meshes);ray = trimesh.ray.ray_triangle.RayMeshIntersector(scene)
    axis = np.arange(LO, HI+1e-9, RES);X, Y = np.meshgrid(axis, axis, indexing='ij')
    o = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, 50.)))
    loc, idx, _ = ray.intersects_location(o, np.tile([0, 0, -1.], (X.size, 1)), multiple_hits=False)
    Z = np.full(X.size, np.nan);Z[idx] = loc[:, 2];Z = Z.reshape(X.shape)
    # seam: ground height just inside vs just outside each edge (ground mesh only, no stones)
    g = meshes[0];gr = trimesh.ray.ray_triangle.RayMeshIntersector(g);s = np.linspace(.1, 7.9, 79)
    pairs = []
    for a, b in (((s*0+.01, s), (s*0-.01, s)), ((s*0+7.99, s), (s*0+8.01, s)), ((s, s*0+.01), (s, s*0-.01)), ((s, s*0+7.99), (s, s*0+8.01))):
        hz = []
        for px, py in (a, b):
            l, i, _ = gr.intersects_location(np.column_stack((px, py, np.full(len(px), 50.))), np.tile([0, 0, -1.], (len(px), 1)), multiple_hits=False)
            z = np.full(len(px), np.nan);z[i] = l[:, 2];hz.append(z)
        pairs.append(np.abs(hz[0]-hz[1]))
    seam = float(np.nanmax(np.concatenate(pairs)))
    field = meta['geodesic'];lower = meta['geodesic_lower'];n = field.shape[0];fa = lower+np.arange(n)*.1
    FX, FY = np.meshgrid(fa, fa, indexing='ij');outside = gt.outside_depth(FX, FY) > 0
    ins = np.isfinite(field) & ~outside;outs = np.isfinite(field) & outside
    stones = sum(1 for mm in meshes if mm.metadata.get('component') in ('rocks', 'rubble'))
    out.append(dict(stage=stage, seed=seed, build_s=round(build_s, 2), triangles=meta['triangles'], ground_faces=len(meshes[0].faces), stones=stones,
                    seam_max_dz_m=seam, apron=meta.get('apron'), field_inside_max=float(field[ins].max()),
                    field_apron_finite_share=float(outs.sum()/outside.sum()), field_apron_min=float(field[outs].min())))
    ax = axes[0, col];ext = (LO-RES/2, HI+RES/2, LO-RES/2, HI+RES/2)
    gy, gx = np.gradient(np.nan_to_num(Z, nan=np.nanmin(Z)), RES);shade = np.clip(1-np.hypot(gx, gy)*.6, 0, 1)
    ax.imshow(shade.T, origin='lower', extent=ext, cmap='gray');ax.plot([0, 8, 8, 0, 0], [0, 0, 8, 8, 0], 'y-', lw=1)
    ax.plot(*start, 'g^', ms=12, mec='k');ax.plot(*meta['goal_xy'], 'y*', ms=18, mec='k');ax.set_title(f'v13 stage {stage} seed {seed}: relief')
    ax = axes[1, col];F = np.where(np.isfinite(field), field, np.nan)
    im = ax.imshow(F.T, origin='lower', extent=(fa[0], fa[-1], fa[0], fa[-1]), cmap='viridis');ax.contour(FX, FY, F, levels=20, colors='w', linewidths=.4)
    ax.plot([0, 8, 8, 0, 0], [0, 0, 8, 8, 0], 'r-', lw=1);ax.plot(*start, 'g^', ms=12, mec='k');ax.plot(*meta['goal_xy'], 'y*', ms=18, mec='k')
    ax.set_title('progress field (apron x4 cost)');plt.colorbar(im, ax=ax, fraction=.046)
plt.tight_layout();plt.savefig(sys.argv[1], dpi=70);print(json.dumps(out, indent=1))
