"""Wall-aware tile distances and batched bilinear lookup (2026-10-11)."""
from dataclasses import dataclass
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

RESOLUTION = .1
BORDER = .4
WALL_MARGIN = .3
# Stage-7 4400 review (2026-11-02): the WALL_MARGIN band beside a wall is standable (body centre 0..0.3 m from the face). It was blocked
# (infinite), so progress was 0 and the training stuck timer never reset while the robot walked along a wall. The band is now traversable at
# BAND_COST times the step length: a path that hugs the wall still costs more than one around the margin, and the field stays one graph metric
# (neighbours differ by at most one step cost, no spikes). Only wall bodies and the outer BORDER band are blocked.
BAND_COST = 2.
BAND_VERSION = 'band-cost2-v1'


def wall_mask(xy, wall, margin=0.):
    delta = xy-np.asarray(wall['xy'])
    c, s = np.cos(wall['yaw']), np.sin(wall['yaw'])
    u, v = delta[..., 0]*c+delta[..., 1]*s, -delta[..., 0]*s+delta[..., 1]*c
    return (np.abs(u)<=wall['length']/2+margin)&(np.abs(v)<=wall['width']/2+margin)


def distance_field(goal, walls=(), resolution=RESOLUTION, cost=None, lower=0., upper=8.):
    """8-connected Euclidean Dijkstra; diagonal moves cannot cut wall corners (2026-10-11). cost: optional per-cell factor >= 1 on the
    (n, n) grid (stage-6 400: tall rocks); an edge costs its length times the mean factor of its two cells. A factor never blocks a cell.
    lower, upper: the square grid extent in tile coordinates; only the outer BORDER band is blocked (terrain v11: -3..11 m, the walkable
    apron included; stage-6 800 review: the field ended 0.4 m inside the tile, so a robot on the apron had no progress signal).
    The WALL_MARGIN band costs BAND_COST per step (2026-11-02); the goal must lie outside it."""
    if not 0 < resolution <= .4:raise ValueError('resolution must be 0..0.4m')
    axis = lower+np.arange(round((upper-lower)/resolution)+1)*resolution
    x, y = np.meshgrid(axis, axis, indexing='ij');xy = np.stack((x, y), -1)
    free = (x>lower+BORDER+1e-8)&(x<upper-BORDER-1e-8)&(y>lower+BORDER+1e-8)&(y<upper-BORDER-1e-8);clear = free.copy()
    for wall in walls:free &= ~wall_mask(xy, wall);clear &= ~wall_mask(xy, wall, WALL_MARGIN)
    n = len(axis);node = np.arange(n*n).reshape(n, n);rows, cols, costs = [], [], []
    if cost is not None:
        cost = np.asarray(cost, dtype=float)
        if cost.shape != (n, n) or not np.isfinite(cost).all() or (cost < 1.).any():raise ValueError('cost must be a finite (n, n) grid >= 1')
    factor = np.where(clear, 1., BAND_COST)*(1. if cost is None else cost)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a = (slice(0, n-dx), slice(max(0, -dy), min(n, n-dy)))
        b = (slice(dx, n), slice(max(0, dy), min(n, n+dy)))
        ok = free[a]&free[b]
        if dx and dy:
            ok &= free[(b[0], a[1])]&free[(a[0], b[1])]
        src, dst = node[a][ok], node[b][ok]
        step = resolution*np.hypot(dx, dy)*(factor[a][ok]+factor[b][ok])/2
        rows.extend((src, dst));cols.extend((dst, src));costs.extend((step,)*2)
    graph = coo_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), shape=(n*n, n*n)).tocsr()
    goal = np.asarray(goal, dtype=float)
    if goal.shape != (2,) or not np.isfinite(goal).all() or (goal < lower+BORDER).any() or (goal > upper-BORDER).any():raise ValueError('goal outside the safe tile')
    index = np.rint((goal-lower)/resolution).astype(int)
    if not clear[tuple(index)]:return np.full((n, n), np.inf, np.float32)
    field = dijkstra(graph, directed=False, indices=int(node[tuple(index)])).reshape(n, n).astype(np.float32)
    field[~free] = np.inf
    return field


@dataclass
class GeodesicGrid:
    distances: torch.Tensor
    origins: torch.Tensor
    resolution: float = RESOLUTION
    lower: float = 0.  # tile coordinate of grid cell 0 (terrain v11: -3 m)


def sample_distances(grid, xy, tiles):
    """Bilinear world-xy lookup, infinite at blocked/outside cells (2026-10-11)."""
    h = grid.distances;nx, ny = h.shape[1:]
    q = (xy-grid.origins[tiles]-grid.lower)/grid.resolution
    valid = torch.isfinite(q).all(-1)&(q>=0).all(-1)&(q[:, 0]<=nx-1)&(q[:, 1]<=ny-1)
    q = torch.nan_to_num(q).clamp_min(0);u, v = q[:, 0].clamp_max(nx-1), q[:, 1].clamp_max(ny-1)
    i, j = u.floor().long().clamp_max(nx-2), v.floor().long().clamp_max(ny-2)
    fu, fv = u-i, v-j
    values = torch.stack((h[tiles, i, j], h[tiles, i+1, j], h[tiles, i, j+1], h[tiles, i+1, j+1]), -1)
    weights = torch.stack(((1-fu)*(1-fv), fu*(1-fv), (1-fu)*fv, fu*fv), -1)
    blocked = ((~torch.isfinite(values))&(weights>1e-6)).any(-1)
    distance = (torch.where(torch.isfinite(values), values, torch.zeros_like(values))*weights).sum(-1)
    return torch.where(valid&~blocked, distance, torch.full_like(distance, float('inf')))
