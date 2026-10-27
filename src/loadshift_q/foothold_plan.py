"""Terrain judgement for deliberate stepping: where can a foot stand, which way should the body go, where should each foot land (2026-10-27).

User (2026-10-27): the policy should not flail until a foot happens to catch; it should see the rocks, judge where to step and plan the route,
like a climber reading a wall. This module is the judgement half of a DTC-style controller (Jenelten et al. 2024, Science Robotics: a
model-based planner chooses the footholds, a learned policy tracks them). It works on any 2.5D height grid: the onboard map at run time,
the ground truth in tests and pictures.

1. steppability(): per cell, can a foot stand here? Plane fit over the foot patch: slope, roughness (fit residual) and distance to an edge.
2. traversability(): per cell, may the body pass here and at what cost? Step height and slope at body scale; walls are blocked, a climbable
   rise costs extra, so the route climbs when going around is longer and goes around when climbing is not worth it.
3. plan_route(): A* over the traversability cost from start to goal.
4. plan_footholds(): along the route a trot of STEP_LENGTH_M steps; each swing foot lands on the most steppable cell within REACH_M of its
   nominal place, preferring small height changes from the stance foot.

All thresholds are named constants with their reason; they are first estimates for ANYmal C and are to be calibrated against what the
tracking policy can actually do.
"""
from dataclasses import dataclass
import heapq
import math
import numpy as np
from scipy import ndimage

VERSION = 'foothold-plan-v1'
FOOT_PATCH_M = .06        # radius of the plane fit for a foothold (ANYmal C foot about 0.03 m radius, plus position error)
SLOPE_OK_DEG, SLOPE_MAX_DEG = 30., 50.  # first set 20/35; stage-7 tiles have a 37 deg median foot-patch slope (90th pct 58) and the policy
# walks them (training success ~0.7), so 30/50 until calibrated on the policy's own touchdowns
ROUGH_OK_M, ROUGH_MAX_M = .01, .035     # plane-fit residual std within the patch
EDGE_DROP_M = .08         # a height change this large within EDGE_RADIUS_M of the foot is an edge
EDGE_RADIUS_M = .08
BODY_RADIUS_M = .35       # body-scale window for the route (half the 0.9 m x 0.6 m footprint)
STEP_CLIMB_MAX_M = .30    # largest rise the body may climb (ANYmal C leg ~0.5 m; with cargo a first estimate)
# Only the impossible is blocked; the hard is a cost, so the route weighs a climb against the detour (2026-10-27: blocking every slope
# over 45 deg and every patch with under 35 % steppable cells walled off the v12 curbs, and the route went 3.7-4.1 m around 0.2 m curbs).
SLOPE_BODY_MAX_DEG = 55.  # steepest body-scale slope a route may take
SLOPE_FREE_DEG, SLOPE_COST = 25., .6   # route cost 0.6 * ((slope - 25) / 20)^2: +0.6 per metre at 45 deg (slower, not impassable;
# first 3.0 made a 37 deg hill cost 2.5 x and the route went 4-7 m around it on flat ground)
CLIMB_COST_PER_M = 6.     # extra route cost per metre of rise, so a 0.2 m rock costs like a 1.2 m detour
STEPPABLE_FLOOR = .1      # body-scale share of steppable cells below which a cell is blocked (nowhere to put the feet)
SHARE_COST = 1.           # route cost (1 - share)^2 for scarce footholds
NOMINAL_FEET = np.array([[.448, .301], [-.448, .301], [.448, -.301], [-.448, -.301]])  # LF, LH, RF, RH in the body frame (env log)
FEET = ('LF', 'LH', 'RF', 'RH')
STEP_LENGTH_M = .25       # body advance per trot half-cycle
REACH_M = .15             # a foothold may move this far from its nominal place
STEP_UP_MAX_M = .30       # largest height change between a foot's successive footholds
SCORE_MIN = .3            # a candidate below this steppability is not used


@dataclass
class Grid:
    """heights[i, j] at xy = origin + resolution * (i, j) [m]."""
    heights: np.ndarray
    origin: tuple
    resolution: float

    def index(self, xy):
        return np.rint((np.asarray(xy, float)-self.origin)/self.resolution).astype(int)

    def xy(self, ij):
        return np.asarray(self.origin)+np.asarray(ij, float)*self.resolution

    def sample(self, xy):
        ij = (np.asarray(xy, float)-self.origin)/self.resolution
        return ndimage.map_coordinates(self.heights, np.moveaxis(np.atleast_2d(ij), -1, 0), order=1, mode='nearest')


def _disk(radius, resolution):
    r = max(1, int(round(radius/resolution)));y, x = np.mgrid[-r:r+1, -r:r+1]
    return (x*x+y*y <= r*r).astype(float)


def plane_fit(grid, radius):
    """Least-squares plane z = a x + b y + c over a disk of `radius` around every cell: slope [deg] and residual std [m]."""
    h = grid.heights;k = _disk(radius, grid.resolution);k /= k.sum();res = grid.resolution
    r = (k.shape[0]-1)//2;y, x = np.mgrid[-r:r+1, -r:r+1]*res
    m = lambda f:ndimage.convolve(f, k, mode='nearest')
    sxx, syy = (k*x*x).sum(), (k*y*y).sum()  # the disk is symmetric: sums of x, y, xy over it are 0
    mean = m(h)
    # convolution flips the kernel; the slope terms use correlation, so flip the coordinates
    a = ndimage.correlate(h, k*x, mode='nearest')/sxx
    b = ndimage.correlate(h, k*y, mode='nearest')/syy
    var = np.maximum(m(h*h)-mean**2-a*a*sxx-b*b*syy, 0.)
    return np.degrees(np.arctan(np.hypot(a, b))), np.sqrt(var)


def _soft(value, ok, limit):
    """1 at or below ok, 0 at or above limit, linear between."""
    return np.clip((limit-value)/(limit-ok), 0., 1.)


def steppability(grid):
    """Per cell 0..1: how well a foot can stand there (slope, roughness, no edge within EDGE_RADIUS_M)."""
    slope, rough = plane_fit(grid, FOOT_PATCH_M)
    k = _disk(EDGE_RADIUS_M, grid.resolution).astype(bool)
    drop = ndimage.maximum_filter(grid.heights, footprint=k)-ndimage.minimum_filter(grid.heights, footprint=k)
    # an even slope also spreads heights (2 R tan(slope) across the disk); only the rest is an edge (2026-10-27: without this every
    # stage-7 slope above ~37 deg read as an edge)
    edge = np.maximum(drop-2*EDGE_RADIUS_M*np.tan(np.radians(np.minimum(slope, 80.))), 0.)
    return _soft(slope, SLOPE_OK_DEG, SLOPE_MAX_DEG)*_soft(rough, ROUGH_OK_M, ROUGH_MAX_M)*_soft(edge, EDGE_DROP_M*.5, EDGE_DROP_M*1.5)


def traversability(grid, step_score=None):
    """(cost [>= 1 per metre], blocked [bool], rise [m]) per cell for the body route. rise is the height spread within BODY_RADIUS_M (what
    the body must climb to pass); above STEP_CLIMB_MAX_M, too steep, or too few footholds, the cell is blocked."""
    step_score = steppability(grid) if step_score is None else step_score
    k = _disk(BODY_RADIUS_M, grid.resolution).astype(bool)
    rise = ndimage.maximum_filter(grid.heights, footprint=k)-ndimage.minimum_filter(grid.heights, footprint=k)
    slope, _ = plane_fit(grid, BODY_RADIUS_M)
    share = ndimage.uniform_filter((step_score >= SCORE_MIN).astype(float), size=k.shape[0], mode='nearest')
    # the body-scale slope carries part of the rise; only the rest is a step to climb
    step = np.maximum(rise-np.tan(np.radians(slope))*2*BODY_RADIUS_M, 0.)
    blocked = (step > STEP_CLIMB_MAX_M)|(slope > SLOPE_BODY_MAX_DEG)|(share < STEPPABLE_FLOOR)
    cost = 1.+CLIMB_COST_PER_M*step+SLOPE_COST*(np.maximum(slope-SLOPE_FREE_DEG, 0.)/20.)**2+SHARE_COST*(1.-share)**2
    return cost, blocked, step


def plan_route(grid, start, goal, cost=None, blocked=None):
    """A* from start to goal over the traversability cost (8-connected; a diagonal move may not cut a blocked corner). Returns the route
    [N, 2] in world xy (None if unreachable) and its cost."""
    if cost is None:cost, blocked, _ = traversability(grid)
    n, m = cost.shape;s, g = tuple(grid.index(start)), tuple(grid.index(goal))
    blocked = blocked.copy();blocked[s] = blocked[g] = False  # the robot stands at the start; the goal is given
    res = grid.resolution;moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    h = lambda p:math.hypot(p[0]-g[0], p[1]-g[1])*res
    best = {s: 0.};parent = {};open_ = [(h(s), 0., s)]
    while open_:
        _, d, p = heapq.heappop(open_)
        if p == g:break
        if d > best.get(p, math.inf):continue
        for dx, dy in moves:
            q = (p[0]+dx, p[1]+dy)
            if not (0 <= q[0] < n and 0 <= q[1] < m) or blocked[q]:continue
            if dx and dy and (blocked[p[0]+dx, p[1]] or blocked[p[0], p[1]+dy]):continue
            nd = d+math.hypot(dx, dy)*res*.5*(cost[p]+cost[q])
            if nd < best.get(q, math.inf):best[q] = nd;parent[q] = p;heapq.heappush(open_, (nd+h(q), nd, q))
    if g not in best:return None, math.inf
    path = [g]
    while path[-1] != s:path.append(parent[path[-1]])
    return grid.xy(np.array(path[::-1])), best[g]


def resample(route, spacing):
    """Points every `spacing` metres along a polyline."""
    seg = np.linalg.norm(np.diff(route, axis=0), axis=1);s = np.concatenate(([0.], np.cumsum(seg)))
    t = np.arange(0., s[-1]+1e-9, spacing)
    return np.column_stack([np.interp(t, s, route[:, k]) for k in (0, 1)])


def plan_footholds(grid, route, score=None):
    """A trot along the route: body poses every STEP_LENGTH_M (heading along the route); in turn the LF+RH and RF+LH pairs swing to the most
    steppable cell within REACH_M of their nominal place, penalised by distance from it and by height change from the foot's last foothold.
    Returns a list of dicts (step, foot, xy, z, score, nominal_xy) and the body poses [K, 3] (x, y, yaw)."""
    score = steppability(grid) if score is None else score
    pts = resample(route, STEP_LENGTH_M)
    if len(pts) < 2:return [], np.zeros((0, 3))
    yaw = np.arctan2(*np.gradient(pts, axis=0)[:, ::-1].T)
    poses = np.column_stack((pts, yaw));res = grid.resolution;r = int(round(REACH_M/res))
    offs = np.array([(i, j) for i in range(-r, r+1) for j in range(-r, r+1) if i*i+j*j <= r*r])
    def nominal(pose, f):
        c, s = math.cos(pose[2]), math.sin(pose[2]);x, y = NOMINAL_FEET[f]
        return pose[:2]+np.array([c*x-s*y, s*x+c*y])
    last = {f: (nominal(poses[0], f), float(grid.sample(nominal(poses[0], f))[0])) for f in range(4)}
    plan = []
    for k in range(1, len(poses)):
        for f in ((0, 3) if k % 2 else (2, 1)):  # LF+RH, then RF+LH
            target = nominal(poses[k], f);ij = grid.index(target)+offs
            ok = (ij[:, 0] >= 0)&(ij[:, 0] < score.shape[0])&(ij[:, 1] >= 0)&(ij[:, 1] < score.shape[1])
            ij = ij[ok];xy = grid.xy(ij);z = grid.heights[ij[:, 0], ij[:, 1]];sc = score[ij[:, 0], ij[:, 1]]
            # the height change beyond what the ground itself does between the nominal places (2026-10-27: on a 37 deg slope a 0.5 m
            # stride rises 0.38 m by the slope alone and every foothold read as an over-tall step)
            expected = float(grid.sample(target)[0])-float(grid.sample(last[f][0])[0])
            dz = np.abs(z-last[f][1]-expected)
            value = sc-.5*np.linalg.norm(xy-target, axis=1)/REACH_M-.5*dz/STEP_UP_MAX_M
            value[(sc < SCORE_MIN)|(dz > STEP_UP_MAX_M)] = -np.inf
            if not np.isfinite(value).any():
                last[f] = (target, float(grid.sample(target)[0]))  # the next step starts from where the foot would be
                plan.append(dict(step=k, foot=FEET[f], xy=target.tolist(), z=last[f][1], score=0., nominal_xy=target.tolist(), feasible=False));continue
            b = int(np.argmax(value));last[f] = (xy[b], float(z[b]))
            plan.append(dict(step=k, foot=FEET[f], xy=xy[b].tolist(), z=float(z[b]), score=float(sc[b]), nominal_xy=target.tolist(), feasible=True))
    return plan, poses
