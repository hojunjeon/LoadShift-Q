"""Crossable obstacles that span the route: curbs to climb and gaps to stride (terrain v12 candidate, 2026-10-26).

User (2026-10-23, 2026-10-26: "it just always detours"): an obstacle the robot can overcome should be overcome when that is the efficient
way; going around everything is not efficiency. In v11 every crossable obstacle is a 0.6-1.2 m box or a 1-2.5 m trench near the straight
route, so going around adds 0.13-0.38 m (median, formal 1000-1400) while a climb risks the -200 body-contact end: always detouring was the
optimal policy, and 0 of 233 route obstacles were crossed. Here the crossable obstacles span the route:

- curb: a raised band CURB_LENGTH_M long across the route, its top following the ground at height h (a flat top on a 28 deg route grade
  would leave one end a wall). It may reach into the v11 apron, so going around stays possible but costs about 2-3 m more than the climb.
- gap: a 0.4 m deep trench GAP_LENGTH_M long across the route inside the tile (the apron is not cut), to stride over.

Heights and widths rise with the stage and stay inside what the policy already climbs on rocks (rock-cost bands start at 0.24 m). The 1 m
walls of v11 stay: those still have to be gone around. Pure numpy/trimesh; goal_terrain decides whether a terrain variant uses this.
"""
import math
import numpy as np
import trimesh

VERSION = 'crossings-v1'
CURB_LENGTH_M = (4.5, 7.)
CURB_DEPTH_M = (.5, 1.)
GAP_LENGTH_M = (3., 5.)
CLEAR_OF_ENDS_M = 1.  # start and goal stay this far from any crossing
SEPARATION_M = 1.2    # along the route, between two crossings
MESH_STEP_M = .2


def parameters(stage):
    """(curb count (lo, hi), curb height (lo, hi) [m], gap count (lo, hi), gap width (lo, hi) [m]) of a stage 1..9."""
    if not 1 <= stage <= 9:raise ValueError('stage must be 1..9')
    return {1: ((0, 0), (0., 0.), (0, 0), (0., 0.)),
            2: ((1, 1), (.06, .10), (0, 0), (0., 0.)),
            3: ((1, 1), (.08, .14), (0, 0), (0., 0.)),
            4: ((1, 1), (.10, .18), (0, 1), (.15, .25)),
            5: ((1, 1), (.12, .22), (0, 1), (.20, .30))}.get(stage, ((1, 2), (.15, .26), (1, 1), (.25, .40)))


def rectangle(o):
    c, s = np.cos(o['yaw']), np.sin(o['yaw'])
    return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*np.array([o['length'], o['width']])/2 @ np.array([[c, s], [-s, c]])+o['xy']


def distance_to(o, point):
    """Distance from a point to the rectangle of o (0 inside)."""
    delta = np.asarray(point, float)-np.asarray(o['xy']);c, s = np.cos(o['yaw']), np.sin(o['yaw'])
    u, v = abs(delta[0]*c+delta[1]*s)-o['length']/2, abs(-delta[0]*s+delta[1]*c)-o['width']/2
    return float(np.hypot(max(u, 0.), max(v, 0.)))


def draw(stage, seed, start, goal, lower=-3., upper=11.):
    """The crossings of one tile: dicts like goal_terrain obstacles (component 'curbs' or 'gaps', xy, length across the route, width along
    it, height_m, yaw). Curbs stay 0.8 m inside the walkable extent (lower, upper); gaps stay inside the tile (0.4..7.6 m)."""
    (lc, lh, gc, gw) = parameters(stage)
    rng = np.random.default_rng(seed ^ 0xC2055)
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    route = goal-start;span = float(np.linalg.norm(route));direction = route/span;side = np.array([-direction[1], direction[0]])
    yaw = math.atan2(direction[1], direction[0])+math.pi/2
    kinds = ['curbs']*int(rng.integers(lc[0], lc[1]+1))+['gaps']*int(rng.integers(gc[0], gc[1]+1))
    placed = []
    for kind in kinds:
        for _ in range(200):
            if kind == 'curbs':
                o = dict(component=kind, length=float(rng.uniform(*CURB_LENGTH_M)), width=float(rng.uniform(*CURB_DEPTH_M)), height_m=float(rng.uniform(*lh)))
                inner = (lower+.8, upper-.8)
            else:
                o = dict(component=kind, length=float(rng.uniform(*GAP_LENGTH_M)), width=float(rng.uniform(*gw)), height_m=-.4)
                inner = (.4, 7.6)
            o['xy'] = (start+route*rng.uniform(.3, .7)+side*rng.uniform(-.5, .5)).tolist();o['yaw'] = yaw
            poly = rectangle(o)
            if (poly < inner[0]).any() or (poly > inner[1]).any():continue
            if min(distance_to(o, start), distance_to(o, goal)) < CLEAR_OF_ENDS_M:continue
            along = (np.asarray(o['xy'])-start)@direction
            if any(abs(along-(np.asarray(q['xy'])-start)@direction) < (o['width']+q['width'])/2+SEPARATION_M for q in placed):continue
            placed.append(o);break
    return placed


def clear_of(o, crossings, margin=.3):
    """True when the obstacle o (goal_terrain box, trench or wall) keeps `margin` from every crossing. All of them lie across the route
    (same yaw), so the test is the gap between two aligned rectangles."""
    for c in crossings:
        delta = np.asarray(o['xy'], float)-np.asarray(c['xy']);cy, sy = np.cos(c['yaw']), np.sin(c['yaw'])
        across, along = abs(delta[0]*cy+delta[1]*sy), abs(-delta[0]*sy+delta[1]*cy)
        if across < (c['length']+o['length'])/2+margin and along < (c['width']+o['width'])/2+margin:return False
    return True


def curb_mesh(o, heights, step=MESH_STEP_M):
    """A curb whose top is the ground plus o['height_m'] on a `step` grid and whose sides go 0.2 m below the ground. heights(points [N, 2])
    -> ground z [N] in tile coordinates."""
    nu, nv = max(2, int(math.ceil(o['length']/step))+1), max(2, int(math.ceil(o['width']/step))+1)
    u, v = np.linspace(-o['length']/2, o['length']/2, nu), np.linspace(-o['width']/2, o['width']/2, nv)
    uu, vv = np.meshgrid(u, v, indexing='ij');c, s = np.cos(o['yaw']), np.sin(o['yaw'])
    xy = np.stack((o['xy'][0]+uu*c-vv*s, o['xy'][1]+uu*s+vv*c), -1).reshape(-1, 2)
    ground = np.asarray(heights(xy), float)
    top = np.column_stack((xy, ground+o['height_m']));bottom = np.column_stack((xy, ground-.2))
    index = lambda i, j:i*nv+j
    faces = []
    for i in range(nu-1):
        for j in range(nv-1):
            a, b, c2, d = index(i, j), index(i+1, j), index(i+1, j+1), index(i, j+1)
            faces += [[a, b, c2], [a, c2, d]]
    ring = [index(i, 0) for i in range(nu)]+[index(nu-1, j) for j in range(1, nv)]+[index(i, nv-1) for i in range(nu-2, -1, -1)]+[index(0, j) for j in range(nv-2, 0, -1)]
    n = len(top)
    for k in range(len(ring)):
        a, b = ring[k], ring[(k+1) % len(ring)]
        faces += [[a, n+a, n+b], [a, n+b, b]]
    mesh = trimesh.Trimesh(vertices=np.vstack((top, bottom)), faces=faces, process=False)
    mesh.metadata['component'] = 'curbs'
    return mesh
