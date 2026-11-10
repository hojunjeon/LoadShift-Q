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
# Stepping stones (terrain v14, 2026-11-09, user: "a climber does not rub the wall until something catches; it reads the holds and places
# its hand"). For 12 days of planned stepping (s7 2200 .. s8 2711, 32 runs) only 0.6-3.3 % of the touchdowns landed within 5 cm of the
# planned foothold (mean miss 0.28-0.55 m): on v13 any rock face carries a foot, so scuffing until a foot catches climbs as well as aiming.
# A stone field makes the planned footholds the only support: a pit STONE_PIT_DEPTH_M deep across the whole route (tile and apron), and in a
# corridor STONE_CORRIDOR_M either side of the straight route a grid of flat-topped stones (their tops follow the ground, so a stone on a
# 36 deg grade is not a stair step) with gaps between them. A foot off a stone drops into the pit. Outside the corridor the pit has no stone
# and the progress field treats it as a wall (pit_walls), so the only way over is across the stones.
# stones-v2 (terrain v15, stage-8 2800 review, 2026-11-09): the stoneless pit outside the corridor was a trap, not a choice. Formal
# trials 3, 4, 11, 12 (stages 4-5) entered it 2.0-2.4 m beside the straight route (the corridor edge) and stayed 29 s, 49 s, fell, 44 s;
# in training (run 137, 21,570 stage-4 episodes) 50.5 % of the episodes and 63 % of the failures ended there. The pit is 0.5 m deep with
# no stone to climb onto and its cells are walls of the progress field (no progress signal inside). Both QH evaluators: put stones along
# the whole band. A field of stones-v2 carries stone_corridor_m = half its length: stones fill the band inside the walkable extent and
# pit_walls is empty; the field placement draws are those of stones-v1.
STONES_VERSION = 'stones-v1'
STONES_FULL_VERSION = 'stones-v2'
# stones-v3 (terrain v16, stepping-v3, 2026-11-10, user: "like climbing: perceive, decide which foot goes where, then place it; not
# flailing until a run gets lucky"). stones-v1/v2 kept the gaps at 0.05-0.15 m because route_field planned footholds into wider gaps;
# that is a crack under a 0.5 m stone, and the formal 2800/3200 band crossings ran over it at 1.0-2.09 m/s with no choice to make.
# The planner's footholds are no longer a reward target (touchdown_quality judges the landed cell), so the gaps follow the goal instead:
# per tile uniform in stone_gaps_v3(stage), up to 0.40 m (the route_field body judgement still closes gaps up to STRIDE_GAP_CELLS, 0.5 m),
# on smaller, irregularly placed stones. The pit is STONE_V3_PIT_DEPTH_M deep: a foot in a gap loses support and the lower leg drops in,
# but the robot can climb back out (0.5 m left a leg trapped under the body). The stones fill the whole band (stones-v2).
STONES_V3_VERSION = 'stones-v3'
# 3.5-4.5 cells of the 0.1 m actor scan: a stone is visible and a foot (0.03 m radius) has room on it. First 0.30 m: route_field wants a
# whole 3 x 3 cell patch on a hold, a 0.31 m stone gave it none, and it blocked 60 % of that band (stage-5 seed 2008, CPU check 2026-11-10).
STONE_V3_SIZE_M = (.35, .45)
STONE_V3_JITTER_M = .04          # irregular layout: no fixed stride fits every row
STONE_V3_PIT_DEPTH_M = .35       # deeper than foothold_plan.STEP_UP_MAX_M (0.30) like stones-v1/v2
STONE_GRADE_SPAN_M = 1.5        # field_grade_deg samples the ground at the centre and this far either side (stones-v1: corridor - 0.5)
STONE_BAND_M = (1.0, 1.8)       # pit width along the route (2-3 rows of stones)
STONE_BAND_LENGTH_M = 24.       # across the route: past both ends of the walkable extent (-3..11 m); the mesh cut stops at the mesh
STONE_CORRIDOR_M = 2.           # stones within this distance of the straight route, either side
STONE_SIZE_M = (.50, .60)       # stone side: the onboard map is 0.1 m and the foothold fit 3 x 3 cells, so only the cells whose patch
# lies wholly on a stone are footholds; route_field blocks a body window with under foothold_plan.STEPPABLE_FLOOR (10 %) of them, and
# 0.40-0.50 m stones gave about 8 % (the planner turned back at every field, CPU check 2026-11-09)
STONE_PIT_DEPTH_M = .5          # deeper than foothold_plan.STEP_UP_MAX_M (0.30): the planner never puts a foot on the pit floor
STONE_TOP_M = (-.03, .06)       # stone top above the ground under its centre
# Stone tops on a grade (CPU check 2026-11-09): tops that followed the stage-8 ground were 45-54 deg planes, where route_field gives a foot no
# score (foothold_plan.SLOPE_MAX_DEG 50) and a real foot slides. A top is a plane through the ground under its centre with the ground's
# gradient scaled down to at most STONE_TILT_MAX_DEG; the rest of the rise becomes a step between neighbouring stones, as on stepping
# stones up a hill. A field is left out where the ground under it is steeper than STONE_GROUND_MAX_DEG. First 35 deg (a 0.7 m pitch
# leaves a 0.29 m step between stone edges): in the CPU check route_field crossed every stage-4/5 field (22/22 kinematic walks arrived)
# but neither of the two stage-6 fields that passed 35 deg (both walks stopped before them); 25 deg keeps the stage-4/5 fields.
STONE_TILT_MAX_DEG = 20.
STONE_GROUND_MAX_DEG = 25.
STONE_JITTER_M = .015           # stone centre jitter (with the +-0.01 m size jitter a gap widens by at most 0.05 m)
STONE_CLEAR_OF_ENDS_M = 1.1     # the spawn disk (0.65 m) and the goal square (0.7 m half side) stay clear of the pit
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


def stone_gaps(stage):
    """(lo, hi) gap between stones [m] of a stage 1..9, None without a stone field (stages 1-2). Every tile draws its gap uniformly, so a
    batch mixes easy fields (gaps a misplaced foot still bridges) with hard ones."""
    if not 1 <= stage <= 9:raise ValueError('stage must be 1..9')
    # at most 0.15 m (+ 2 x STONE_JITTER_M): a gap that holds three 0.1 m map cells has a middle cell whose whole 3 x 3 foot patch is flat pit
    # floor, and route_field (heights relative to the ground at the nominal place, here the pit) then planned footholds in the pit (CPU check
    # 2026-11-09: gaps 0.18-0.20 m up to 9 per field, gaps up to 0.15 m 0-1). From stage 6 the ground is mostly steeper than
    # STONE_GROUND_MAX_DEG and the field is left out.
    return None if stage < 3 else (.05, .15)


def stone_gaps_v3(stage):
    """stones-v3 (lo, hi) gap [m] of a stage 1..9, None without a field (stages 1-2). Every tile draws uniformly, so a batch mixes gaps a
    misplaced foot still bridges (0.10 m) with gaps that only a chosen foothold crosses (wider than a trot step lands blind)."""
    if not 1 <= stage <= 9:raise ValueError('stage must be 1..9')
    # from stage 5 at most 0.35 m: at 0.40 m route_field blocked or circled 3 of 10 stage-5 bands in the kinematic walk (CPU check 2026-11-10,
    # docs walk_stats: v15 9/10, v16 at 0.40 m 7/10); along a band the stones still cover about half of a line, so a blind foot falls in.
    return None if stage < 3 else {3: (.10, .25), 4: (.10, .32)}.get(stage, (.10, .35))


def rectangle(o):
    c, s = np.cos(o['yaw']), np.sin(o['yaw'])
    return np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*np.array([o['length'], o['width']])/2 @ np.array([[c, s], [-s, c]])+o['xy']


def distance_to(o, point):
    """Distance from a point to the rectangle of o (0 inside)."""
    delta = np.asarray(point, float)-np.asarray(o['xy']);c, s = np.cos(o['yaw']), np.sin(o['yaw'])
    u, v = abs(delta[0]*c+delta[1]*s)-o['length']/2, abs(-delta[0]*s+delta[1]*c)-o['width']/2
    return float(np.hypot(max(u, 0.), max(v, 0.)))


def draw(stage, seed, start, goal, lower=-3., upper=11., stones=False, full=False, v3=False):
    """The crossings of one tile: dicts like goal_terrain obstacles (component 'curbs' or 'gaps', xy, length across the route, width along
    it, height_m, yaw). Curbs stay 0.8 m inside the walkable extent (lower, upper); gaps stay inside the tile (0.4..7.6 m).
    stones (terrain v14): first a stone field ('stones', see STONES_VERSION) centred on the straight route, then the curbs and gaps where
    room is left. full (terrain v15, STONES_FULL_VERSION): the field's stones fill its whole length (no stoneless pit). v3 (terrain v16,
    STONES_V3_VERSION): full, with the stones-v3 sizes, gaps, jitter and pit depth (the field carries them: stone_jitter_m, pit_depth_m)."""
    (lc, lh, gc, gw) = parameters(stage)
    rng = np.random.default_rng(seed ^ 0xC2055)
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    route = goal-start;span = float(np.linalg.norm(route));direction = route/span;side = np.array([-direction[1], direction[0]])
    yaw = math.atan2(direction[1], direction[0])+math.pi/2
    kinds = ['curbs']*int(rng.integers(lc[0], lc[1]+1))+['gaps']*int(rng.integers(gc[0], gc[1]+1))
    placed = []
    gaps = (stone_gaps_v3(stage) if v3 else stone_gaps(stage)) if stones else None
    sizes, depth = (STONE_V3_SIZE_M, STONE_V3_PIT_DEPTH_M) if v3 else (STONE_SIZE_M, STONE_PIT_DEPTH_M)
    if gaps is not None:
        srng = np.random.default_rng(seed ^ 0x5701E5)  # its own stream: the curbs and gaps of v12/v13 keep their draws
        for _ in range(200):
            size, gap = float(srng.uniform(*sizes)), float(srng.uniform(*gaps));pitch = size+gap
            rows = max(2, int(round((srng.uniform(*STONE_BAND_M)-gap)/pitch)))
            o = dict(component='stones', length=STONE_BAND_LENGTH_M, width=rows*pitch+gap, height_m=-depth, yaw=yaw,
                     stone_size=size, stone_gap=gap, stone_rows=rows, stone_seed=int(srng.integers(1 << 31)),
                     stone_corridor_m=STONE_BAND_LENGTH_M/2 if (full or v3) else STONE_CORRIDOR_M)
            if v3:o.update(stone_jitter_m=STONE_V3_JITTER_M, pit_depth_m=depth)
            o['xy'] = (start+route*srng.uniform(.35, .65)).tolist()
            if min(distance_to(o, start), distance_to(o, goal)) < STONE_CLEAR_OF_ENDS_M:continue
            placed.append(o);break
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


def stone_cells(o, lower=-3., upper=11.):
    """The stones of a stone field o: dicts (xy, length, width, height_m = top above the ground, yaw) on a grid of o['stone_rows'] rows
    along the route and as many columns as fit in the corridor (o['stone_corridor_m'], default STONE_CORRIDOR_M, either side of the field
    centre), gap o['stone_gap'] to the pit edges and between stones; stones that would reach within 0.4 m of the walkable extent's edge are
    left out."""
    rng = np.random.default_rng(o['stone_seed']);size, gap, rows = o['stone_size'], o['stone_gap'], o['stone_rows'];pitch = size+gap
    cols = max(1, int((2*o.get('stone_corridor_m', STONE_CORRIDOR_M)-gap)//pitch))
    c, s = math.cos(o['yaw']), math.sin(o['yaw']);u_axis, v_axis = np.array([c, s]), np.array([-s, c])  # u across the route, v along it
    centre = np.asarray(o['xy'], float);cells = [];jitter = o.get('stone_jitter_m', STONE_JITTER_M)
    for i in range(cols):
        for j in range(rows):
            u = (i-(cols-1)/2)*pitch+rng.uniform(-jitter, jitter)
            v = -o['width']/2+gap+size/2+j*pitch+rng.uniform(-jitter, jitter)
            xy = centre+u*u_axis+v*v_axis;k = dict(component='stone', xy=xy.tolist(), yaw=o['yaw'], height_m=float(rng.uniform(*STONE_TOP_M)),
                                                    length=float(size+rng.uniform(-.02, .02)), width=float(size+rng.uniform(-.02, .02)))
            if (rectangle(k) < lower+.4).any() or (rectangle(k) > upper-.4).any():continue
            cells.append(k)
    return cells


def ground_gradient(heights, xy, half=.5):
    """The ground gradient (dz/dx, dz/dy) at xy from central differences over +-half m; heights(points [N, 2]) -> z [N]."""
    x, y = xy;z = np.asarray(heights(np.array([[x+half, y], [x-half, y], [x, y+half], [x, y-half]])), float)
    return np.array([(z[0]-z[1])/(2*half), (z[2]-z[3])/(2*half)])


def field_grade_deg(o, heights):
    """The steepest ground grade [deg] under a stone field: at its centre and at the corridor's two ends."""
    c, s = math.cos(o['yaw']), math.sin(o['yaw']);centre = np.asarray(o['xy'], float)
    points = [centre+u*np.array([c, s]) for u in (-STONE_GRADE_SPAN_M, 0., STONE_GRADE_SPAN_M)]
    return max(math.degrees(math.atan(float(np.linalg.norm(ground_gradient(heights, p))))) for p in points)


def stone_top(k, heights):
    """heights(points) of one stone's top plane: through the ground under its centre plus k['height_m'], with the ground gradient scaled to
    at most STONE_TILT_MAX_DEG."""
    centre = np.asarray(k['xy'], float);g = ground_gradient(heights, centre);n = float(np.linalg.norm(g))
    limit = math.tan(math.radians(STONE_TILT_MAX_DEG))
    if n > limit:g = g*limit/n
    z0 = float(np.asarray(heights(centre[None]), float)[0])
    return lambda points:z0+(np.asarray(points, float)-centre)@g


def pit_walls(o):
    """The two parts of a stone field's pit outside the stone corridor, as goal_terrain walls (the progress field does not cross them);
    none for a stones-v2 field (its corridor is its whole length)."""
    c, s = math.cos(o['yaw']), math.sin(o['yaw']);inner = o.get('stone_corridor_m', STONE_CORRIDOR_M);half = o['length']/2
    if inner >= half:return []
    return [dict(component='walls', xy=(np.asarray(o['xy'], float)+sign*(inner+half)/2*np.array([c, s])).tolist(), length=half-inner,
                 width=o['width'], height_m=0., yaw=o['yaw']) for sign in (-1., 1.)]


def clear_of(o, crossings, margin=.3):
    """True when the obstacle o (goal_terrain box, trench or wall) keeps `margin` from every crossing. All of them lie across the route
    (same yaw), so the test is the gap between two aligned rectangles."""
    for c in crossings:
        delta = np.asarray(o['xy'], float)-np.asarray(c['xy']);cy, sy = np.cos(c['yaw']), np.sin(c['yaw'])
        across, along = abs(delta[0]*cy+delta[1]*sy), abs(-delta[0]*sy+delta[1]*cy)
        if across < (c['length']+o['length'])/2+margin and along < (c['width']+o['width'])/2+margin:return False
    return True


def curb_mesh(o, heights, step=MESH_STEP_M, bottom=.2):
    """A curb whose top is the ground plus o['height_m'] on a `step` grid and whose sides go `bottom` m below the ground (a stone of a
    stone field: below the pit floor). heights(points [N, 2]) -> ground z [N] in tile coordinates."""
    nu, nv = max(2, int(math.ceil(o['length']/step))+1), max(2, int(math.ceil(o['width']/step))+1)
    u, v = np.linspace(-o['length']/2, o['length']/2, nu), np.linspace(-o['width']/2, o['width']/2, nv)
    uu, vv = np.meshgrid(u, v, indexing='ij');c, s = np.cos(o['yaw']), np.sin(o['yaw'])
    xy = np.stack((o['xy'][0]+uu*c-vv*s, o['xy'][1]+uu*s+vv*c), -1).reshape(-1, 2)
    ground = np.asarray(heights(xy), float)
    top = np.column_stack((xy, ground+o['height_m']));bottom = np.column_stack((xy, ground-bottom))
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
