"""Receding-horizon route and footholds on the onboard map, batched in torch (2026-10-28).

User (2026-10-28): the robot cannot see the whole obstacle field from the start, so it plans a rough route at the start and then judges in
real time where to put each foot, when to push and how to move the joints. It must neither flail until a foot happens to catch nor take the
easy outer path. foothold_plan.py holds the judgement on a known map (pictures, tests); this module applies the same judgement to what the
robot has seen so far, for thousands of worlds at once:

1. window(): the robot-centred square of the rolling onboard map (heights, known).
2. analyse(): per cell the foot steppability and the body route cost, foothold_plan's rules at the map resolution with unseen cells left out
   of every fit. A seen wall is blocked; an unseen cell is passable at the mean cost of the passable cells seen so far times
   UNKNOWN_FACTOR (the unseen ground is expected to be like the seen ground; the robot goes and looks, then replans).
   Outside the operating area (geofence, known to a real operator) the cost is GEOFENCE_COST times higher.
3. cost_to_go(): wavefront (Bellman-Ford) relaxation of the route cost from the goal on a ROUTE_CELL_M grid; a goal outside the window
   enters through the window edge at its straight-line distance times that unseen cost.
4. route(): steepest descent of the cost-to-go from the robot: waypoints ahead.
5. footholds(): per foot the best steppable cell within REACH_M of its nominal place under the body a stride ahead on the route.

The policy executes: it reads the waypoints and the footholds and decides the timing, the forces and the joints itself.
"""
import math
import torch
import torch.nn.functional as F
from loadshift_q import foothold_plan as fp

VERSION = 'route-field-v1'
# Unseen cells (2026-10-28): a fixed 1.5 was cheaper than seen stage-7 ground (~2.5 per metre: slopes, rocks), so every replan turned toward
# unseen ground, found it as dear and turned again (kinematic walks: 12/20 arrivals, 7 of the 8 failures oscillating or stuck, while all 20
# tiles have a route when fully known). The unseen cost is now the seen passable mean, at least UNKNOWN_MIN_COST.
UNKNOWN_FACTOR = 1.1
UNKNOWN_MIN_COST = 1.2
GEOFENCE_COST = 4.    # factor outside the operating area (= goal_terrain.APRON_COST, the training progress field)
KNOWN_SHARE = .8      # a body window with this share of seen cells is judged on what was seen; less is partly unknown
FOOT_CELLS = 3        # foot-patch plane fit at 0.1 m: 3 x 3 cells (the 0.06 m disk of foothold_plan is under one cell)
BODY_CELLS = 7        # body window 0.7 m (the square with the area of foothold_plan's 0.35 m disk)
STRIDE_GAP_CELLS = 5  # pits up to ~0.45 m wide do not stop the body; the feet stride over them (v12 gaps are 0.25-0.40 m from stage 6)
MEDIAN_CELLS = 3      # median filter of the seen heights before judging: removes single-cell sensor outliers (3 % at +-0.3 m) that read
# as walls in a max-min spread (stage-7 kinematic walks: 6/10 arrivals with sensor noise, 8/10 without)
STEP_RESIDUAL_GAIN = 4.  # body-scale step estimate from the plane-fit residual std (a centred step of height H: std H / 4)
# The trail (2026-10-28): cells the robot has stood on are never blocked (it came that way, it can go back: a kinematic stage-7 walk walked
# between two 1 m walls before seeing them, and the inflated walls then closed the way it came), and every replan there adds VISIT_COST
# per metre up to VISIT_CAP, so going back and forth makes that way dearer (oscillation: 4 of the 6 failures in 20 stage-7 walks).
TRAIL_RADIUS_M = .25
VISIT_COST = .5
VISIT_CAP = 5.
ROBOT_FREE_CELLS = 1  # route cells within this Chebyshev radius of the robot are never blocked: it stands there, it can leave
ROUTE_CELL_M = .2     # the cost-to-go grid (2 x 2 map cells)
RELAX_ITERS = 72      # wavefront sweeps on the route grid (32 x 32 cells: a detour path is at most ~60 cells)
WAYPOINTS_M = (.4, .8, 1.2)
STRIDE_AHEAD_M = .25  # the footholds belong to the body this far ahead on the route (one trot half-cycle, foothold_plan.STEP_LENGTH_M)
# The body turns toward the route over several steps (2026-10-28 GPU smoke: training worlds start at a random yaw; footholds laid out at the
# route heading at once sat behind a robot facing away, 1.2-1.35 rad mean heading error and 0.6-0.75 m touchdown errors). The footholds
# use the body yaw turned toward the route by at most MAX_TURN_RAD (about 1 rad/s over a 0.3 s trot half-cycle).
MAX_TURN_RAD = .3
_BIG = 1e4
_MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


class TrailMap:
    """Per-env rolling count of replans the robot spent on every cell (world-cell keyed like onboard_map.RollingMap)."""

    def __init__(self, envs, device='cpu', cells=64, resolution=.1):
        self.cells, self.resolution = cells, resolution
        self.count = torch.zeros(envs, cells, cells, device=device)
        self.key = torch.full((envs, cells, cells), -1, dtype=torch.int32, device=device)
        r = int(round(TRAIL_RADIUS_M/resolution))
        self.disk = torch.tensor([(i, j) for i in range(-r, r+1) for j in range(-r, r+1) if i*i+j*j <= r*r], device=device)

    def reset(self, ids):
        if len(ids):self.key[ids] = -1;self.count[ids] = 0.

    def _slots(self, ij):
        key = ((ij[..., 0]+(1 << 12))*(1 << 13)+(ij[..., 1]+(1 << 12))).int()
        slot = torch.remainder(ij, self.cells);return key, slot[..., 0]*self.cells+slot[..., 1]

    def mark(self, xy, env_ids=None):
        """One replan at base xy [B, 2] of envs env_ids (default all): +1 on the cells within TRAIL_RADIUS_M."""
        ids = torch.arange(len(xy), device=xy.device) if env_ids is None else env_ids
        ij = torch.floor(xy/self.resolution).long()[:, None]+self.disk[None]
        key, slot = self._slots(ij);flat = (ids[:, None]*self.cells*self.cells+slot).view(-1);key = key.view(-1)
        same = self.key.view(-1)[flat] == key
        self.count.view(-1)[flat] = torch.where(same, self.count.view(-1)[flat], torch.zeros_like(key, dtype=self.count.dtype))+1.
        self.key.view(-1)[flat] = key

    def sample(self, xy, env_ids=None):
        """Replan count at world xy [B, P, 2] (0 where never stood or overwritten)."""
        ids = torch.arange(len(xy), device=xy.device) if env_ids is None else env_ids
        key, slot = self._slots(torch.floor(xy/self.resolution).long());flat = ids[:, None]*self.cells*self.cells+slot
        return torch.where(self.key.view(-1)[flat] == key, self.count.view(-1)[flat], torch.zeros_like(xy[..., 0]))


def window(onboard, center_xy, env_ids=None, cells=None, trail=None):
    """Heights [B, W, W], known [B, W, W] and the world xy of cell (0, 0) [B, 2] of the W x W map square around center_xy [B, 2]
    (cell (i, j) covers origin + resolution * (i, j) +- resolution / 2, axis-aligned in the world)."""
    res = onboard.resolution;cells = onboard.cells if cells is None else cells
    c0 = torch.floor(center_xy/res)-cells//2
    k = torch.arange(cells, device=center_xy.device, dtype=center_xy.dtype)
    gx, gy = torch.meshgrid(k, k, indexing='ij')
    xy = (c0[:, None, None, :]+torch.stack((gx, gy), -1)[None]+.5)*res
    h, known = onboard.sample(xy.view(len(xy), -1, 2), env_ids)
    out = (h.view(len(xy), cells, cells), known.view(len(xy), cells, cells), (c0+.5)*res)
    if trail is not None:out = out+(trail.sample(xy.view(len(xy), -1, 2), env_ids).view(len(xy), cells, cells),)
    return out


def _box(x, k):
    """Sum of x [B, H, W] over the k x k square around every cell (zero outside)."""
    return F.conv2d(x[:, None], torch.ones(1, 1, k, k, device=x.device, dtype=x.dtype), padding=k//2)[:, 0]


def plane_fit(h, w, k, res):
    """Weighted least-squares plane over the k x k square (w: 0/1 seen): slope [deg], residual std [m], seen count. Cells with under 3 seen
    cells get slope 0 and residual 0 (the count says so)."""
    r = k//2;o = torch.arange(-r, r+1, device=h.device, dtype=h.dtype)*res
    ox, oy = torch.meshgrid(o, o, indexing='ij')
    kern = torch.stack((torch.ones_like(ox), ox, oy, ox*ox, oy*oy, ox*oy))[:, None]  # moments of the offsets
    wh = w*h
    m_w = F.conv2d(w[:, None], kern, padding=r)          # S, Sx, Sy, Sxx, Syy, Sxy
    m_h = F.conv2d(wh[:, None], kern[:3], padding=r)    # Sh, Sxh, Syh
    shh = _box(wh*h, k)
    S, Sx, Sy, Sxx, Syy, Sxy = m_w.unbind(1);Sh, Sxh, Syh = m_h.unbind(1)
    # the 3 x 3 normal equations [[Sxx Sxy Sx] [Sxy Syy Sy] [Sx Sy S]] (a b c) = (Sxh Syh Sh) by Cramer's rule, element-wise
    Sxx, Syy, S = Sxx+1e-6, Syy+1e-6, S+1e-6
    c00, c01, c02 = Syy*S-Sy*Sy, Sxy*S-Sy*Sx, Sxy*Sy-Syy*Sx
    det = (Sxx*c00-Sxy*c01+Sx*c02).clamp_min(1e-12)
    a = (Sxh*c00-Sxy*(Syh*S-Sy*Sh)+Sx*(Syh*Sy-Syy*Sh))/det
    b = (Sxx*(Syh*S-Sy*Sh)-Sxh*c01+Sx*(Sxy*Sh-Syh*Sx))/det
    c = (Sxx*(Syy*Sh-Syh*Sy)-Sxy*(Sxy*Sh-Syh*Sx)+Sxh*c02)/det
    var = (shh-a*Sxh-b*Syh-c*Sh)/S.clamp_min(1.)
    ok = S >= 3
    slope = torch.where(ok, torch.rad2deg(torch.atan(torch.hypot(a, b))), torch.zeros_like(a))
    return slope, torch.where(ok, var.clamp_min(0.).sqrt(), torch.zeros_like(a)), S


def median_seen(h, known, k=MEDIAN_CELLS):
    """k x k median of the heights, unseen neighbours replaced by the cell's own height; unseen cells unchanged."""
    B, n, m = h.shape;own = h[:, None]
    nb = F.unfold(h[:, None], k, padding=k//2).view(B, k*k, n, m);kn = F.unfold(known[:, None].to(h.dtype), k, padding=k//2).view(B, k*k, n, m) > 0
    return torch.where(known, torch.where(kn, nb, own).median(1).values, h)


def _spread(h, known, k):
    """Height spread (max - min) of the seen cells in the k x k square, 0 where none is seen."""
    hi = F.max_pool2d(torch.where(known, h, torch.full_like(h, -_BIG))[:, None], k, 1, k//2)[:, 0]
    lo = -F.max_pool2d(torch.where(known, -h, torch.full_like(h, -_BIG))[:, None], k, 1, k//2)[:, 0]
    return torch.where(hi > -_BIG/2, hi-lo, torch.zeros_like(h))


def _close(h, known, k):
    """Morphological closing of the seen heights over k x k: pits and cracks narrower than k cells are filled (the body passes over them;
    the feet still see them in the raw heights). Unseen cells stay as they are."""
    fill = lambda x, v:torch.where(known, x, torch.full_like(x, v))
    up = F.max_pool2d(fill(h, -_BIG)[:, None], k, 1, k//2)[:, 0]
    down = -F.max_pool2d(fill(-up, -_BIG)[:, None], k, 1, k//2)[:, 0]
    return torch.where(known, torch.minimum(torch.maximum(down, h), torch.where(up > -_BIG/2, up, h)), h)


def _soft(value, ok, limit):
    return ((limit-value)/(limit-ok)).clamp(0., 1.)


def analyse(h, known, res, outside=None, visits=None):
    """Per cell: foot steppability score [B, H, W] (0 on unseen cells), route cost per metre [B, H, W] and blocked [B, H, W] (foothold_plan
    rules; see the module docstring for unseen cells). outside [B, H, W]: cells outside the operating area (cost x GEOFENCE_COST)."""
    w = known.to(h.dtype);base = (h*w).sum((1, 2), keepdim=True)/w.sum((1, 2), keepdim=True).clamp_min(1.)
    h = torch.where(known, h-base, torch.zeros_like(h))  # relative heights keep the float32 moments exact
    slope, rough, seen = plane_fit(h, w, FOOT_CELLS, res)
    edge = (_spread(h, known, FOOT_CELLS)-2*res*torch.tan(torch.deg2rad(slope.clamp(max=80.)))).clamp_min(0.)
    score = (_soft(slope, fp.SLOPE_OK_DEG, fp.SLOPE_MAX_DEG)*_soft(rough, fp.ROUGH_OK_M, fp.ROUGH_MAX_M)
             *_soft(edge, fp.EDGE_DROP_M*.5, fp.EDGE_DROP_M*1.5))
    score = torch.where(known&(seen >= FOOT_CELLS*FOOT_CELLS-1), score, torch.zeros_like(score))
    body = BODY_CELLS*BODY_CELLS;bseen = _box(w, BODY_CELLS)
    # the body judges the median-filtered heights (sensor outliers), with pits a stride wide closed (2026-10-28: a 0.1 m crack blocked the
    # whole way); the feet keep the raw heights above, where an outlier only lowers a score and a real one-cell crack stays visible
    hb = _close(median_seen(h, known), known, STRIDE_GAP_CELLS)
    bslope, bresid, _ = plane_fit(hb, w, BODY_CELLS, res)
    # a least-squares plane reads a step as a slope (a 0.39 m box edge fits a ~30 deg plane, and rise - slope share left 0.04 m, so the
    # route went over stage-7 boxes, 2026-10-28); a slope leaves no residual, a step of height H across the window a residual std of H / 4
    step = torch.maximum((_spread(hb, known, BODY_CELLS)-torch.tan(torch.deg2rad(bslope.clamp(max=80.)))*BODY_CELLS*res).clamp_min(0.),
                         STEP_RESIDUAL_GAIN*bresid)
    good = _box((score >= fp.SCORE_MIN).to(h.dtype), BODY_CELLS);share = good/bseen.clamp_min(1.)
    judged = bseen >= KNOWN_SHARE*body
    blocked = (step > fp.STEP_CLIMB_MAX_M)|((bslope > fp.SLOPE_BODY_MAX_DEG)&(bseen >= 3))|(judged&(share < fp.STEPPABLE_FLOOR))
    cost = (1.+fp.CLIMB_COST_PER_M*step+fp.SLOPE_COST*((bslope-fp.SLOPE_FREE_DEG).clamp_min(0.)/20.)**2
            +fp.SHARE_COST*(1.-share)**2*judged)
    if visits is not None:
        blocked = blocked&~(visits > 0);cost = cost+VISIT_COST*visits.clamp(max=VISIT_CAP)
    free = judged&~blocked
    unknown = ((cost*free).sum((1, 2))/free.sum((1, 2)).clamp_min(1)*UNKNOWN_FACTOR).clamp_min(UNKNOWN_MIN_COST)
    unknown = torch.where(free.any(2).any(1), unknown, torch.full_like(unknown, UNKNOWN_MIN_COST))
    cost = torch.where(judged, cost, torch.maximum(cost, unknown[:, None, None]))
    if outside is not None:cost = torch.where(outside, cost*GEOFENCE_COST, cost)
    return score, cost, blocked, unknown


def coarsen(cost, blocked, factor):
    """The route grid: mean cost and any-blocked over factor x factor map cells."""
    return F.avg_pool2d(cost[:, None], factor)[:, 0], F.max_pool2d(blocked[:, None].to(cost.dtype), factor)[:, 0] > 0


def cost_to_go(cost, blocked, goal_ij, cell, iters=RELAX_ITERS, robot_ij=None, unknown=None):
    """Route cost [B, n, n] from every cell to the goal (goal_ij [B, 2] float cell coordinates on this grid, may lie outside it): 8-connected,
    an edge costs its length times the mean cost of its two cells, blocked cells are infinite. The robot's own cell is never blocked."""
    B, n, _ = cost.shape;dev = cost.device
    if robot_ij is not None:
        r = robot_ij.round().long().clamp(0, n-1);k = torch.arange(n, device=dev)
        near = ((k[None, :, None]-r[:, 0, None, None]).abs() <= ROBOT_FREE_CELLS)&((k[None, None, :]-r[:, 1, None, None]).abs() <= ROBOT_FREE_CELLS)
        blocked = blocked&~near
    k = torch.arange(n, device=dev, dtype=cost.dtype);gx, gy = torch.meshgrid(k, k, indexing='ij')
    inside = ((goal_ij >= 0)&(goal_ij <= n-1)).all(-1)
    gi = goal_ij.round().long().clamp(0, n-1)
    field = torch.full_like(cost, float('inf'))
    # goal outside the window: every edge cell starts at its straight distance to the goal at the unseen cost
    edge = (gx == 0)|(gx == n-1)|(gy == 0)|(gy == n-1)
    unknown = torch.full((B,), UNKNOWN_MIN_COST, device=dev, dtype=cost.dtype) if unknown is None else unknown
    far = torch.hypot(gx[None]-goal_ij[:, 0, None, None], gy[None]-goal_ij[:, 1, None, None])*cell*unknown[:, None, None]
    field = torch.where(~inside[:, None, None]&edge[None], far, field)
    goal_cell = (gx[None] == gi[:, 0, None, None])&(gy[None] == gi[:, 1, None, None])
    field = torch.where(inside[:, None, None]&goal_cell, torch.zeros_like(field), field)
    field = torch.where(blocked&~(inside[:, None, None]&goal_cell), torch.full_like(field, float('inf')), field)
    pad_c = F.pad(cost, (1, 1, 1, 1), value=_BIG)
    steps = [(dx, dy, math.hypot(dx, dy)*cell*.5*(cost+pad_c[:, 1+dx:1+dx+n, 1+dy:1+dy+n])) for dx, dy in _MOVES]
    for _ in range(iters):
        pad_f = F.pad(field, (1, 1, 1, 1), value=float('inf'))
        best = field
        for dx, dy, edge_cost in steps:best = torch.minimum(best, pad_f[:, 1+dx:1+dx+n, 1+dy:1+dy+n]+edge_cost)
        field = torch.where(blocked, field, best)
    return field


def route(field, start_ij, steps):
    """Steepest descent of the cost-to-go from start_ij [B, 2] (cell coordinates): [B, steps + 1, 2] cells (stays put at a minimum)."""
    B, n, _ = field.shape;dev = field.device;b = torch.arange(B, device=dev)
    p = start_ij.round().long().clamp(0, n-1);out = [p]
    moves = torch.tensor(_MOVES, device=dev)
    pad = F.pad(field, (1, 1, 1, 1), value=float('inf'))
    for _ in range(steps):
        q = p[:, None, :]+moves[None]
        v = pad[b[:, None], q[..., 0]+1, q[..., 1]+1]
        v = v+torch.hypot(moves[:, 0].float(), moves[:, 1].float())[None]*1e-4  # ties: prefer straight moves
        j = v.argmin(1);better = v[b, j] < field[b, p[:, 0], p[:, 1]]
        p = torch.where(better[:, None], q[b, j].clamp(0, n-1), p);out.append(p)
    return torch.stack(out, 1)


def along(points, distances):
    """Points [B, K, 2] (a polyline per env) at the given arc lengths [D] (the end point beyond its length): [B, D, 2]."""
    seg = torch.linalg.vector_norm(points[:, 1:]-points[:, :-1], dim=-1)
    s = torch.cat((torch.zeros_like(seg[:, :1]), seg.cumsum(1)), 1)
    d = torch.as_tensor(distances, device=points.device, dtype=points.dtype)
    d = (d[None] if d.dim() == 1 else d).expand(len(points), -1)  # [D] for every env or [B, D]
    d = torch.minimum(d, s[:, -1:])
    i = torch.searchsorted(s.contiguous(), d.contiguous()).clamp(1, points.shape[1]-1)
    s0, s1 = s.gather(1, i-1), s.gather(1, i);t = ((d-s0)/(s1-s0).clamp_min(1e-9)).clamp(0., 1.)[..., None]
    p0 = points.gather(1, (i-1)[..., None].expand(-1, -1, 2));p1 = points.gather(1, i[..., None].expand(-1, -1, 2))
    return p0+(p1-p0)*t


def footholds(h, known, score, origin, res, body_xy, heading, foot_xyz):
    """Per foot the best seen steppable cell within REACH_M of its nominal place under the body at body_xy [B, 2] with heading [B] (rad):
    value = score - 0.5 distance / REACH_M - 0.5 |height change beyond the ground's own| / STEP_UP_MAX_M (foothold_plan.plan_footholds).
    foot_xyz [B, 4, 3]: the feet now. Returns target xyz [B, 4, 3] (the nominal place on the ground when none qualifies) and feasible [B, 4]."""
    B, n, _ = h.shape;dev = h.device;b = torch.arange(B, device=dev)
    nominal_body = torch.as_tensor(fp.NOMINAL_FEET, device=dev, dtype=h.dtype)
    c, s = torch.cos(heading), torch.sin(heading)
    nominal = body_xy[:, None]+torch.stack((c[:, None]*nominal_body[None, :, 0]-s[:, None]*nominal_body[None, :, 1],
                                             s[:, None]*nominal_body[None, :, 0]+c[:, None]*nominal_body[None, :, 1]), -1)
    r = int(round(fp.REACH_M/res))
    offs = torch.tensor([(i, j) for i in range(-r, r+1) for j in range(-r, r+1) if i*i+j*j <= r*r], device=dev)
    def cell(xy):return torch.round((xy-origin[:, None])/res).long()
    def at(grid, ij):
        ok = ((ij >= 0)&(ij < n)).all(-1);ij = ij.clamp(0, n-1)
        return grid[b.view(-1, *([1]*(ij.dim()-2))), ij[..., 0], ij[..., 1]], ok
    nij = cell(nominal);cand = nij[:, :, None, :]+offs[None, None]          # [B, 4, C, 2]
    sc, ok = at(score, cand);z, _ = at(h, cand);seen, _ = at(known, cand)
    xy = origin[:, None, None]+cand.to(h.dtype)*res
    # height change beyond the ground's own: plan_footholds measures z - z_last - (ground(nominal) - ground(last)); a foot stands on its
    # ground, so that is z - ground(nominal) (the foot's own height only where the nominal place is unseen)
    zn, okn = at(h, nij);kn, _ = at(known, nij)
    dz = (z-torch.where(kn&okn, zn, foot_xyz[..., 2])[..., None]).abs()
    value = sc-.5*torch.linalg.vector_norm(xy-nominal[:, :, None], dim=-1)/fp.REACH_M-.5*dz/fp.STEP_UP_MAX_M
    valid = ok&seen&(sc >= fp.SCORE_MIN)&(dz <= fp.STEP_UP_MAX_M)
    value = torch.where(valid, value, torch.full_like(value, -float('inf')))
    j = value.argmax(-1);feasible = valid.any(-1)
    pick = lambda t:t.gather(2, j[..., None, None].expand(-1, -1, 1, t.shape[-1]))[:, :, 0] if t.dim() == 4 else t.gather(2, j[..., None])[..., 0]
    best_xy, best_z = pick(xy), pick(z)
    ground = torch.where(kn&okn, zn, foot_xyz[..., 2])
    target = torch.where(feasible[..., None], torch.cat((best_xy, best_z[..., None]), -1), torch.cat((nominal, ground[..., None]), -1))
    return target, feasible


def plan(onboard, base_xy, foot_xyz, goal_xy, env_ids=None, fence_lo=None, fence_hi=None, path_steps=0, trail=None, ahead=None, mark_trail=True,
         yaw=None):
    """One replan for envs env_ids (default all): base_xy [B, 2], foot_xyz [B, 4, 3], goal_xy [B, 2] in the world; fence_lo/hi [B, 2] the
    operating area (optional). Returns dict(waypoints [B, len(WAYPOINTS_M), 2], footholds [B, 4, 3], feasible [B, 4], heading [B],
    blocked_ahead [B] (the route does not move: the robot is boxed in by what it has seen), known_share [B], path [B, K, 2] (the descended
    route; at least path_steps route cells long, for pictures)). trail: a TrailMap, marked here at base_xy before planning. ahead [B]: how far
    along the route the body the footholds belong to stands (default STRIDE_AHEAD_M). yaw [B]: the body yaw now; the footholds then use it
    turned toward the route heading by at most MAX_TURN_RAD (foot_heading), else the route heading."""
    if trail is not None and mark_trail:trail.mark(base_xy, env_ids)  # the env marks by distance walked instead (mark_trail=False)
    h, known, origin, *visits = window(onboard, base_xy, env_ids, trail=trail)
    res = onboard.resolution;B, n, _ = h.shape
    outside = None
    if fence_lo is not None:
        k = torch.arange(n, device=h.device, dtype=h.dtype);gx, gy = torch.meshgrid(k, k, indexing='ij')
        x = origin[:, 0, None, None]+gx[None]*res;y = origin[:, 1, None, None]+gy[None]*res
        outside = (x < fence_lo[:, 0, None, None])|(x > fence_hi[:, 0, None, None])|(y < fence_lo[:, 1, None, None])|(y > fence_hi[:, 1, None, None])
    score, cost, blocked, unknown = analyse(h, known, res, outside, visits[0] if visits else None)
    f = int(round(ROUTE_CELL_M/res));rc, rb = coarsen(cost, blocked, f);m = rc.shape[1]
    corner = origin-res/2  # world xy of the window's lower corner; route cell (i, j) centre = corner + (i + 0.5) * ROUTE_CELL_M
    to_route = lambda xy:(xy-corner)/ROUTE_CELL_M-.5
    start = to_route(base_xy)
    field = cost_to_go(rc, rb, to_route(goal_xy), ROUTE_CELL_M, robot_ij=start, unknown=unknown)
    cells = route(field, start, max(int(math.ceil(max(WAYPOINTS_M)/ROUTE_CELL_M))+2, path_steps))
    path = corner[:, None]+(cells.to(h.dtype)+.5)*ROUTE_CELL_M
    path = path+(base_xy-path[:, 0])[:, None]  # the robot stands anywhere in its route cell: shift the route to start at the robot
    waypoints = along(path, WAYPOINTS_M)
    a = torch.full((B,), STRIDE_AHEAD_M, device=h.device, dtype=h.dtype) if ahead is None else ahead
    ahead = along(path, torch.stack((a, torch.full_like(a, .5)), -1))
    d = ahead[:, 1]-base_xy;heading = torch.atan2(d[:, 1], d[:, 0])
    moved = torch.linalg.vector_norm(path[:, -1]-base_xy, dim=-1) > ROUTE_CELL_M
    foot_heading = heading if yaw is None else yaw+(torch.remainder(heading-yaw+math.pi, 2*math.pi)-math.pi).clamp(-MAX_TURN_RAD, MAX_TURN_RAD)
    target, feasible = footholds(h, known, score, origin, res, ahead[:, 0], foot_heading, foot_xyz)
    return dict(waypoints=waypoints, footholds=target, feasible=feasible, heading=heading, foot_heading=foot_heading, blocked_ahead=~moved,
                known_share=known.float().mean((1, 2)), path=path)
