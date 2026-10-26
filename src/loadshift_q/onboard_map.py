"""Onboard elevation mapping model: what the robot can know of the terrain from its own sensors (2026-10-23).

User (2026-10-23): the fine and coarse height scans are simulator ground truth; reality has none. Given a destination the robot must fuse its
onboard sensor information. This module models that path the way a real ANYmal does it (Miki et al. 2022, Science Robotics: four Intel
RealSense D435 depth cameras -> a robot-centric 2.5D elevation map at ~20 Hz -> the policy samples the map):

1. Depth rays from four body-mounted cameras (front, back, left, right). Each ray marches over the ground-truth elevation grid and stops
   at the first point below the surface: that point is measured, everything behind it stays unseen (occlusion). Ranges 0.3..4 m.
2. Measurements carry range-dependent depth noise and outliers, and the whole map a per-episode offset (pose/calibration error).
3. A rolling map (MAP_CELLS x MAP_CELLS cells of MAP_RESOLUTION_M) indexed by world cell modulo its size holds the latest height of every
   seen cell and that cell's world key, so the map follows the robot without copying and stale cells read as unknown. The map is the memory.
4. The policy reads the same scan points as the teacher, from the map, with a known/unknown flag per point.

Pure torch on any device: the env calls it on the GPU, the tests on the CPU.
"""
from dataclasses import dataclass
import math
import torch
from loadshift_q.height_map import sample_heights

VERSION = 'onboard-depth4-points-map64-v2'
MAP_CELLS = 64
MAP_RESOLUTION_M = .1
SPLAT_CELLS = 1  # a measured point also fills its neighbours within this many cells (a depth image is dense; the ray grid is not)
SPLAT_SIGMA_M = .03  # extra height uncertainty of a neighbour fill per cell of distance (slopes, edges)
RAY_STEP_M = .08
NEAR_M, FAR_M = .3, 4.
OUTLIER_P = .03
OUTLIER_M = .3
DEPTH_NOISE_BASE_M, DEPTH_NOISE_QUAD = .005, .01   # sigma = base + quad * range^2 (stereo depth error grows with the square of range)
EPISODE_OFFSET_XY_M, EPISODE_OFFSET_Z_M = .05, .03
GOAL_DRIFT_M_PER_SQRT_S = .02                       # localisation drift of the goal estimate (random walk)


@dataclass(frozen=True)
class Camera:
    """A depth camera in the base frame: position [m], yaw and pitch [rad] (pitch < 0 looks down), field of view [rad], ray grid."""
    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    hfov: float = math.radians(87.)
    vfov: float = math.radians(58.)
    cols: int = 32
    rows: int = 20


# ANYmal C: four D435 around the base (Miki 2022). Mount positions are estimates from the base size (about 0.9 x 0.4 m); tilted 30 deg down.
CAMERAS = (Camera(.42, 0., .05, 0., -math.radians(30.)), Camera(-.42, 0., .05, math.pi, -math.radians(30.)),
           Camera(0., .18, .05, math.pi/2, -math.radians(30.)), Camera(0., -.18, .05, -math.pi/2, -math.radians(30.)))


def camera_rays(cameras=CAMERAS, device='cpu'):
    """Ray origins [R, 3] and unit directions [R, 3] in the base frame (x forward, z up) for all cameras."""
    origins, directions = [], []
    for cam in cameras:
        h = torch.linspace(-cam.hfov/2, cam.hfov/2, cam.cols, device=device)
        v = torch.linspace(-cam.vfov/2, cam.vfov/2, cam.rows, device=device)
        vv, hh = torch.meshgrid(v, h, indexing='ij')
        pitch, yaw = cam.pitch+vv, cam.yaw+hh
        d = torch.stack((torch.cos(pitch)*torch.cos(yaw), torch.cos(pitch)*torch.sin(yaw), torch.sin(pitch)), -1).reshape(-1, 3)
        directions.append(d)
        origins.append(torch.tensor([cam.x, cam.y, cam.z], device=device).expand(len(d), 3))
    return torch.cat(origins), torch.cat(directions)


def yaw_rotate(xy, cos, sin):
    """Rotate base-frame xy [E, R, 2] by the base yaw (cos, sin [E, 1])."""
    return torch.stack((cos*xy[..., 0]-sin*xy[..., 1], sin*xy[..., 0]+cos*xy[..., 1]), -1)


def cast(grid, base_pos, base_yaw_cs, rays, generator=None):
    """Measured terrain points of one sensor sweep.

    base_pos [E, 3]; base_yaw_cs (cos, sin) [E, 1] each; rays = camera_rays(). Rays march RAY_STEP_M from NEAR_M to FAR_M over the
    ground-truth grid; the first sample below the surface is the hit (its xy, the surface z there). Returns world points [E, R, 3] with
    noise and outliers, valid [E, R] (False: no surface within range, a ray into the sky) and the depth noise sigma [E, R]."""
    origins, directions = rays
    cos, sin = base_yaw_cs
    E, R = len(base_pos), len(origins)
    o_xy = yaw_rotate(origins[None, :, :2].expand(E, R, 2), cos, sin)+base_pos[:, None, :2]
    o_z = origins[None, :, 2]+base_pos[:, None, 2]
    d_xy = yaw_rotate(directions[None, :, :2].expand(E, R, 2), cos, sin)
    d_z = directions[None, :, 2].expand(E, R)
    hit = torch.zeros(E, R, dtype=torch.bool, device=base_pos.device)
    hit_xy = torch.zeros(E, R, 2, device=base_pos.device)
    hit_range = torch.zeros(E, R, device=base_pos.device)
    steps = int(math.ceil((FAR_M-NEAR_M)/RAY_STEP_M))+1
    for k in range(steps):
        r = NEAR_M+k*RAY_STEP_M
        xy = o_xy+d_xy*r
        z = o_z+d_z*r
        below = (z <= sample_heights(grid, xy))&~hit
        hit_xy = torch.where(below[..., None], xy, hit_xy)
        hit_range = torch.where(below, torch.full_like(hit_range, r), hit_range)
        hit |= below
    surface = sample_heights(grid, hit_xy)
    sigma = DEPTH_NOISE_BASE_M+DEPTH_NOISE_QUAD*hit_range.square()
    noise = torch.randn(E, R, device=base_pos.device, generator=generator)*sigma
    outlier = torch.rand(E, R, device=base_pos.device, generator=generator) < OUTLIER_P
    noise = noise+outlier*(torch.rand(E, R, device=base_pos.device, generator=generator)*2-1)*OUTLIER_M
    return torch.cat((hit_xy, (surface+noise)[..., None]), -1), hit, sigma.clamp_min(1e-3)


class RollingMap:
    """Per-env rolling elevation map: height [E, N, N] and the world cell key [E, N, N] (-1: never seen) of every slot."""

    def __init__(self, envs, device='cpu', cells=MAP_CELLS, resolution=MAP_RESOLUTION_M):
        self.cells, self.resolution = cells, resolution
        self.height = torch.zeros(envs, cells, cells, device=device)
        self.key = torch.full((envs, cells, cells), -1, dtype=torch.int32, device=device)
        self.weight = torch.zeros(envs, cells, cells, device=device)  # fused inverse variance of every cell (0: nothing yet)
        self.offset = torch.zeros(envs, 3, device=device)  # per-episode map offset (x, y, z)

    def reset(self, ids, generator=None):
        """Forget every cell of envs `ids` and draw their episode offset."""
        if len(ids) == 0:return
        self.key[ids] = -1;self.weight[ids] = 0.
        n = len(ids)
        draw = torch.randn(n, 3, device=self.key.device, generator=generator)
        self.offset[ids] = draw*torch.tensor([EPISODE_OFFSET_XY_M, EPISODE_OFFSET_XY_M, EPISODE_OFFSET_Z_M], device=self.key.device)

    def _slots(self, xy):
        ij = torch.floor(xy/self.resolution).long()
        key = ((ij[..., 0]+(1 << 12))*(1 << 13)+(ij[..., 1]+(1 << 12))).int()  # >= 0 within +-409 m (int32), never the unseen sentinel -1
        slot = torch.remainder(ij, self.cells)
        return key, slot[..., 0]*self.cells+slot[..., 1]

    def update(self, points, valid, sigma=None, env_ids=None, splat=SPLAT_CELLS):
        """Fuse measured world points [E, R, 3] (valid [E, R], depth sigma [E, R]) into the maps of envs env_ids (default all), as an
        elevation mapper does: every cell keeps the inverse-variance weighted mean of all its measurements, so near, repeated views outweigh
        one far, noisy one. Each point also fills its `splat` neighbourhood with SPLAT_SIGMA_M more uncertainty per cell. A slot that held
        another world cell starts over. Works on the maps of env_ids only (memory: len(env_ids) x cells^2)."""
        dev = points.device;n2 = self.cells*self.cells
        ids = torch.arange(len(points), device=dev) if env_ids is None else env_ids
        sigma = torch.full(points.shape[:2], .01, device=dev) if sigma is None else sigma
        p = points+self.offset[ids][:, None, :]
        local = torch.arange(len(ids), device=dev)[:, None]*n2
        height, key_map, weight = self.height[ids].view(-1), self.key[ids].view(-1), self.weight[ids].view(-1)
        acc_w = torch.zeros_like(height);acc_wz = torch.zeros_like(height);new_key = key_map.clone()
        for dx in range(-splat, splat+1):
            for dy in range(-splat, splat+1):
                key, slot = self._slots(p[..., :2]+torch.tensor([dx, dy], device=dev)*self.resolution)
                flat = (local+slot)[valid]
                w = 1./(sigma.square()+(SPLAT_SIGMA_M*math.hypot(dx, dy))**2)[valid]
                acc_w.index_add_(0, flat, w);acc_wz.index_add_(0, flat, w*p[..., 2][valid])
                new_key[flat] = key[valid]
        touched = acc_w > 0
        old_w = torch.where(new_key == key_map, weight, torch.zeros_like(acc_w))
        total = old_w+acc_w
        self.height[ids] = torch.where(touched, (height*old_w+acc_wz)/total.clamp_min(1e-12), height).view(len(ids), self.cells, self.cells)
        self.weight[ids] = torch.where(touched, total, weight).view(len(ids), self.cells, self.cells)
        self.key[ids] = new_key.view(len(ids), self.cells, self.cells)

    def sample(self, xy, env_ids=None):
        """Map height at world xy [E, P, 2] (of envs env_ids, default all) and known [E, P] (False: never seen, or another world cell)."""
        ids = torch.arange(len(xy), device=xy.device) if env_ids is None else env_ids
        key, slot = self._slots(xy)  # read at the true xy: the episode offset written into the map shows as a misplaced map
        flat = ids[:, None]*self.cells*self.cells+slot
        known = self.key.view(-1)[flat] == key
        return self.height.view(-1)[flat], known


LOS_STEPS = 24     # line-of-sight samples between a camera and a queried point
LOS_MARGIN_M = .1  # the last LOS_MARGIN_M before the point is not tested (its own slope must not hide it)
LOS_EPS_M = .02


def _wrap(angle):
    return torch.remainder(angle+math.pi, 2*math.pi)-math.pi


def sense_points(grid, base_pos, base_yaw_cs, query_xy, cameras=CAMERAS, generator=None):
    """What the depth cameras measure of given ground points (the scan points the policy reads), 2026-10-26. For each point the camera
    whose yaw is nearest its bearing looks at it: the point is measured when it lies inside that camera's field of view and range and the
    line of sight to it clears the ground-truth surface (occlusion). This equals sampling a dense depth image at those points, at a cost
    proportional to the queried points instead of the image. Returns world points [E, P, 3] (true xy, surface z + depth noise and
    outliers), visible [E, P] and the depth sigma [E, P]."""
    dev = base_pos.device;E, P = query_xy.shape[:2];cos, sin = base_yaw_cs
    surface = sample_heights(grid, query_xy)
    rel = query_xy-base_pos[:, None, :2]
    lx, ly = cos*rel[..., 0]+sin*rel[..., 1], -sin*rel[..., 0]+cos*rel[..., 1]
    bearing = torch.atan2(ly, lx)
    yaws = torch.tensor([c.yaw for c in cameras], device=dev)
    pick = _wrap(bearing[..., None]-yaws).abs().argmin(-1)
    cam = lambda field:torch.tensor([getattr(c, field) for c in cameras], device=dev)[pick]
    ox, oy = cam('x'), cam('y')
    origin_xy = base_pos[:, None, :2]+torch.stack((cos*ox-sin*oy, sin*ox+cos*oy), -1)
    origin_z = base_pos[:, None, 2]+cam('z')
    flat = torch.linalg.vector_norm(query_xy-origin_xy, dim=-1)
    # A top above the upper edge of the view (a wall higher than the camera) is not seen; its face is, up to that edge: the cell reads
    # the highest face point in view, as a real elevation map would.
    seen_z = torch.minimum(surface, origin_z+flat*torch.tan(cam('pitch')+cam('vfov')/2)-1e-3)
    to = torch.cat((query_xy-origin_xy, (seen_z-origin_z)[..., None]), -1)
    rng = torch.linalg.vector_norm(to, dim=-1)
    world_yaw = torch.atan2(sin, cos)
    azimuth = _wrap(torch.atan2(to[..., 1], to[..., 0])-world_yaw-cam('yaw'))
    elevation = torch.atan2(to[..., 2], flat)-cam('pitch')
    inside = (azimuth.abs() <= cam('hfov')/2)&(elevation.abs() <= cam('vfov')/2)&(rng >= NEAR_M)&(rng <= FAR_M)
    clear = torch.ones_like(inside)
    stop = (1.-LOS_MARGIN_M/rng.clamp_min(LOS_MARGIN_M+1e-3))
    for k in range(1, LOS_STEPS):
        f = stop*k/LOS_STEPS
        s_xy = origin_xy+to[..., :2]*f[..., None];s_z = origin_z+to[..., 2]*f
        clear &= s_z >= sample_heights(grid, s_xy)-LOS_EPS_M
    visible = inside&clear
    sigma = DEPTH_NOISE_BASE_M+DEPTH_NOISE_QUAD*rng.square()
    noise = torch.randn(E, P, device=dev, generator=generator)*sigma
    outlier = torch.rand(E, P, device=dev, generator=generator) < OUTLIER_P
    noise = noise+outlier*(torch.rand(E, P, device=dev, generator=generator)*2-1)*OUTLIER_M
    return torch.cat((query_xy, (seen_z+noise)[..., None]), -1), visible, sigma.clamp_min(1e-3)


def goal_drift_step(drift, dt, generator=None):
    """One step of the 2D random-walk localisation error of the goal estimate [E, 2]."""
    return drift+torch.randn(drift.shape, device=drift.device, generator=generator)*GOAL_DRIFT_M_PER_SQRT_S*math.sqrt(dt)
