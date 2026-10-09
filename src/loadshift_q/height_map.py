"""Elevation grid of a terrain mesh and its bilinear lookup: the terrain the perceptive policy sees (2026-10-09).

The policy gets a height scan of the ground around its base, not the mesh. The grid is a 2.5D top surface: one z per node of a
regular xy lattice, found by casting a vertical ray down onto the mesh with Warp on the env device (training: the GPU, exams
and the CPU preview: that device). The Warp mesh is released as soon as the grid exists; only the [nx, ny] float32 tensor stays,
about 68 MB (4123 x 4123 nodes) for a 23x23 batch of 8 m tiles at 9 m pitch (0.05 m nodes). Overhangs are not represented: a ray reports the highest
surface at its xy, the same z as terrain_lookup.surface_heights, except exactly on vertical faces (a node on a rock wall).
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
import warp as wp

MAX_CELLS = 1 << 27  # 512 MB of float32: a lattice this large is a mistaken resolution or a mesh from another scale


@dataclass(frozen=True, eq=False)
class HeightGrid:
    """heights[i, j] is the top-surface z [m] at world xy = origin + resolution * (i, j); a node with no mesh below it holds the mesh minimum z."""
    heights: torch.Tensor
    origin: tuple
    resolution: float

    @property
    def nbytes(self):
        return self.heights.numel()*self.heights.element_size()


@wp.kernel(enable_backward=False)
def _cast_down(mesh: wp.uint64, x0: float, y0: float, step: float, ny: int, top: float, reach: float, floor: float, heights: wp.array(dtype=wp.float32)):
    tid = wp.tid()
    i = tid//ny
    j = tid-i*ny
    start = wp.vec3(x0+float(i)*step, y0+float(j)*step, top)
    hit = wp.mesh_query_ray(mesh, start, wp.vec3(0.0, 0.0, -1.0), reach)
    if hit.result:
        heights[tid] = top-hit.t
    else:
        heights[tid] = floor


def build_height_grid(vertices, faces, resolution=.05, device="cuda:0"):
    """Top-surface elevation grid over the mesh xy bounding box plus one cell of margin, cast on `device` ("cpu" works for tests).

    vertices [V, 3] and faces [F, 3] are the arrays the physics mesh was read from. A ray that misses (outside the mesh footprint, the
    gaps between tiles) gets the mesh minimum z, so the lattice edge reads as a drop, never as ground."""
    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces = np.asarray(faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():raise ValueError("vertices must be a finite, non-empty Nx3 array")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in "iu":raise ValueError("faces must be a non-empty Mx3 integer array")
    if faces.min() < 0 or faces.max() >= len(vertices):raise ValueError("faces reference vertices that do not exist")
    if not (isinstance(resolution, (int, float)) and 0. < resolution <= 1.):raise ValueError("resolution must be 0..1 m")
    low, high = vertices.min(0).astype(np.float64), vertices.max(0).astype(np.float64)
    nx, ny = (int(math.ceil((high[axis]-low[axis])/resolution))+3 for axis in (0, 1))  # one cell of margin on every side
    if nx*ny > MAX_CELLS:raise ValueError(f"A {nx}x{ny} height grid is over {MAX_CELLS} cells: check the resolution and the mesh scale")
    origin = (float(low[0]-resolution), float(low[1]-resolution))
    heights = torch.empty(nx*ny, dtype=torch.float32, device=device)
    wp.init()  # idempotent; device_from_torch does not start Warp itself
    target = wp.device_from_torch(heights.device)
    mesh = wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=target), indices=wp.array(faces.astype(np.int32).reshape(-1), dtype=wp.int32, device=target))
    wp.launch(_cast_down, dim=nx*ny, inputs=[mesh.id, origin[0], origin[1], float(resolution), ny, float(high[2])+1., float(high[2]-low[2])+2., float(low[2]), wp.from_torch(heights)], device=target)
    wp.synchronize_device(target)
    del mesh  # the BVH is only needed to cast the rays
    return HeightGrid(heights.view(nx, ny), origin, float(resolution))


def sample_heights(grid, xy):
    """Surface height [m] at world xy [..., 2] by bilinear interpolation; outside the lattice the nearest edge value, a non-finite xy NaN.

    grid None (a flat plane: no terrain generator) is the ground at z = 0. A NaN point is never turned into an index."""
    if grid is None:return torch.zeros(xy.shape[:-1], dtype=xy.dtype, device=xy.device)
    h = grid.heights
    nx, ny = h.shape
    valid = torch.isfinite(xy).all(-1)
    safe = torch.where(valid[..., None], xy, torch.zeros_like(xy))
    u = ((safe[..., 0]-grid.origin[0])/grid.resolution).clamp(0., nx-1.)
    v = ((safe[..., 1]-grid.origin[1])/grid.resolution).clamp(0., ny-1.)
    i = u.floor().clamp(max=nx-2.)
    j = v.floor().clamp(max=ny-2.)
    fu, fv = (u-i).to(h.dtype), (v-j).to(h.dtype)
    cell = (i.long()*ny+j.long()).reshape(-1)
    flat = h.reshape(-1)
    low, high = flat[cell].view_as(fu), flat[cell+ny].view_as(fu)  # nodes (i, j) and (i+1, j)
    low_next, high_next = flat[cell+1].view_as(fu), flat[cell+ny+1].view_as(fu)  # (i, j+1) and (i+1, j+1)
    height = (low*(1.-fu)+high*fu)*(1.-fv)+(low_next*(1.-fu)+high_next*fu)*fv
    return torch.where(valid, height, torch.full_like(height, float("nan")))
