"""The elevation grid of a terrain mesh and its bilinear lookup, on Warp's CPU device (no CUDA, no simulator).

The reference is terrain_lookup.surface_heights, the max z of the triangles at a point, which the goal ground is measured with."""
import gc
import weakref
import numpy as np
import pytest
import torch
import trimesh
import loadshift_q.height_map as height_map
from loadshift_q.height_map import HeightGrid, build_height_grid, sample_heights
from loadshift_q.terrain_lookup import surface_heights

QUAD = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)


def quad(heights, size=2.):
    """A square [0, size]^2 whose corner heights are given in the order (0,0), (size,0), (size,size), (0,size)."""
    corners = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    return np.column_stack([corners, np.asarray(heights, dtype=np.float32)]), QUAD


def nodes(grid):
    """World xy of every node, [nx, ny, 2] float64."""
    nx, ny = grid.heights.shape
    x = grid.origin[0]+np.arange(nx)*grid.resolution
    y = grid.origin[1]+np.arange(ny)*grid.resolution
    return np.stack(np.meshgrid(x, y, indexing="ij"), -1)


def test_a_flat_plane_is_flat_and_the_grid_has_one_cell_of_margin():
    vertices, faces = quad([.3]*4)
    grid = build_height_grid(vertices, faces, device="cpu")
    assert isinstance(grid, HeightGrid) and grid.heights.dtype == torch.float32 and grid.heights.device.type == "cpu"
    assert grid.heights.shape == (43, 43) and grid.resolution == .05  # 2 m / .05 m = 40 cells, +2 margin cells, +1 node
    assert grid.origin == pytest.approx((-.05, -.05))
    assert torch.allclose(grid.heights, torch.full((43, 43), .3), atol=1.e-6)  # the margin ring has no mesh below it: the mesh minimum, here the same z
    assert grid.nbytes == 43*43*4
    with pytest.raises(Exception):grid.origin = (0., 0.)  # an immutable record


def test_a_slope_is_reproduced_by_the_bilinear_lookup_and_the_nodes_match_the_reference():
    vertices, faces = quad([0., .4, .6, .2], size=4.)  # z = .1 x + .05 y
    grid = build_height_grid(vertices, faces, device="cpu")
    xy = nodes(grid)
    inside = (xy[..., 0] >= 0) & (xy[..., 0] <= 4.) & (xy[..., 1] >= 0) & (xy[..., 1] <= 4.)
    reference = surface_heights(vertices, faces, xy[inside], tile_size=(4., 4.))
    assert np.abs(grid.heights.numpy()[inside]-reference).max() < 1.e-4
    points = np.random.default_rng(0).uniform(0., 4., (500, 2))
    got = sample_heights(grid, torch.from_numpy(points).float()).numpy()
    assert np.abs(got-(.1*points[:, 0]+.05*points[:, 1])).max() < 1.e-5  # a plane is interpolated exactly, between nodes too
    # Between four nodes it is the weighted mean, not a nearest value: the midpoint of two nodes is their average.
    two = torch.tensor([[1.0, 1.0], [1.05, 1.0], [1.025, 1.0]])
    low, high, middle = sample_heights(grid, two).tolist()
    assert middle == pytest.approx((low+high)/2, abs=1.e-6)


def test_a_box_on_a_plane_has_its_top_where_it_stands_and_the_plane_elsewhere():
    ground = trimesh.Trimesh(vertices=[[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]], faces=QUAD, process=False)
    box = trimesh.creation.box(extents=(1., 1., .5), transform=trimesh.transformations.translation_matrix((1.5, 1.5, .25)))
    mesh = trimesh.util.concatenate([ground, box])
    vertices, faces = np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32)
    grid = build_height_grid(vertices, faces, device="cpu")
    xy = nodes(grid)
    heights = grid.heights.numpy()
    wall = (np.minimum(np.abs(xy[..., 0]-1.), np.abs(xy[..., 0]-2.)) < 1.e-3) | (np.minimum(np.abs(xy[..., 1]-1.), np.abs(xy[..., 1]-2.)) < 1.e-3)
    on_box = (xy[..., 0] > 1.) & (xy[..., 0] < 2.) & (xy[..., 1] > 1.) & (xy[..., 1] < 2.)
    inside = (xy[..., 0] >= 0) & (xy[..., 0] <= 4.) & (xy[..., 1] >= 0) & (xy[..., 1] <= 4.)
    assert on_box.sum() > 300 and np.abs(heights[on_box & ~wall]-.5).max() < 1.e-5
    assert np.abs(heights[inside & ~on_box & ~wall]).max() < 1.e-5
    reference = surface_heights(vertices, faces, xy[inside & ~wall], tile_size=(4., 4.))  # the whole mesh away from the vertical faces
    assert np.abs(heights[inside & ~wall]-reference).max() < 1.e-4
    assert sample_heights(grid, torch.tensor([[1.5, 1.5], [.5, .5]])).tolist() == pytest.approx([.5, 0.], abs=1.e-5)


def test_a_real_stage_4_tile_matches_the_reference_away_from_vertical_faces():
    from loadshift_q.mixed_terrain import build_scene
    meshes, _, _ = build_scene(4, 12345, .7, 6.5, (8., 8.), (1.5, 1.5))
    mesh = trimesh.util.concatenate(meshes)
    vertices, faces = np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32)
    grid = build_height_grid(vertices, faces, device="cpu")
    assert grid.heights.shape == (163, 163)  # 8 m tile
    xy = nodes(grid)
    inside = (xy[..., 0] >= 0) & (xy[..., 0] <= 8.) & (xy[..., 1] >= 0) & (xy[..., 1] <= 8.)
    points = xy[inside]
    reference = surface_heights(vertices, faces, points, tile_size=(8., 8.))
    error = np.abs(grid.heights.numpy()[inside]-reference)
    # A node is on a vertical face when the reference jumps within a millimetre of it; there the ray may take either side.
    jump = np.zeros(len(points))
    for step in ((1.e-3, 0.), (-1.e-3, 0.), (0., 1.e-3), (0., -1.e-3)):
        near = surface_heights(vertices, faces, np.clip(points+np.array(step), 0., 8.), tile_size=(8., 8.))
        jump = np.maximum(jump, np.abs(near-reference))
    away = jump < 1.e-3
    assert away.sum() > .9*len(points) and error[away].max() < 1.e-4
    assert error.max() < 1.e-4  # in fact every node, walls included, on this tile


def test_triangle_winding_does_not_change_the_surface():
    vertices, faces = quad([0., .4, .6, .2], size=2.)
    a = build_height_grid(vertices, faces, device="cpu").heights
    b = build_height_grid(vertices, faces[:, ::-1].copy(), device="cpu").heights
    assert torch.allclose(a, b, atol=1.e-5)


def test_outside_the_lattice_the_edge_value_holds_none_is_flat_ground_and_nan_is_never_an_index():
    vertices, faces = quad([0., .4, .6, .2], size=4.)
    grid = build_height_grid(vertices, faces, device="cpu")
    far = torch.tensor([[-50., -50.], [50., 50.], [-50., 2.], [2., 50.]])
    low_corner, high_corner = sample_heights(grid, torch.tensor([[-.05, -.05], [4.05, 4.05]])).tolist()
    edge = sample_heights(grid, far)
    assert edge[0].item() == pytest.approx(low_corner) and edge[1].item() == pytest.approx(high_corner)  # clamped to the nearest edge node
    assert torch.isfinite(edge).all()
    bad = sample_heights(grid, torch.tensor([[float("nan"), 1.], [1., float("inf")], [1., 1.]]))
    assert torch.isnan(bad[:2]).all() and torch.isfinite(bad[2])
    xy = torch.zeros(3, 5, 2, dtype=torch.float64)
    assert sample_heights(None, xy).shape == (3, 5) and sample_heights(None, xy).dtype == torch.float64 and not sample_heights(None, xy).any()
    assert sample_heights(grid, torch.rand(2, 3, 5, 2)*4).shape == (2, 3, 5)


def test_a_bad_mesh_or_resolution_is_refused(monkeypatch):
    vertices, faces = quad([0.]*4)
    for bad_vertices in (np.zeros((0, 3)), np.array([[0., 0., float("nan")]]*4), np.zeros((4, 2))):
        with pytest.raises(ValueError):build_height_grid(bad_vertices, faces, device="cpu")
    for bad_faces in (np.zeros((0, 3), dtype=np.int32), np.array([[0, 1, 9]], dtype=np.int32), np.array([[0, 1, 2]], dtype=np.float32), np.array([[-1, 1, 2]])):
        with pytest.raises(ValueError):build_height_grid(vertices, bad_faces, device="cpu")
    for bad_resolution in (0., -.05, 2., float("nan")):
        with pytest.raises(ValueError):build_height_grid(vertices, faces, resolution=bad_resolution, device="cpu")
    monkeypatch.setattr(height_map, "MAX_CELLS", 1000)
    with pytest.raises(ValueError, match="cells"):build_height_grid(vertices, faces, device="cpu")  # 43 x 43 > 1000


def test_the_batch_lattice_is_about_65_mib_for_a_23x23_batch_of_tiles():
    # No mesh is built: the node count is the arithmetic the build uses (tile 8 m, pitch 9 m -> 206 m, one cell of margin on each side).
    nodes_per_axis = int(np.ceil(((23-1)*9+8)/.05))+3
    assert nodes_per_axis == 4123 and nodes_per_axis**2*4/2**20 == pytest.approx(64.9, abs=.1)
    assert nodes_per_axis**2 < height_map.MAX_CELLS


def test_the_warp_mesh_is_released_when_the_grid_is_built(monkeypatch):
    # Only the grid stays in memory: nothing keeps the Warp mesh (its BVH and vertex copies) alive after the build returns.
    alive = []
    class Tracked(height_map.wp.Mesh):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs);alive.append(weakref.ref(self))
    monkeypatch.setattr(height_map.wp, "Mesh", Tracked)
    vertices, faces = quad([0., .4, .6, .2], size=4.)
    grid = build_height_grid(vertices, faces, device="cpu")
    gc.collect()
    assert len(alive) == 1 and alive[0]() is None and grid.heights.shape == (83, 83)
