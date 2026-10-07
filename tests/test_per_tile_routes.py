"""Training batches: every tile has its own corner route and every world spawns with a random yaw (goals.ROUTE_SAMPLING)."""
import math
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

WORKFLOW = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/delivery_workflow.py"))


@pytest.fixture(autouse=True)
def cleared():
    from loadshift_q.mixed_terrain import clear_prefetch
    clear_prefetch()
    yield
    clear_prefetch()


def per_tile_batch(seed, rows=2, cols=2, stage=2, maximum=8.):
    """make_cfg's training batch terrain: the real landing callback over the real mixed_terrain callback, per-tile routes on."""
    from isaaclab import terrains as t
    from isaaclab.utils import configclass
    from loadshift_q.isolated_terrain import IsolatedTerrainGenerator
    from loadshift_q.mixed_terrain import batch_tile_seeds, mixed_terrain, prefetch_tiles

    @configclass
    class MixedCfg(t.SubTerrainBaseCfg):
        function = mixed_terrain
        stage: int = 1
        heading: float = 0.
        distance: float = 2.
        start_xy: tuple = (4., 4.)
        per_tile_route: bool = False

    @configclass
    class LandingCfg(t.SubTerrainBaseCfg):
        function = WORKFLOW["landing_terrain"]
        route_cfg: t.SubTerrainBaseCfg = None
        landing_distance: float = 2.
        landing_heading: float = 0.

    # The shared route arguments are deliberately wrong for every tile: per-tile mode must ignore them.
    sub = MixedCfg(stage=stage, heading=.3, distance=maximum, start_xy=(.8, .8), per_tile_route=True);sub.size = (8., 8.)
    sub = LandingCfg(route_cfg=sub, landing_distance=6., landing_heading=.3)
    prefetch_tiles(None, stage, batch_tile_seeds(seed, rows*cols), .3, maximum, (.8, .8), True)
    np.random.seed(seed)
    cfg = t.TerrainGeneratorCfg(seed=seed, size=(8., 8.), num_rows=rows, num_cols=cols, use_cache=False, curriculum=False,
        horizontal_scale=.1, vertical_scale=.002, sub_terrains={"mixed": sub}, difficulty_range=(0., 0.), color_scheme="none")
    cfg.class_type = IsolatedTerrainGenerator
    return IsolatedTerrainGenerator(cfg)


def test_every_tile_builds_its_own_route_and_its_landing_pad_sits_on_that_routes_goal():
    from loadshift_q.mixed_terrain import batch_tile_seeds, built_routes, tile_route
    from loadshift_q.terrain_lookup import surface_heights
    seed = 11
    batch = per_tile_batch(seed)
    expected = [tile_route(s, 8.) for s in batch_tile_seeds(seed, 4)]
    built = built_routes()
    assert [b["seed"] for b in built] == batch_tile_seeds(seed, 4)  # row-major generator order = terrain_origins.reshape(-1, 3) order
    for b, r in zip(built, expected):
        assert (b["heading"], b["distance"], b["start_xy"]) == (r["heading"], r["distance"], tuple(map(float, r["start_xy"])))
    assert len({round(r["heading"], 9) for r in expected}) == 4 and all(5. <= r["distance"] <= 8. for r in expected)
    origins = batch.terrain_origins.reshape(-1, 3)
    vertices = np.asarray(batch.terrain_mesh.vertices, dtype=np.float32);faces = np.asarray(batch.terrain_mesh.faces, dtype=np.int32)
    for origin, r in zip(origins, expected):
        goal = origin[:2]+r["distance"]*np.array([math.cos(r["heading"]), math.sin(r["heading"])])
        pad = goal+np.array([[0., 0.], [.3, 0.], [-.3, 0.], [0., .3], [0., -.3]])
        heights = surface_heights(vertices, faces, pad, tile_size=(8., 8.))
        assert np.ptp(heights) < 1e-5  # the level 1x1 m landing pad of this tile's own route
        assert np.ptp(surface_heights(vertices, faces, origin[None, :2]+np.array([[.3, 0.], [-.3, 0.]]), tile_size=(8., 8.))) < .5


def test_shared_route_batches_still_use_the_given_route():
    from loadshift_q.mixed_terrain import batch_tile_seeds, built_routes, prefetch_tiles
    prefetch_tiles(None, 2, batch_tile_seeds(5, 3), -2.2, 7.3, (7.2, 7.2))
    from types import SimpleNamespace
    from loadshift_q.mixed_terrain import mixed_terrain
    cfg = SimpleNamespace(stage=2, heading=-2.2, distance=7.3, start_xy=(7.2, 7.2), size=(8., 8.))
    for _ in range(3):mixed_terrain(0., cfg)
    assert {(b["heading"], b["distance"], b["start_xy"]) for b in built_routes()} == {(-2.2, 7.3, (7.2, 7.2))}


def test_goal_offsets_take_one_heading_per_world():
    from loadshift_q.goals import goal_offsets
    distance = torch.tensor([5., 6., 0.])
    heading = torch.tensor([0., math.pi/2, 1.])
    offsets = goal_offsets(distance, heading)
    assert torch.allclose(offsets, torch.tensor([[5., 0.], [0., 6.], [0., 0.]]), atol=1e-6)
    assert torch.allclose(goal_offsets(distance, .5), goal_offsets(distance, torch.full((3,), .5)))


def test_full_mission_distance_can_differ_per_world():
    from loadshift_q.learning_strategy import sample_distances
    ids = torch.arange(4000)
    full = torch.linspace(5., 8., 4000)
    distance, kind, _ = sample_distances(ids, full, enabled=True, gui_env=3)
    assert torch.equal(distance[kind == 1], full[kind == 1]) and distance[3] == full[3] and kind[3] == 1
    assert (distance[kind == 0] == 0).all() and (kind == 2).any()
    exam, exam_kind, _ = sample_distances(torch.arange(2), torch.tensor([5.5, 7.]), evaluation=True)
    assert exam.tolist() == [5.5, 7.] and exam_kind.tolist() == [1, 1]
