"""A rough batch's tiles are a fixed function of its seed, whether worker processes built them ahead or the generator built them inline."""
import runpy
from pathlib import Path

import numpy as np
import pytest

WORKFLOW = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/delivery_workflow.py"))
ROUTE = (2, -2.2, 7.3, (7.2, 7.2))  # stage, heading, distance, start


def generator(seed, rows=2, cols=2):
    """Isaac Lab's own TerrainGenerator over the real mixed_terrain callback, after the env's numpy re-seed."""
    from isaaclab import terrains as t
    from isaaclab.utils import configclass
    from loadshift_q.mixed_terrain import mixed_terrain
    stage, heading, distance, start = ROUTE

    @configclass
    class MixedCfg(t.SubTerrainBaseCfg):
        function = mixed_terrain
        stage: int = 2
        heading: float = 0.
        distance: float = 2.
        start_xy: tuple = (4., 4.)

    sub = MixedCfg(stage=stage, heading=heading, distance=distance, start_xy=start);sub.size = (8., 8.)
    np.random.seed(seed)  # what configure_seed(cfg.seed) does before the scene builds its terrain
    cfg = t.TerrainGeneratorCfg(seed=seed, size=(8., 8.), num_rows=rows, num_cols=cols, use_cache=False, curriculum=False,
        horizontal_scale=.1, vertical_scale=.002, sub_terrains={"mixed": sub}, difficulty_range=(0., 0.), color_scheme="none")
    return t.TerrainGenerator(cfg)


def same(a, b):
    return (np.array_equal(a.terrain_mesh.vertices, b.terrain_mesh.vertices) and np.array_equal(a.terrain_mesh.faces, b.terrain_mesh.faces)
        and np.array_equal(a.terrain_origins, b.terrain_origins))


@pytest.fixture
def pool(monkeypatch):
    from loadshift_q.mixed_terrain import clear_prefetch
    monkeypatch.setitem(WORKFLOW, "TILE_WORKERS", 2)
    monkeypatch.setitem(WORKFLOW, "_tile_pool", None)
    yield
    clear_prefetch()
    if WORKFLOW["_tile_pool"] is not None:WORKFLOW["_tile_pool"].shutdown(cancel_futures=True)


def test_worker_built_and_inline_built_batches_are_byte_identical(pool):
    from loadshift_q.mixed_terrain import batch_tile_seeds, prefetch_stats, prefetch_tiles
    stage, heading, distance, start = ROUTE
    assert WORKFLOW["prefetch_batch_tiles"](stage, 4, heading, distance, start, 41) == 4
    ahead = generator(41)
    assert prefetch_stats() == {"queued": 4, "hits": 4, "misses": 0, "worker_errors": 0}
    prefetch_tiles(None, stage, batch_tile_seeds(41, 4), heading, distance, start)  # no pool: the same seeds, built by the generator itself
    inline = generator(41)
    assert prefetch_stats()["misses"] == 4 and same(ahead, inline)
    WORKFLOW["prefetch_batch_tiles"](stage, 4, heading, distance, start, 42)
    assert not same(generator(42), inline)  # another batch seed, other tiles


def test_a_failed_worker_falls_back_to_the_same_tile():
    from concurrent.futures import Future
    from loadshift_q import mixed_terrain as m
    stage, heading, distance, start = ROUTE

    class Broken:
        def submit(self, *args):
            future = Future();future.set_exception(RuntimeError("worker died"));return future

    m.prefetch_tiles(Broken(), stage, m.batch_tile_seeds(9, 4), heading, distance, start)
    fallen_back = generator(9)
    assert m.prefetch_stats()["worker_errors"] == 4
    m.prefetch_tiles(None, stage, m.batch_tile_seeds(9, 4), heading, distance, start)
    assert same(fallen_back, generator(9))
    m.clear_prefetch()


def test_single_world_evidence_keeps_the_generators_global_seed_stream(monkeypatch):
    from loadshift_q import mixed_terrain as m
    stage, heading, distance, start = ROUTE
    m.prefetch_tiles(None, stage, m.batch_tile_seeds(3, 4), heading, distance, start)
    m.clear_prefetch()  # what make_cfg does for a single world: a stale batch registration is never consumed by evidence
    seen = [];real = m.build_scene
    monkeypatch.setattr(m, "build_scene", lambda stage, seed, *rest:seen.append(seed) or real(stage, seed, *rest))
    generator(77, rows=1, cols=1)
    np.random.seed(77)
    assert seen == [int(np.random.randint(0, 2**31-1))]  # the first global draw after the env's re-seed, exactly as before
