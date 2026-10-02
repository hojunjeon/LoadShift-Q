"""Rough training batches share a bounded tile grid; single-world evidence keeps its own tile."""
import runpy
from pathlib import Path
import torch

WORKFLOW = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/delivery_workflow.py"))


def test_tile_grid_is_one_per_world_until_the_cap():
    grid = WORKFLOW["rough_tile_grid"]
    assert grid(1) == (1, 1) and grid(8) == (3, 3) and grid(100) == (10, 10) and grid(529) == (23, 23)
    assert grid(8192) == (23, 23)


def test_worlds_spread_evenly_over_every_tile():
    index = WORKFLOW["rough_tile_index"](8192, 529)
    counts = torch.bincount(index, minlength=529)
    assert index.shape == (8192,) and int(index.min()) == 0 and int(index.max()) == 528
    assert set(counts.tolist()) == {15, 16} and int(counts.sum()) == 8192
    assert WORKFLOW["rough_tile_index"](1, 1).tolist() == [0]
    assert WORKFLOW["rough_tile_index"](8, 9).tolist() == list(range(8))
