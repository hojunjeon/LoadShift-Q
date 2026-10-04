"""Use the actual CPU generator and collision lookup to prove the training/exam boundary repair."""
import numpy as np
import pytest
from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg, SubTerrainBaseCfg
from loadshift_q.isolated_terrain import IsolatedTerrainGenerator
from loadshift_q.mixed_terrain import build_scene
from loadshift_q.terrain_lookup import surface_heights


def mixed_tile(difficulty, cfg):
    meshes, origin, _ = build_scene(2, 17, -1., 5., start_xy=(.8, 7.2))
    return meshes, origin


def config(rows=2, cols=2):
    return TerrainGeneratorCfg(seed=17, size=(8., 8.), num_rows=rows, num_cols=cols,
        border_width=0., use_cache=False, color_scheme="none",
        sub_terrains={"mixed": SubTerrainBaseCfg(function=mixed_tile)})


def test_translation_preserves_collision_mesh_and_spawn_goal_height_but_removes_neighbor_support():
    old = TerrainGenerator(config(), device="cpu")
    new = IsolatedTerrainGenerator(config(), device="cpu")
    for row in range(2):
        for col in range(2):
            index = row*2+col
            old_local = old.terrain_meshes[index].vertices-old.terrain_origins[row, col]
            new_local = new.terrain_meshes[index].vertices-new.terrain_origins[row, col]
            assert np.allclose(old_local, new_local, atol=1e-12)
            assert np.array_equal(old.terrain_meshes[index].faces, new.terrain_meshes[index].faces)
            start = new.terrain_origins[row, col]
            goals = start[:2]+np.array([[0., 0.], [5*np.cos(-1.), 5*np.sin(-1.)], [-.5, 0.], [0., .5]])
            old_goals = goals-new.terrain_origins[row, col, :2]+old.terrain_origins[row, col, :2]
            assert np.allclose(surface_heights(new.terrain_mesh.vertices, new.terrain_mesh.faces, goals),
                surface_heights(old.terrain_mesh.vertices, old.terrain_mesh.faces, old_goals))
    assert np.isclose(new.terrain_origins[1, 0, 0]-new.terrain_origins[0, 0, 0], 9.)
    assert np.isclose(new.terrain_origins[0, 1, 1]-new.terrain_origins[0, 0, 1], 9.)
    # Beyond corner2's upper tile edge: the old batch supports the step, the repaired one is void.
    old_edge = old.terrain_origins[0, 0, :2]+[0., .9]
    assert np.isfinite(surface_heights(old.terrain_mesh.vertices, old.terrain_mesh.faces, old_edge[None, :])).all()
    new_edge = new.terrain_origins[0, 0, :2]+[0., .9]
    with pytest.raises(ValueError, match="outside terrain"):
        surface_heights(new.terrain_mesh.vertices, new.terrain_mesh.faces, new_edge[None, :])


def test_single_tile_coordinates_are_unchanged_and_no_border_can_fill_training_void():
    old = TerrainGenerator(config(1, 1), device="cpu")
    new = IsolatedTerrainGenerator(config(1, 1), device="cpu")
    assert np.array_equal(old.terrain_origins, new.terrain_origins)
    assert np.array_equal(old.terrain_meshes[0].vertices, new.terrain_meshes[0].vertices)
    cfg = config(); cfg.border_width = 1.
    with pytest.raises(ValueError, match="border_width=0"):
        IsolatedTerrainGenerator(cfg, device="cpu")
