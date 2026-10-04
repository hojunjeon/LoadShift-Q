"""Keep each shared training tile's collision boundary identical to a single-tile exam."""
import numpy as np
from isaaclab.terrains import TerrainGenerator


class IsolatedTerrainGenerator(TerrainGenerator):
    tile_gap_m = 1.0

    def _add_sub_terrain(self, mesh, origin, row, col, sub_terrain_cfg):
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)
        shift = np.array([row-(self.cfg.num_rows-1)/2, col-(self.cfg.num_cols-1)/2, 0.]) * self.tile_gap_m
        mesh.apply_translation(shift)
        self.terrain_origins[row, col] += shift

    def _add_terrain_border(self):
        if self.cfg.border_width:
            raise ValueError("Isolated training tiles require border_width=0; never bridge the gaps")
