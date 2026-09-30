from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv

from loadshift_q.config import HISTORY_LEN, HISTORY_WIDTH

class LoadShiftQEnv(ManagerBasedRLEnv):
    """Manager env that injects only passive generalized force into payload_slide."""

    cfg: object

    def __init__(self, cfg, render_mode=None, **kwargs):
        if cfg.gui_training:
            from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
            cfg.sim.visualizer_cfgs = [NewtonGLVisualizerCfg(
                visible_env_indices=[0], randomly_sample_visible_envs=False, streaming_view=False,
            )]
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        self._rail_joint_ids = (self.scene["robot"].find_joints("payload_slide")[0]
                                if getattr(cfg.actions, "passive_rail", None) is not None else [])
        if getattr(cfg.actions, "passive_rail", None) is not None and len(self._rail_joint_ids) != 1:
            raise RuntimeError("generated asset must contain exactly one payload_slide joint")
        self._history = torch.zeros(
            self.num_envs, HISTORY_LEN, HISTORY_WIDTH, device=self.device
        )
        self._follow_gui_robot()

    def step(self, action: torch.Tensor):
        if action.shape[-1] != 12:
            raise ValueError("policy action must contain only 12 leg targets")
        # PassiveRailAction applies the force at every physics substep, before scene writes.
        result = super().step(action)
        self._follow_gui_robot()
        return result

    def _follow_gui_robot(self):
        if self.cfg.gui_training:
            x, y, z = self.scene["robot"].data.root_link_pos_w.torch[0].tolist()
            self.sim.set_camera_view(eye=(x+2.5, y-3.0, z+1.8), target=(x, y, z+0.15))

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self, "_history"):
            self._history[env_ids] = 0.0

    @property
    def sensor_history(self) -> torch.Tensor:
        return self._history
