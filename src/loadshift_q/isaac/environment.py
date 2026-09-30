from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv

from loadshift_q.config import HISTORY_LEN, HISTORY_WIDTH, RailConfig
from loadshift_q.physics import rail_force

class LoadShiftQEnv(ManagerBasedRLEnv):
    """Manager env that injects only passive generalized force into payload_slide."""

    cfg: object

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg=cfg, render_mode=render_mode, **kwargs)
        self._rail_cfg = RailConfig()
        self._rail_joint_ids = self.scene["robot"].find_joints("payload_slide")[0]
        if len(self._rail_joint_ids) != 1:
            raise RuntimeError("generated asset must contain exactly one payload_slide joint")
        self._history = torch.zeros(
            self.num_envs, HISTORY_LEN, HISTORY_WIDTH, device=self.device
        )

    def _apply_passive_payload_force(self) -> None:
        robot = self.scene["robot"]
        jid = self._rail_joint_ids
        q = robot.data.joint_pos[:, jid].squeeze(-1)
        qd = robot.data.joint_vel[:, jid].squeeze(-1)

        # Payload mass is privileged simulation state and is never put in policy obs.
        # The generated asset uses body name payload.
        payload_body_ids = robot.find_bodies("payload")[0]
        mass = robot.data.body_mass[:, payload_body_ids].squeeze(-1)
        force = rail_force(q, qd, mass, self._rail_cfg)
        robot.set_joint_effort_target(force.unsqueeze(-1), joint_ids=jid)

    def step(self, action: torch.Tensor):
        if action.shape[-1] != 12:
            raise ValueError("policy action must contain only 12 leg targets")
        self._apply_passive_payload_force()
        return super().step(action)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self, "_history"):
            self._history[env_ids] = 0.0

    @property
    def sensor_history(self) -> torch.Tensor:
        return self._history
