"""Passive rail forces share the manager's actual physics-substep action path."""
import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from loadshift_q.config import RailConfig
from loadshift_q.physics import rail_force


class PassiveRailAction(ActionTerm):
    """Apply dissipative rail and optional diagnostic pulse forces without policy actions."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.joint_ids = self._asset.find_joints("payload_slide")[0]
        self.body_ids = self._asset.find_bodies("payload")[0]
        if len(self.joint_ids) != 1 or len(self.body_ids) != 1:
            raise RuntimeError("sliding asset needs exactly one payload body and rail joint")
        self._actions = torch.zeros(env.num_envs, 0, device=env.device)

    @property
    def action_dim(self):
        return 0

    @property
    def raw_actions(self):
        return self._actions

    @property
    def processed_actions(self):
        return self._actions

    def process_actions(self, actions):
        pass

    def apply_actions(self):
        if self._env._physics_handles_decimation:
            raise RuntimeError("passive rail requires host actuator stepping; grouped decimation is unsupported")
        data = self._asset.data
        force = rail_force(data.joint_pos.torch[:, self.joint_ids].squeeze(-1),
                           data.joint_vel.torch[:, self.joint_ids].squeeze(-1),
                           data.body_mass.torch[:, self.body_ids].squeeze(-1), RailConfig())
        time = self._env._sim_step_counter * self._env.physics_dt
        if self.cfg.pulse_start <= time < self.cfg.pulse_start + self.cfg.pulse_duration:
            force = force + data.body_mass.torch[:, self.body_ids].squeeze(-1) * self.cfg.pulse_acceleration
        self._asset.actuators.target_command.set_effort_index(value=force.unsqueeze(-1), joint_ids=self.joint_ids)


@configclass
class PassiveRailActionCfg(ActionTermCfg):
    class_type: type = PassiveRailAction
    asset_name: str = "robot"
    pulse_start: float = 2.0
    pulse_duration: float = 0.0
    pulse_acceleration: float = 0.0
