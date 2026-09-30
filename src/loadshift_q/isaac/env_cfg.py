from pathlib import Path

from isaaclab.utils import configclass
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.managers import SceneEntityCfg
from loadshift_q.config import LEG_JOINT_NAMES
from .rail_action import PassiveRailActionCfg
from isaaclab_tasks.contrib.velocity.config.anymal_c.rough_env_cfg import AnymalCRoughEnvCfg

ASSET_PATH = Path(__file__).resolve().parents[3] / "assets/generated/anymal_c_load.usda"

@configclass
class LoadShiftQRoughEnvCfg(AnymalCRoughEnvCfg):
    """ANYmal-C rough locomotion with a passive x-axis payload rail."""

    gui_training: bool = False

    def __post_init__(self):
        super().__post_init__()
        # Local laptop profile. Runtime CLI may lower/raise this after benchmark.
        self.scene.num_envs = 32
        self.sim.dt = 0.005
        # ponytail: host actuators keep rail forces at 200 Hz; use a native GPU rail actuator before scaling.
        self.sim.use_newton_actuators = False
        self.decimation = 4
        self.episode_length_s = 20.0

        # Never expose height scan to the proposed actor. The study targets proprioception.
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        # Root linear velocity is simulator privileged state, not a real sensor in this MVP.
        self.observations.policy.base_lin_vel = None

        # Actions remain the 12 ANYmal leg targets. The payload rail is passive.
        self.actions.joint_pos.joint_names = [
            "LF_HAA", "LF_HFE", "LF_KFE",
            "RF_HAA", "RF_HFE", "RF_KFE",
            "LH_HAA", "LH_HFE", "LH_KFE",
            "RH_HAA", "RH_HFE", "RH_KFE",
        ]
        self.actions.joint_pos.preserve_order = True
        self.actions.passive_rail = PassiveRailActionCfg()
        self.scene.robot.actuators["rail"] = IdealPDActuatorCfg(
            joint_names_expr=["payload_slide"], stiffness=0.0, damping=0.0,
            actuator_effort_limit=1000.0, actuator_velocity_limit=100.0,
        )
        # Additional payload DOFs must never enter proprioception or leg reset ranges.
        for term in (self.observations.policy.joint_pos, self.observations.policy.joint_vel,
                     self.events.reset_robot_joints):
            term.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=list(LEG_JOINT_NAMES), preserve_order=True,
            )

        # The generated composition must contain the rail joint but uses the original
        # ANYmal articulation/actuators. build_asset.py is responsible for this file.
        if hasattr(self.scene.robot.spawn, "usd_path"):
            self.scene.robot.spawn.usd_path = str(ASSET_PATH)

        # Official rough task already selects Newton/MJWarp as its default in Isaac Lab 3.0 EA.
        # We intentionally do not silently switch physics backends here.

@configclass
class LoadShiftQPlayEnvCfg(LoadShiftQRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.play_mode()
