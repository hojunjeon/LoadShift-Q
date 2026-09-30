from pathlib import Path

from isaaclab.utils import configclass
from isaaclab_tasks.contrib.velocity.config.anymal_c.rough_env_cfg import AnymalCRoughEnvCfg

ASSET_PATH = Path("assets/generated/anymal_c_load.usda").resolve()

@configclass
class LoadShiftQRoughEnvCfg(AnymalCRoughEnvCfg):
    """ANYmal-C rough locomotion with a passive x-axis payload rail."""

    def __post_init__(self):
        super().__post_init__()
        # Local laptop profile. Runtime CLI may lower/raise this after benchmark.
        self.scene.num_envs = 32
        self.sim.dt = 0.005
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
