from dataclasses import dataclass
import math

VARIANTS = ("b0", "b1_dynamic", "b1_history", "oracle", "proposed")
LEG_JOINT_NAMES = tuple(
    f"{leg}_{joint}"
    for leg in ("LF", "RF", "LH", "RH")
    for joint in ("HAA", "HFE", "KFE")
)
OBS_DIM = 48
HISTORY_LEN = 50
HISTORY_WIDTH = 49
ACTION_DIM = 12

@dataclass(frozen=True)
class RailConfig:
    half_range: float = 0.15
    bumper_start: float = 0.13
    damping_per_mass: float = 0.8
    friction_ratio: float = 0.01
    friction_velocity: float = 0.01
    bumper_stiffness_per_mass: float = 400.0
    bumper_zeta: float = 0.7

    def validate(self) -> None:
        values = vars(self).values()
        if not all(math.isfinite(v) for v in values):
            raise ValueError("rail values must be finite")
        if not 0.0 < self.bumper_start < self.half_range:
            raise ValueError("bumper_start must be inside rail range")
        if self.friction_velocity <= 0 or self.bumper_stiffness_per_mass <= 0:
            raise ValueError("rail smoothing/stiffness must be positive")
        if min(self.damping_per_mass, self.friction_ratio, self.bumper_zeta) < 0:
            raise ValueError("passive coefficients cannot be negative")

@dataclass(frozen=True)
class RunConfig:
    variant: str = "proposed"
    num_envs: int = 32
    rollout_steps: int = 24
    mini_batches: int = 4
    iterations: int = 100
    seed: int = 0
    physics_dt: float = 0.005
    decimation: int = 4
    episode_seconds: float = 20.0

    def validate(self) -> None:
        if self.variant not in VARIANTS:
            raise ValueError(f"unknown variant: {self.variant}")
        if not 1 <= self.num_envs <= 256:
            raise ValueError("local profile supports 1..256 envs")
        if min(self.rollout_steps, self.mini_batches, self.iterations, self.decimation) < 1:
            raise ValueError("counts must be positive")
        if self.num_envs * self.rollout_steps % self.mini_batches:
            raise ValueError("rollout batch must divide mini_batches")
        if self.physics_dt <= 0 or self.episode_seconds <= 0:
            raise ValueError("invalid timing")

    @property
    def control_dt(self) -> float:
        return self.physics_dt * self.decimation
