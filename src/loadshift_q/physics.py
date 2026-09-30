import torch
from .config import RailConfig

GRAVITY = 9.81

def rail_force(
    position: torch.Tensor,
    velocity: torch.Tensor,
    mass: torch.Tensor,
    cfg: RailConfig,
) -> torch.Tensor:
    """Passive generalized force for the payload prismatic joint."""
    cfg.validate()
    damping = cfg.damping_per_mass * mass
    coulomb = cfg.friction_ratio * mass * GRAVITY
    force = -damping * velocity - coulomb * torch.tanh(velocity / cfg.friction_velocity)

    k = cfg.bumper_stiffness_per_mass * mass
    c = 2.0 * cfg.bumper_zeta * torch.sqrt(k * mass)
    right = torch.clamp(k * (position - cfg.bumper_start) + c * velocity, min=0.0)
    left = torch.clamp(k * (-position - cfg.bumper_start) - c * velocity, min=0.0)
    force = force - torch.where(position > cfg.bumper_start, right, torch.zeros_like(force))
    force = force + torch.where(position < -cfg.bumper_start, left, torch.zeros_like(force))
    return force

def payload_state(
    robot_mass: torch.Tensor,
    payload_mass: torch.Tensor,
    rail_position: torch.Tensor,
    rail_velocity: torch.Tensor,
) -> torch.Tensor:
    """Returns rho, whole-system x-CoM shift, and shift velocity."""
    fraction = payload_mass / (robot_mass + payload_mass)
    return torch.stack(
        (payload_mass / robot_mass, fraction * rail_position, fraction * rail_velocity),
        dim=-1,
    )

def normalized_payload_state(state: torch.Tensor) -> torch.Tensor:
    return state / state.new_tensor([0.30, 0.05, 0.20])
