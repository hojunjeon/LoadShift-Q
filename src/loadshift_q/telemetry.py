"""Read-only navigation measurements; no rewards, commands, poses or observations.

Native Newton root_link_quat_w uses (x, y, z, w). The rotation and yaw
formulas follow vendor/IsaacLab's utils/math.py (quat_apply_inverse and
euler_xyz_from_quat). Inputs are unit quaternions from the native state;
this module does not normalize, repair, write or advance that state.
"""
from __future__ import annotations

import math
import torch

TELEMETRY_SCHEMA = "navigation-readonly-v1"


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    """Signed angle in [-pi, pi], preserving dtype, device and leading dimensions."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _inverse_rotate(quaternion_xyzw: torch.Tensor, vector_w: torch.Tensor) -> torch.Tensor:
    xyz = quaternion_xyzw[..., :3]
    twice_cross = 2.0 * torch.linalg.cross(xyz, vector_w, dim=-1)
    return vector_w - quaternion_xyzw[..., 3:4] * twice_cross + torch.linalg.cross(xyz, twice_cross, dim=-1)


def navigation_telemetry(
    *,
    root_position_w: torch.Tensor,
    root_quaternion_xyzw: torch.Tensor,
    goal_position_w: torch.Tensor,
    linear_velocity_w: torch.Tensor,
    angular_velocity_w: torch.Tensor,
    policy_command_b: torch.Tensor,
    previous_distance_m: torch.Tensor | None,
    phase: torch.Tensor,
    previous_phase: torch.Tensor | None,
    dt: float,
) -> dict[str, torch.Tensor]:
    """Measure one scalar world or a batch, without changing or aliasing inputs.

    Positions/velocities/commands have shape (..., 3), quaternions (..., 4),
    and distance/phase histories the same leading shape (...). Commands are
    the actual policy-input [vx, vy, yaw-rate] values, not regenerated goals.
    Yaw is signed world yaw; goal heading error wraps world goal heading minus
    yaw, matching the yaw-only command path. The full-quaternion body bearing
    is recorded separately so roll/pitch cannot masquerade as yaw error.
    Distance is horizontal metres. Progress is previous minus current, in
    every phase; it is diagnostic data, never a gated reward. Missing first
    distance history yields NaN rather than fabricated zero progress.
    Missing phase history yields no transition. A coincident/nonfinite horizontal
    goal has goal_heading_valid=False and NaN headings. All outputs own their data.
    """
    if not isinstance(dt, (int, float)) or isinstance(dt, bool) or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Telemetry dt must be finite and positive")
    leading_shape = root_position_w.shape[:-1]
    vectors = {
        "root_position_w": root_position_w,
        "goal_position_w": goal_position_w,
        "linear_velocity_w": linear_velocity_w,
        "angular_velocity_w": angular_velocity_w,
        "policy_command_b": policy_command_b,
    }
    for name, value in vectors.items():
        if value.shape != leading_shape + (3,):
            raise ValueError(f"{name} must have shape {leading_shape + (3,)}")
    if root_quaternion_xyzw.shape != leading_shape + (4,):
        raise ValueError(f"root_quaternion_xyzw must have shape {leading_shape + (4,)}")
    for name, value in (("phase", phase), ("previous_phase", previous_phase), ("previous_distance_m", previous_distance_m)):
        if value is not None and value.shape != leading_shape:
            raise ValueError(f"{name} must have shape {leading_shape}")

    x, y, z, w = root_quaternion_xyzw.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))
    goal_vector_w = goal_position_w - root_position_w
    goal_vector_b = _inverse_rotate(root_quaternion_xyzw, goal_vector_w)
    distance = torch.linalg.vector_norm(goal_vector_w[..., :2], dim=-1)
    progress = torch.full_like(distance, float("nan")) if previous_distance_m is None else previous_distance_m - distance
    phase_from = phase if previous_phase is None else previous_phase
    heading_valid = (distance > 0) & torch.isfinite(distance) & torch.isfinite(yaw)
    no_heading = torch.full_like(distance, float("nan"))
    world_heading = torch.atan2(goal_vector_w[..., 1], goal_vector_w[..., 0])
    fields = {
        "root_quaternion_xyzw": root_quaternion_xyzw,
        "base_yaw_rad": wrap_to_pi(yaw),
        "goal_heading_valid": heading_valid,
        "goal_heading_world_rad": torch.where(heading_valid, world_heading, no_heading),
        "goal_heading_error_rad": torch.where(heading_valid, wrap_to_pi(world_heading - yaw), no_heading),
        "goal_bearing_body_rad": torch.where(heading_valid, torch.atan2(goal_vector_b[..., 1], goal_vector_b[..., 0]), no_heading),
        "goal_relative_position_b": goal_vector_b,
        "goal_distance_m": distance,
        "goal_distance_progress_m": progress,
        "goal_distance_progress_m_per_s": progress / dt,
        "policy_command_b": policy_command_b,
        "linear_velocity_w": linear_velocity_w,
        "linear_velocity_b": _inverse_rotate(root_quaternion_xyzw, linear_velocity_w),
        "angular_velocity_w": angular_velocity_w,
        "angular_velocity_b": _inverse_rotate(root_quaternion_xyzw, angular_velocity_w),
        "phase_from": phase_from,
        "phase_to": phase,
        "phase_changed": phase_from != phase,
    }
    return {name: value.clone() for name, value in fields.items()}
