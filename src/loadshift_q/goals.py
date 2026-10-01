"""Horizontal mission destinations; full missions keep their configured distance."""
import math
DOCK_PRACTICE_DISTANCE = 0.0  # arrived lowering practice, never formal evidence


def goal_offsets(distance, heading=None):
    import torch
    angle = torch.rand_like(distance) * (2 * math.pi) - math.pi if heading is None else torch.full_like(distance, heading)
    return distance[:, None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
