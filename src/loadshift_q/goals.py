"""Horizontal mission destinations; full missions keep their configured distance."""
import math
import random
DOCK_PRACTICE_DISTANCE = 0.0  # arrived lowering practice, never formal evidence
MISSION_CONTRACT = "corner-5to8-v1"
MISSION_DISTANCE_RANGE = (5.,8.)
# Training batches: every tile draws its own corner route from its tile seed, and every world spawns with a random yaw.
# Until 2026-10-08 one route was shared by all 529 tiles of a batch and every world spawned at yaw 0.
ROUTE_SAMPLING = "per-tile-corner-5to8-random-yaw-v1"


def corner_mission(seed, maximum=8., size=8., margin=.8):
    """One feasible corner-to-interior route: per exam mission, and per tile of a training batch."""
    if not 5. <= maximum <= 8. or size != 8.:
        raise ValueError("Corner missions require an 8m tile and a 5..8m distance bound")
    rng=random.Random(f"corner-mission:{seed}")
    corner=rng.randrange(4);sx=1 if corner%2==0 else -1;sy=1 if corner<2 else -1
    start=(margin if sx>0 else size-margin,margin if sy>0 else size-margin)
    distance=rng.uniform(5.,maximum)
    reach=min(1.,(size-2*margin)/distance)
    angle=rng.uniform(math.acos(reach),math.asin(reach))
    dx=sx*distance*math.cos(angle);dy=sy*distance*math.sin(angle)
    goal=(start[0]+dx,start[1]+dy)
    return dict(contract=MISSION_CONTRACT,corner=corner,start_xy=start,goal_xy=goal,
                distance=distance,heading=math.atan2(dy,dx))


def goal_offsets(distance, heading=None):
    """Offsets of length `distance` along `heading`: None draws a random angle, a scalar or one angle per world is used as given."""
    import torch
    if heading is None:angle=torch.rand_like(distance)*(2*math.pi)-math.pi
    elif torch.is_tensor(heading):angle=heading.to(distance).expand_as(distance)
    else:angle=torch.full_like(distance,heading)
    return distance[:, None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
