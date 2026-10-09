"""Shared mission speed contract: the walking command, the approach deadline and the approach time cost.

The environment (training and evidence alike) and the promotion gate read these numbers and define no others. Pure Python:
torch is imported only when a clock is built. `level` is the 0-based terrain stage.

Applied values:
  walking command    speed_for_level(level) = .55/(1+.08*level) m/s toward the destination (was .35 m/s on every stage)
  approach deadline  approach_deadline(level,distance) = (8+1.5*level)*max(1,distance/2) s, from episode start to the first
                     supported stop (dock phase >= 2: same >= 3 feet, stable .5 s); lowering and the 1 s hold are not counted
  time cost          -8 reward per second while the dock phase is below lower (approach and brake); since 2026-10-09 an
                     approaching world pays only the share of its commanded walk that makes no progress; outweighs idle tracking
                     sooner, never a stop, an abort or a PPO change
Arrival (the arrived termination and its reward) needs the existing belly hold AND an on-time approach. A late arrival keeps
playing out; nothing ends the run early.
Training also draws 25 % of the worlds of every batch at the goal (0 m, DeliveryEnv._reset_idx) as lowering practice, on every
stage. They are practice, not speed evidence: evidence and the CPU preview always walk the full sampled 5..8 m (legacy records remain 2 m).
"""

APPROACH_TIME_COST_PER_S = 8.
STOP_COMMAND_RADIUS = .05  # Settle 2.5cm inside the unchanged supported-stop radius; avoid command chatter at its edge.
TURN_IN_PLACE_RAD = .6  # a goal bearing at least this far off (and > .3 m away) gets a pure turn, no translation


def speed_for_level(level):
    return .55/(1+.08*level)


def goal_velocity(local_xy, distance, level):
    """Turn toward distant rear goals; decelerate before the supported stop."""
    import torch
    from loadshift_q.docking import BRAKE_RADIUS
    angle=torch.atan2(local_xy[:,1],local_xy[:,0])
    # Distinguish the supported-stop zone from walking outside it without changing either radius.
    walk=(1.5*(distance-BRAKE_RADIUS)).clamp(min=.20,max=speed_for_level(level))
    speed=torch.where(distance<BRAKE_RADIUS,torch.full_like(walk,.04),walk)
    xy=local_xy/distance.clamp_min(.01)[:,None]*speed[:,None]
    # Turn first, then walk: the stage 1-2 command, restored 2026-10-09. Opus counter F6 (2026-10-03) tapered the translation over
    # 0.6-0.9 rad instead, and the policy froze inside that taper: 27 % (0.6-0.7 rad) and 79 % (0.7-0.8 rad) of the formal approach
    # rows were still, against < 1 % below 0.6 and above 0.8 rad (stage-3/4 sweeps), and 8.4 % of stage-4 training missions timed out
    # there. A mixed command gets no turn_error cost and an almost flat yaw-tracking reward; a pure turn gets both.
    turn=(angle.abs()>=TURN_IN_PLACE_RAD)&(distance>.3)
    xy=torch.where(turn[:,None],torch.zeros_like(xy),xy)
    yaw=(angle*1.5).clamp(-1.2,1.2)*((distance-BRAKE_RADIUS)/.3).clamp(0.,1.)
    # Stage-3 1030 cap (.6 distant yaw) withdrawn at 1513: rear-heading batches stalled turning in place (success .029, stall .93).
    velocity=torch.cat((xy,yaw[:,None]),dim=-1)
    velocity[distance<STOP_COMMAND_RADIUS]=0.
    return velocity


def approach_deadline(level, distance=2.):
    return (8.+1.5*level)*max(1.,float(distance)/2.)


class ApproachClock:
    """Seconds from episode start to each world's first supported stop, recorded once per episode; NaN until it happens."""
    def __init__(self, count, device):
        import torch
        self.time_s = torch.full((count,), float("nan"), device=device)

    def reset(self, ids):
        self.time_s[ids] = float("nan")

    def update(self, phase, elapsed_s):
        import torch
        self.time_s = torch.where((phase >= 2) & self.time_s.isnan(), elapsed_s, self.time_s)

    def verified(self, level, distance=2.):
        # ponytail: one stage per env instance; mixed-stage worlds would need a per-world deadline tensor.
        # NaN (not stopped yet) compares False.
        import torch
        deadline=(8.+1.5*level)*(distance/2.).clamp_min(1.) if torch.is_tensor(distance) else approach_deadline(level,distance)
        return self.time_s <= deadline
