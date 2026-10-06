"""Measured docking state machine; no pose writes or scripted joint actions."""
from dataclasses import dataclass
import math

# Calibration knobs for the simulated belly touchdown, in SI units.
RADIUS = .25
# The base must stop this close to the destination centre. The belly contact point can sit ~.16 m from the base centre
# (pad half length .15), so only a stop well inside RADIUS keeps a gentle touch inside it. Phase entry and the walking
# command stops further inside this radius to prevent boundary chatter. Tightening the stop does not relax any success clause.
BRAKE_RADIUS = .075
TILT_DEG = 10.
TOUCHDOWN_SPEED = .15
CONTACT_FORCE_MAX = 1800.
HFE_MIN = .85
KFE_MIN = 1.7
BELLY_CLEARANCE_MAX = .10
BELLY_CLEARANCE_TARGET = .08
DOCKING_CONTRACT = "belly-near-ground-v5-video-calibrated-stop"
FOOT_STOP_SPEED = .05


def stop_trigger(distance, speed, tilt, feet_supported):
    """The one supported-stop condition for control, training and the numeric gate (floats or tensors).

    2026-10-06 video calibration: model_8500 passed 4/4 on video, but the v3/v4 extra clauses (body 3D speed, angular
    speed, per-foot speed, stop-before-fold) cut every stop to 0.34..0.44 s. This trigger also sets the policy's
    dock_phase input and enables the lowering reward, so a clause added here can block the motion itself. Add a clause
    only when the video shows a numeric pass with the wrong motion. Keep other measurements as diagnostics only.
    """
    return (distance<BRAKE_RADIUS)&(speed<.05)&(tilt<=TILT_DEG)&(feet_supported>=3)


def foot_goal_measurement(sample):
    """Measured foot centres, individual contact and motion; missing evidence never qualifies a stop."""
    try:
        feet,contacts,speeds=sample['foot_positions_w'],sample['foot_contacts'],sample['foot_speeds_mps']
        if len(feet)!=4 or len(contacts)!=4 or len(speeds)!=4:raise ValueError('Four feet required')
        distances=[math.dist(p[:2],sample['goal'][:2]) for p in feet]
        valid=all(len(p)==3 and all(math.isfinite(v) for v in p) for p in feet) and all(math.isfinite(v) for v in speeds+distances) and all(v>=0 for v in speeds)
        inside=[valid and d<RADIUS for d in distances]
        supported=[i and bool(c) for i,c in zip(inside,contacts)]
        settled=[c and v<FOOT_STOP_SPEED for c,v in zip(supported,speeds)]
        supported_still=[valid and bool(c) and v<FOOT_STOP_SPEED for c,v in zip(contacts,speeds)]
        return dict(foot_goal_distances_m=distances,feet_in_goal=sum(inside),supported_feet_in_goal=sum(supported),settled_feet_in_goal=sum(settled),settled_feet_supported=sum(supported_still),foot_measurement_valid=valid)
    except (KeyError,TypeError,ValueError,IndexError):
        return dict(foot_goal_distances_m=[],feet_in_goal=0,supported_feet_in_goal=0,settled_feet_in_goal=0,settled_feet_supported=0,foot_measurement_valid=False)


def batched_foot_goal_measurement(feet,goal,contacts,speeds):
    import torch
    distances=torch.linalg.vector_norm(feet[:,:,:2]-goal[:,None,:2],dim=-1)
    valid=torch.isfinite(feet).all((1,2))&torch.isfinite(goal[:,:2]).all(-1)&torch.isfinite(speeds).all(-1)&(speeds>=0).all(-1)
    inside=(distances<RADIUS)&valid[:,None]
    supported=inside&contacts.bool()
    settled=supported&(speeds<FOOT_STOP_SPEED)
    supported_still=contacts.bool()&(speeds<FOOT_STOP_SPEED)&valid[:,None]
    # Geometry-only dense guidance permits necessary foot repositioning; no loaded-foot movement cost.
    deficit=torch.nan_to_num((distances/RADIUS-1.).clamp_min(0),nan=4.,posinf=4.).sort(dim=-1).values[:,:3].mean(-1)
    return dict(foot_goal_distances_m=distances,feet_in_goal=inside.sum(-1),supported_feet_in_goal=supported.sum(-1),settled_feet_in_goal=settled.sum(-1),settled_feet_supported=supported_still.sum(-1),foot_measurement_valid=valid,stance_deficit=deficit)


def verify_spatial_stop_series(rows):
    """Recompute the supported stop from the recorded physics before the first lower entry; do not trust a success flag."""
    stopped=0.;previous=0.
    try:
        for row in rows:
            dt=float(row['time_s'])-previous;previous=float(row['time_s'])
            if abs(dt-.02)>1.e-4:return False
            # feet_supported is the contact count of the four foot sensors; older or minimal traces carry the sensors only.
            feet_supported=row['feet_supported'] if 'feet_supported' in row else sum(bool(c) for c in row['foot_contacts'])
            eligible=bool(stop_trigger(row['distance'],row['speed'],max(abs(row['roll_deg']),abs(row['pitch_deg'])),feet_supported))
            stopped=stopped+dt if eligible else 0.
            if row['dock_phase'] in ('lower','hold','done'):return stopped>=.5-1.e-6
    except (KeyError,TypeError,ValueError):return False
    return False


@dataclass
class DockingState:
    phase: str = "approach"
    stopped_s: float = 0.
    held_s: float = 0.
    failed: bool = False
    touchdown_speed: float = 0.
    qualified_stop_s: float = 0.

    def update(self, sample, dt):
        tilt = max(abs(sample["roll_deg"]), abs(sample["pitch_deg"]))
        stable = sample["speed"] < .05 and tilt <= TILT_DEG
        inside = sample["distance"] < RADIUS
        if self.phase in ("approach", "brake"):
            self.phase = "brake" if sample["distance"] < BRAKE_RADIUS else "approach"
            stopped=stop_trigger(sample["distance"],sample["speed"],tilt,sample["feet_supported"])
            self.stopped_s = self.stopped_s + dt if self.phase == "brake" and stopped else 0.
            if self.stopped_s >= .5:
                self.qualified_stop_s=self.stopped_s
                self.phase = "lower"
        contact = sample["belly_force_n"] > 1.
        point = sample["belly_contact_position"]
        recent_point = point if contact else sample.get("recent_belly_contact_position")
        recent_inside = recent_point is not None and all(math.isfinite(v) for v in recent_point) and math.dist(recent_point[:2], sample["goal"][:2]) < RADIUS
        folded = sample["min_hfe_abs"] >= HFE_MIN and sample["min_kfe_abs"] >= KFE_MIN
        # Match the native body's three physics samples; contact bounce cannot turn stale body history into a fall.
        clearance = sample.get("belly_clearance_m", math.inf)
        bottom = sample.get("belly_bottom_position")
        bottom_inside = bottom is not None and all(math.isfinite(v) for v in bottom) and math.dist(bottom[:2], sample["goal"][:2]) < RADIUS
        near = math.isfinite(clearance) and -.005 <= clearance <= BELLY_CLEARANCE_MAX
        ready = self.phase in ("lower", "hold", "done") and inside and stable and folded and near and bottom_inside
        allowed = ready and sample.get("belly_contact_recent",contact) and recent_inside
        if contact and self.phase == "lower":
            self.touchdown_speed = max(self.touchdown_speed,sample["previous_linear_speed"])
            self.failed |= self.touchdown_speed > TOUCHDOWN_SPEED
        self.failed |= (tilt > 45 or sample["cargo_lost"] or sample["belly_force_n"] > CONTACT_FORCE_MAX
                        or (sample["body_contact"] and not allowed))
        if self.phase in ("lower", "hold", "done"):
            holding = ready and sample["feet_supported"] >= 3 and sample["linear_speed"] < .05 and sample["angular_speed"] < .2 and not self.failed
            self.held_s = self.held_s + dt if holding else 0.
            self.phase = "done" if self.held_s >= 1. else ("hold" if holding else "lower")
        return self.phase == "done" and not self.failed


class BatchedDockingState:
    """The same measured contract on independent GPU worlds; 0..4 are the phases above."""
    def __init__(self, count, device):
        import torch
        self.phase=torch.zeros(count,device=device,dtype=torch.long)
        self.stopped_s=torch.zeros(count,device=device,dtype=torch.float64)
        self.held_s=torch.zeros(count,device=device,dtype=torch.float64)
        self.failed=torch.zeros(count,device=device,dtype=torch.bool)
        self.touchdown_speed=torch.zeros(count,device=device)
        self.qualified_stop_s=torch.zeros(count,device=device,dtype=torch.float64)
        # Read-only telemetry of the last update: which worlds currently satisfy `allowed` / `holding`. Never used in the logic.
        self.allowed=torch.zeros(count,device=device,dtype=torch.bool)
        self.holding=torch.zeros(count,device=device,dtype=torch.bool)

    def reset(self, ids):
        for value in vars(self).values(): value[ids]=0

    def update(self, s, dt, active):
        import torch
        stable=(s['speed']<.05)&(s['tilt']<=TILT_DEG)
        approach=self.phase<2
        phase=torch.where(approach,torch.where(s['distance']<BRAKE_RADIUS,1,0),self.phase)
        stopped=torch.where(approach&(phase==1)&stop_trigger(s['distance'],s['speed'],s['tilt'],s['feet_supported']),self.stopped_s+dt,0.)
        qualified=torch.where(approach&(stopped>=.5),stopped,self.qualified_stop_s)
        phase=torch.where(approach&(stopped>=.5),2,phase)
        contact=s['belly_force_n']>1.
        inside=s['distance']<RADIUS
        folded=(s['min_hfe_abs']>=HFE_MIN)&(s['min_kfe_abs']>=KFE_MIN)
        recent_inside=torch.isfinite(s['recent_point']).all(-1)&(torch.linalg.vector_norm(s['recent_point'][:,:2]-s['goal'][:,:2],dim=-1)<RADIUS)
        clearance=s.get('belly_clearance_m',torch.full_like(s['distance'],float('inf')))
        bottom=s.get('belly_bottom_position',torch.full_like(s['point'],float('nan')))
        bottom_inside=torch.isfinite(bottom).all(-1)&(torch.linalg.vector_norm(bottom[:,:2]-s['goal'][:,:2],dim=-1)<RADIUS)
        near=torch.isfinite(clearance)&(clearance>=-.005)&(clearance<=BELLY_CLEARANCE_MAX)
        ready=(phase>=2)&inside&stable&folded&near&bottom_inside
        allowed=ready&s['recent']&recent_inside
        touchdown=torch.where(contact&(phase==2),torch.maximum(self.touchdown_speed,s['previous_linear_speed']),self.touchdown_speed)
        failed=self.failed|((contact&(phase==2))&(touchdown>TOUCHDOWN_SPEED))|(s['tilt']>45)|s['cargo_lost']|(s['belly_force_n']>CONTACT_FORCE_MAX)|(s['body_contact']&~allowed)
        holding=ready&(s['feet_supported']>=3)&(s['linear_speed']<.05)&(s['angular_speed']<.2)&~failed
        held=torch.where(phase>=2,torch.where(holding,self.held_s+dt,0.),self.held_s)
        phase=torch.where(phase>=2,torch.where(held>=1.,4,torch.where(holding,3,2)),phase)
        for name,value in [('phase',phase),('stopped_s',stopped),('qualified_stop_s',qualified),('held_s',held),('failed',failed),('touchdown_speed',touchdown),('allowed',allowed),('holding',holding)]:
            setattr(self,name,torch.where(active,value,getattr(self,name)))
        return (self.phase==4)&~self.failed
