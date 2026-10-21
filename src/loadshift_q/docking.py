"""Measured docking state machine; no pose writes or scripted joint actions."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

# Calibration knobs for the simulated belly touchdown, in SI units.
RADIUS = .25
# The base must stop this close to the destination centre. The belly contact point can sit ~.16 m from the base centre
# (pad half length .15), so only a stop well inside RADIUS keeps a gentle touch inside it. Phase entry and the walking
# command stops further inside this radius to prevent boundary chatter. Tightening the stop does not relax any success clause.
BRAKE_RADIUS = .075
# The supported stop may happen anywhere in this zone (contract v6, 2026-10-08). User definition: body and belly inside the .25 m
# circle. The largest base drift measured between lowering start and the hold was 12.7 cm (39 v5 formal missions), so a stop
# within .25-.127 keeps the body in the circle. BRAKE_RADIUS above stays the walking command's target, not a pass/fail clause.
STOP_RADIUS = .12
USER_TILT_DEG = 10.  # the user's posture limit
# Contract v7 (2026-10-08): the user's 10 deg widened by the user-authorised 25 % tolerance (2026-10-02). Measured basis: still
# crouched postures of 41 video-pass formal missions p95 10.9 deg, max 15.1; stage-4 training holds blocked only by tilt sat at
# mean 11.0, p95 12.6 deg, and the video showed nothing awkward (stage_4/model_1000 trial 4 at 10.9 deg).
TILT_DEG = 12.5
# Diagnostic only since contract v6: no basis was ever recorded for .15 m/s (initial guess, 9b47085). Cargo loss, tilt and
# contact force still fail a mission; a touchdown speed alone no longer does.
TOUCHDOWN_SPEED = .15
CONTACT_FORCE_MAX = 1800.
HFE_MIN = .85
KFE_MIN = 1.7
BELLY_CLEARANCE_MAX = .10
BELLY_CLEARANCE_TARGET = .08
FOOT_STOP_SPEED = .05
CRITERIA_PATH = Path(__file__).with_name("criteria.json")

# Every supported-stop clause that can be measured. criteria.json decides which ones gate the stop; the rest are diagnostics.
# Each clause takes one sample view (floats or tensors) with tilt and the foot metrics merged in.
STOP_CLAUSES = {
    "distance_in_brake_radius": lambda s: s["distance"] < s.get("stop_radius", STOP_RADIUS),  # goal-reach-v4 passes the 0.25 m circle
    "horizontal_speed": lambda s: s["speed"] < .05,
    "tilt": lambda s: s["tilt"] <= TILT_DEG,
    "three_feet_contact": lambda s: s["feet_supported"] >= 3,
    "body_3d_speed": lambda s: s["linear_speed"] < .05,
    "angular_speed": lambda s: s["angular_speed"] < .2,
    "feet_still": lambda s: s["settled_feet_supported"] >= 3,
    "before_fold": lambda s: (s["min_hfe_abs"] < HFE_MIN) | (s["min_kfe_abs"] < KFE_MIN),
    "feet_in_circle": lambda s: s["supported_feet_in_goal"] >= 3,
}


def load_criteria(path=CRITERIA_PATH):
    """The criterion registry. A gating clause added by an agent must name the video trials that justified it."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    clauses = data["stop_clauses"]
    if set(clauses) != set(STOP_CLAUSES):raise ValueError("criteria.json and STOP_CLAUSES name different clauses")
    for name, clause in clauses.items():
        if clause["status"] not in ("gating", "diagnostic"):raise ValueError(f"{name}: unknown status")
        last = clause["history"][-1] if clause["history"] else None
        if clause["status"] == "gating" and last and last.get("by") != "user" and not last.get("video_trials"):
            raise ValueError(f"{name}: an agent made it gating without video trials")
    return data


CRITERIA = load_criteria()
DOCKING_CONTRACT = CRITERIA["contract"]
GATING_STOP_CLAUSES = tuple(n for n, c in CRITERIA["stop_clauses"].items() if c["status"] == "gating")


def stop_trigger(view, clauses=None):
    """The one supported-stop condition for control, training and the numeric gate.

    It also sets the policy's dock_phase input and enables the lowering reward, so a gating clause can block the motion
    itself. Change clauses only through scripts/gate_calibration.py with video evidence.
    """
    result = True
    for name in (GATING_STOP_CLAUSES if clauses is None else clauses):
        result = result & STOP_CLAUSES[name](view)
    return result


def stop_view(sample):
    """One recorded or live scalar sample with the fields every clause reads."""
    view = dict(sample)
    if "roll_deg" in sample:view["tilt"] = max(abs(sample["roll_deg"]), abs(sample["pitch_deg"]))
    if "foot_contacts" in sample and "feet_supported" not in sample:view["feet_supported"] = sum(bool(c) for c in sample["foot_contacts"])
    if "settled_feet_supported" not in sample or "supported_feet_in_goal" not in sample:
        feet = foot_goal_measurement(sample)
        view.setdefault("settled_feet_supported", feet["settled_feet_supported"])
        view.setdefault("supported_feet_in_goal", feet["supported_feet_in_goal"])
    return view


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
            eligible=bool(stop_trigger(stop_view(row)))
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
            self.phase = "brake" if sample["distance"] < STOP_RADIUS else "approach"
            stopped=stop_trigger(stop_view(sample))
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
        # A belly contact is legal in the docking context; low speed and tilt belong to the user's 1 s hold, not to the touch.
        context = self.phase in ("lower", "hold", "done") and inside and folded and near and bottom_inside
        ready = context and stable
        allowed = context and sample.get("belly_contact_recent",contact) and recent_inside
        if contact and self.phase == "lower":
            self.touchdown_speed = max(self.touchdown_speed,sample["previous_linear_speed"])  # recorded, not judged
        self.failed |= (tilt > 45 or sample["cargo_lost"] or sample["belly_force_n"] > CONTACT_FORCE_MAX
                        or (sample["body_contact"] and not allowed))
        if self.phase in ("lower", "hold", "done"):
            holding = ready and sample["feet_supported"] >= 3 and sample["linear_speed"] < .05 and sample["angular_speed"] < .2 and not self.failed
            self.held_s = self.held_s + dt if holding else 0.
            self.phase = "done" if self.held_s >= 1. else ("hold" if holding else "lower")
        return self.phase == "done" and not self.failed


class BatchedDockingState:
    """The same measured contract on independent GPU worlds; 0..4 are the phases above."""
    def __init__(self, count, device, recover_approach_contacts=False):
        """recover_approach_contacts (goal-reach formal missions, stage-7 200 review 2026-10-22): a body contact before the supported stop is
        recorded in approach_contact and does not latch `failed`. Since devlog 219 a formal mission runs on after a recovered bump, and the
        latch kept the later belly hold from counting (stage-7 200 trial 5 held every clause for 4.8 s). Training keeps the latch: there
        the contact ends the episode (unsafe_contact)."""
        import torch
        self._recover_approach_contacts=bool(recover_approach_contacts)
        self.approach_contact=torch.zeros(count,device=device,dtype=torch.bool)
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
        import torch
        for value in vars(self).values():
            if isinstance(value, torch.Tensor):value[ids]=0

    def update(self, s, dt, active):
        import torch
        stable=(s['speed']<.05)&(s['tilt']<=TILT_DEG)
        approach=self.phase<2
        phase=torch.where(approach,torch.where(s['distance']<s.get('stop_radius',STOP_RADIUS),1,0),self.phase)
        stopped=torch.where(approach&(phase==1)&stop_trigger(s),self.stopped_s+dt,0.)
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
        context=(phase>=2)&inside&folded&near&bottom_inside  # legal belly contact; the hold adds the user's low speed and tilt
        ready=context&stable
        allowed=context&s['recent']&recent_inside
        touchdown=torch.where(contact&(phase==2),torch.maximum(self.touchdown_speed,s['previous_linear_speed']),self.touchdown_speed)  # recorded, not judged
        bump=s['body_contact']&~allowed;approach_contact=self.approach_contact
        if self._recover_approach_contacts:approach_contact=approach_contact|(bump&(phase<2));bump=bump&(phase>=2)
        failed=self.failed|(s['tilt']>45)|s['cargo_lost']|(s['belly_force_n']>CONTACT_FORCE_MAX)|bump
        holding=ready&(s['feet_supported']>=3)&(s['linear_speed']<.05)&(s['angular_speed']<.2)&~failed
        held=torch.where(phase>=2,torch.where(holding,self.held_s+dt,0.),self.held_s)
        phase=torch.where(phase>=2,torch.where(held>=1.,4,torch.where(holding,3,2)),phase)
        for name,value in [('phase',phase),('stopped_s',stopped),('qualified_stop_s',qualified),('held_s',held),('failed',failed),('touchdown_speed',touchdown),('allowed',allowed),('holding',holding),('approach_contact',approach_contact)]:
            setattr(self,name,torch.where(active,value,getattr(self,name)))
        return (self.phase==4)&~self.failed
