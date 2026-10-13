"""CPU-testable goal-reach-v1 contracts and policy transfer (2026-10-11)."""
import math
import json
from pathlib import Path
import torch
from loadshift_q.mission_speed import approach_deadline

TASK = 'goal-reach-v1'
# Success contract. v2 (2026-10-12 15:00): supported stop, then the scripted belly hold was gating. v3 (user 2026-10-12 22:00): the model
# overcomes the terrain and stops at the destination; the belly lowering and hold are a hardcoded script, recorded as a diagnostic.
# The task id stays, so saved runs continue; v1 and v2 evidence keep their own rules.
# v4 (same day, user: "the model stops at the destination"): the model's stop zone is the 0.25 m destination circle; 0.12 m was a docking value.
# v5 (2026-10-13, 3rd-stage 1000..2600 review): the policy keeps control after the supported stop and tidies its stance (the settle phase);
# the scripted lowering starts after it. The success rule is v4's; the settle result is a diagnostic.
CONTRACT = 'goal-reach-v5'
CONTRACTS = ('goal-reach-v1', 'goal-reach-v2', 'goal-reach-v3', 'goal-reach-v4', CONTRACT)
STOP_CONTRACTS = ('goal-reach-v2', 'goal-reach-v3', 'goal-reach-v4', CONTRACT)  # arrival = the supported stop (< 0.05 m/s held 0.5 s), not the v1 0.3 m/s pass
SCHEMA = 'delivery701-goal-v1'
LAYOUT = 'goal-reach-701-v1'
TERRAIN = 'mixed-natural-obstacles-v5'
INPUTS, PRIVILEGED = 701, 17
CRITERIA=json.loads(Path(__file__).with_name('criteria.json').read_text(encoding='utf-8'))['tasks'][CONTRACT]
RADIUS=CRITERIA['gating']['goal_radius_m']
STOP_RADIUS=RADIUS  # v4: the model's supported stop counts anywhere inside the destination circle
# Stable stop (2026-10-13): brake no harder than the cargo tolerates. The formal tray friction is 0.08, so a deceleration above
# 0.08 x 9.81 = 0.78 m/s^2 slides the cargo; 29 formal stops at stage-3 1400-2200 braked at 4.2 m/s^2 (median) and slid it 0.20 m.
BRAKE_DECEL=.08*9.81
BRAKE_ZONE_M=2.  # the braking curve applies within 2 m of the goal (v_max(2 m) = 1.77 m/s), so the terrain run is untouched


def brake_excess(speed, distance):
    """Horizontal speed (m/s) above the braking curve sqrt(2 a d) to the goal centre, inside BRAKE_ZONE_M; 0 elsewhere."""
    limit = (2.*BRAKE_DECEL*distance.clamp_min(0.)).sqrt()
    return (speed-limit).clamp_min(0.)*(distance<BRAKE_ZONE_M)
ARRIVAL_SPEED=CRITERIA['gating']['horizontal_speed_mps_below']
V1_ARRIVAL_SPEED=.3  # goal-reach-v1 evidence: arrival at < 0.3 m/s, docking only a diagnostic
LOWER_S=CRITERIA['scripted_docking']['lowering_s'];LOWER_WAIT_S=CRITERIA['scripted_docking']['lowering_wait_s']
# Training only, not a gate (2026-10-12, stage 3 814): a world that entered the goal circle ends DWELL_S later unless the supported stop
# qualified. Without it, 699..814 worlds trotted in the circle until the deadline: those episodes ran 1400..2000 steps (v1: mean 210).
DWELL_S=3.
# Formal missions only (user 2026-10-13): after the fall or cargo-loss trigger the episode keeps running and recording this long.
# 2400 trial 5 ended at the first body contact (1.9 s), so the video could not show whether the robot fell or climbed the box.
FALL_RECORD_S=5.
# Training only (2026-10-12, stage 3 1000): the supported stop is judged on the horizontal velocity averaged over STOP_SPEED_TAU. The
# deterministic policy stood at 0.001 m/s in the formal sweep, but with action std 0.5 no training world ever kept the instantaneous
# speed under 0.05 m/s for 0.5 s (0 stops in 699..1000). Formal missions keep the instantaneous clause.
STOP_SPEED_TAU=.2
# Settle phase (goal-reach-v5, 2026-10-13). A training episode used to end at the step that confirmed the supported stop (+100), so the policy
# never lived through what follows a stop: the 3rd-stage 1000..2600 formal stops stood in a mid-stride pose (feet 0.24..0.30 m from the
# nominal stance on average). Now the policy keeps control for at most SETTLE_S after the stop and is paid for tidying its stance.
# Settled = the supported-stop clauses (inside the circle, < 0.05 m/s, >= 3 feet, tilt <= 12.5 deg) plus a mean foot offset <= SETTLE_OFFSET
# for SETTLE_HOLD_S. The +100 of the stop splits into 50 at the stop and SETTLED_BONUS at the settled stance. Training only; the formal
# missions record the same measures as a diagnostic and run the scripted lowering after the settle phase.
SETTLE_S=3.
SETTLE_HOLD_S=.5
SETTLE_OFFSET=.12
SETTLED_BONUS=50.
SETTLE_POSE_SCALE=.25
TIME_MARGIN=CRITERIA['gating']['time_margin_s']
METRICS = ('geodesic_start_m', 'geodesic_end_m', 'path_length_over_straight', 'arrival_time_s',
           'steps_per_foot_per_s', 'one_or_no_contact_share', 'median_swing_apex_m')


# Cargo mass in kg: training draws it per episode; each formal mission draws it from its seed (user 2026-10-12: max 25 kg, random in exams too; was 5..11 kg, exams 8 kg).
CARGO_MASS_RANGE = (5., 25.)


def formal_cargo_mass(seed):
    """Seeded cargo mass of one formal mission: the same mission always carries the same load, missions differ."""
    import hashlib
    u = int.from_bytes(hashlib.sha256(f"goal-reach-cargo:{int(seed)}".encode()).digest()[:8], "little")/2**64
    low, high = CARGO_MASS_RANGE
    return round(low+(high-low)*u, 2)


def alpha(completed, evaluation=False, level=0):
    # The design scaffolds only the first stage; stage counts restart at promotion, so later stages would see alpha 1 again (2026-10-11 stage-1 500 review).
    return 0. if evaluation or level>0 else max(0., min(1., (1200-completed)/1000.))


def time_limit(level, distance):
    if torch.is_tensor(distance):return (8.+1.5*level)*(distance/2).clamp_min(1.)+TIME_MARGIN
    return approach_deadline(level, distance)+TIME_MARGIN


def scan_offsets(device='cpu', coarse=False):
    x = torch.arange(17, device=device)*(.25 if coarse else .1)+(-1. if coarse else -.8)
    y = torch.arange(13 if coarse else 11, device=device)*(.25 if coarse else .1)+(-1.5 if coarse else -.5)
    gy, gx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack((gx.flatten(), gy.flatten()), -1)


def observations(official, fine, goal, remaining, coarse, history):
    terms = (official, fine, goal, remaining, coarse, history.flatten(1))
    if [t.shape[1] for t in terms] != [48, 187, 4, 1, 221, 240]:raise ValueError('goal-reach observation order/dimensions mismatch')
    return torch.cat(terms, -1)


def progress(previous, current, dt, arrived):
    return torch.nan_to_num((previous-current)/dt, nan=0., posinf=.6, neginf=-1.).clamp(-1., .6)*(~arrived)


def stall(speed, distance):
    return ((speed<.1)&(distance>.5)).float()


def arrival(distance, speed, elapsed, deadline):
    return (distance<=RADIUS)&(speed<ARRIVAL_SPEED)&(elapsed<=deadline)


def timeout(elapsed, deadline, arrived):
    return (elapsed>=deadline)&~arrived


def settle_ready(stop_ok, offset):
    """One step of the settled condition: the supported-stop clauses hold and the mean foot offset from the nominal stance is small."""
    return stop_ok & (offset<=SETTLE_OFFSET)


def settle_pose(offset):
    """Reward shape of the settle phase (x 5 per second): 1 at the nominal stance, exp(-1) at a 0.25 m mean foot offset."""
    return torch.exp(-(offset/SETTLE_POSE_SCALE).square())


class SettleState:
    """Settle phase after the supported stop, one slot per world (goal-reach-v5). Steps are counted as integers, so the SETTLE_HOLD_S hold
    and the SETTLE_S limit are exact. update() runs on every state refresh like the docking state machine: only the first call of a control
    step (active) advances the hold counter, and every latched event is reported once, by the call that causes it."""
    def __init__(self, count, device, step_dt):
        self.hold_steps = round(SETTLE_HOLD_S/step_dt);self.limit_steps = round(SETTLE_S/step_dt)
        flags = lambda:torch.zeros(count, dtype=torch.bool, device=device)
        ticks = lambda:torch.full((count,), -1, dtype=torch.long, device=device)
        self.hold = torch.zeros(count, dtype=torch.long, device=device)
        self.settled, self.over, self.started = flags(), flags(), flags()
        self.settled_tick, self.end_tick, self.start_tick = ticks(), ticks(), ticks()

    def reset(self, ids):
        for name in ('hold', 'settled', 'over', 'started'):getattr(self, name)[ids] = 0
        for name in ('settled_tick', 'end_tick', 'start_tick'):getattr(self, name)[ids] = -1

    def update(self, arrived, reach_tick, ready, tick, active, begin=False):
        """Advance one control step. arrived: the supported stop is confirmed; reach_tick: its step; ready: settle_ready now; tick: the
        episode step; begin: evaluation, where the end of the settle phase starts the scripted lowering (started, start_tick).
        Returns (settled_now, over_now): the worlds this call settled, and those whose settle phase this call ended (settled or timed out)."""
        counting = arrived & ~self.over
        self.hold = torch.where(active, torch.where(counting & ready, self.hold+1, torch.zeros_like(self.hold)), self.hold)
        settled_now = counting & (self.hold>=self.hold_steps)
        self.settled = self.settled | settled_now
        self.settled_tick = torch.where(settled_now, tick, self.settled_tick)
        over_now = settled_now | (counting & (tick-reach_tick>=self.limit_steps))
        self.over = self.over | over_now
        self.end_tick = torch.where(over_now, tick, self.end_tick)
        if begin:
            self.started = self.started | over_now
            self.start_tick = torch.where(over_now, tick, self.start_tick)
        return settled_now, over_now

    def in_phase(self, arrived, tick):
        """The settle phase runs from the supported-stop step through the step that ends it; that last step is still inside."""
        return arrived & ((self.end_tick<0) | (self.end_tick==tick))

    def lowering_steps(self, tick):
        """Control steps since the scripted lowering started (0 before it)."""
        return torch.where(self.started, tick-self.start_tick, torch.zeros_like(tick))


def expand_rough(saved):
    """RSL-RL 2 rough to RSL-RL 5, with a fresh optimizer and unchanged std (2026-10-11)."""
    model = saved['model_state_dict']
    for kind in ('actor', 'critic'):
        if model[kind+'.0.weight'].shape != (512, 235) or model[kind+'.6.weight'].shape != (12 if kind=='actor' else 1, 128):
            raise ValueError('Expected official 235-input ANYmal C rough 512-256-128 policy')
    result = {'iter': 0, 'infos': None}
    for kind, width in (('actor', INPUTS), ('critic', INPUTS+PRIVILEGED)):
        state = {'mlp.'+k.removeprefix(kind+'.'):v.clone() for k, v in model.items() if k.startswith(kind+'.')}
        w = state['mlp.0.weight'];state['mlp.0.weight'] = torch.cat((w, w.new_zeros(w.shape[0], width-w.shape[1])), 1)
        if kind=='actor':state['distribution.std_param'] = model['std'].clone()
        result[kind+'_state_dict'] = state
    return result


def critic_warmup(algorithm, completed, new_stage=True):
    """Freeze every actor parameter, including std; Adam leaves parameters with no gradient unchanged (2026-10-11)."""
    warm = new_stage and completed<100
    for parameter in algorithm.actor.parameters():
        parameter.requires_grad_(not warm)
        if warm:parameter.grad = None
    return warm


# Scripted lowering (2026-10-12): foot-fixed differential IK. Two joint-space folds failed in the GPU diagnostics: interpolating all
# joints to 3.6 x default (dock-fix-check) and folding HFE/KFE by a fixed delta (dock-fix2-check). On a slope each leg starts from other
# angles, so equal joint motion lowers the hips unequally: the body rolled about 23 deg, slid 0.13-0.16 m and the feet slipped.
# v5 (stage-3 1200 review): no foot-error feedback. With every foot planted, per-leg integration of the body-frame error made the legs
# push against each other through the ground; a foot lifted 0.08 m (dock-ik-check trial 3). The joints follow the feed-forward motion.
IK_GAIN=0.
# The stop's PD offset (commanded - measured) carries the body. A gravity offset is small (0.04 rad at a loaded knee); at the stop the
# policy also pushed a leg 0.3-0.5 rad mid-stride. The lowering keeps at most IK_OFFSET_MAX per joint, reached over IK_OFFSET_BLEND_S.
IK_OFFSET_MAX=.1
IK_OFFSET_BLEND_S=.5
IK_DAMPING=.01    # damped least squares near a stretched or folded leg
IK_MAX_STEP=.05   # rad per joint per step


def smoothstep(u):
    u = u.clamp(0., 1.)
    return u*u*(3.-2.*u)


def lowering_offset(offset, elapsed):
    """PD offset of the lowering: the stop's offset blended over IK_OFFSET_BLEND_S into its value clipped to +-IK_OFFSET_MAX."""
    w = (1.-elapsed/IK_OFFSET_BLEND_S).clamp(0., 1.)[:, None]
    clipped = offset.clamp(-IK_OFFSET_MAX, IK_OFFSET_MAX)
    return clipped+(offset-clipped)*w


def ik_step(jacobian, error, feedforward, gain=IK_GAIN, damping=IK_DAMPING, max_step=IK_MAX_STEP):
    """Joint changes (..., 3) of one leg step: damped least squares of J dq = feedforward + gain * error, all in the body frame."""
    rhs = (feedforward+gain*error).unsqueeze(-1)
    jt = jacobian.transpose(-1, -2)
    eye = torch.eye(jacobian.shape[-2], dtype=jacobian.dtype, device=jacobian.device)
    dq = (jt@torch.linalg.solve(jacobian@jt+damping**2*eye, rhs)).squeeze(-1)
    return dq.clamp(-max_step, max_step)


def task_of(infos):
    task = infos.get('task', TASK if infos.get('schema')==SCHEMA else 'delivery')
    if task not in ('delivery', TASK):raise ValueError('Unknown saved task: '+str(task))
    if (task==TASK)!=(infos.get('schema')==SCHEMA):raise ValueError('Checkpoint task/schema mismatch')
    return task


def resolve_task(requested, infos=None):
    saved = task_of(infos) if infos is not None else None
    if requested and saved and requested!=saved:raise ValueError(f'Cannot mix tasks: saved {saved}, requested {requested}')
    return saved or requested or 'delivery'


def _arrival(r, measured):
    """`r` records a valid arrival; a measured row must also be the arrival step itself, inside the circle and slow."""
    return bool(r.get('arrived') and isinstance(r.get('arrival_time_s'), (int, float)) and
                isinstance(r.get('time_limit_s'), (int, float)) and math.isfinite(r['arrival_time_s']) and
                math.isfinite(r['time_limit_s']) and 0<=r['arrival_time_s']<=r['time_limit_s'] and
                (not measured or (isinstance(r.get('distance'),(int,float)) and 0<=r['distance']<=RADIUS and
                                  isinstance(r.get('speed'),(int,float)) and 0<=r['speed']<(ARRIVAL_SPEED if r.get('docking_contract') in STOP_CONTRACTS else V1_ARRIVAL_SPEED) and
                                  isinstance(r.get('time_s'),(int,float)) and
                                  math.isclose(r['time_s'],r['arrival_time_s'],rel_tol=1e-6,abs_tol=1e-5))))


def split_transport(rows):
    """(transport, docking) rows: the transport ends at the first valid arrival step, the scripted docking after it (2026-10-11 P0-A)."""
    rows = list(rows)
    for i, r in enumerate(rows):
        if _arrival(r, True):return rows[:i+1], rows[i+1:]
    return rows, []


def phase_outcome(rows):
    """Fall (unsafe body contact or tilt > 45 deg), cargo loss and the largest tilt over one phase's rows."""
    tilt = lambda r:max(abs(r.get('roll_deg') or 0.), abs(r.get('pitch_deg') or 0.))
    return dict(rows=len(rows), fall=any(r.get('unsafe_body_contact') or tilt(r)>45 for r in rows),
                cargo_loss=any(r.get('cargo_lost') for r in rows), max_tilt_deg=max((tilt(r) for r in rows), default=None))


def split_phases(rows):
    """(transport, settle, docking) rows of one formal mission. The transport ends at the first valid arrival step. The policy then keeps
    control (settle) until the first row whose step applied the scripted lowering (scripted_action); that row and every later one is the
    docking. Rows without a scripted_action field (goal-reach-v4 and earlier) have no settle phase: everything after the arrival is docking."""
    transport, rest = split_transport(rows)
    if not any('scripted_action' in r for r in rest):return transport, [], rest
    for i, r in enumerate(rest):
        if r.get('scripted_action'):return transport, rest[:i], rest[i:]
    return transport, rest, []


def settle_summary(rows):
    """Settle-phase diagnostics of one formal mission (goal-reach-v5; never gating): whether the stance settled, how long that took, the mean
    foot offset from the nominal stance at the stop and when the phase ended, and the phase's own fall and cargo loss (the model's, because the
    policy controls it, but not part of the v5 success rule, which stays v4's)."""
    settle = phase_outcome(split_phases(rows)[1]);last = rows[-1] if rows else {}
    return dict(settled=bool(last.get('settled')), settle_time_s=last.get('settle_time_s'), stop_stance_offset_m=last.get('stop_stance_offset_m'),
                settle_stance_offset_m=last.get('settle_stance_offset_m'), settle_rows=settle['rows'], settle_fall=settle['fall'], settle_cargo_loss=settle['cargo_loss'])


def transport_safety_failure(trial, rows=()):
    """A fall or cargo loss up to the arrival. With rows it is measured; without, the trial's transport fields decide."""
    if rows:
        outcome = phase_outcome(split_transport(rows)[0])
        return outcome['fall'] or outcome['cargo_loss']
    return bool(trial.get('fall') or trial.get('cargo_loss') or (trial.get('max_tilt_deg') or 0.)>45)


def docking_success(trial, rows=()):
    """goal-reach-v2: after the supported stop the scripted lowering reaches the belly hold (docking_verified) with no fall and the cargo kept."""
    if rows:
        docking = split_transport(rows)[1];out = phase_outcome(docking)
        return bool(docking) and any(r.get('docking_verified') for r in docking) and not out['fall'] and not out['cargo_loss']
    return bool(trial.get('docking_verified')) and not trial.get('docking_fall') and not trial.get('cargo_loss')


def numeric_success(trial, rows=()):
    """Arrival within the deadline with no fall or cargo loss before it is gating. v1: arrival was a 0.3 m/s pass and the docking a
    diagnostic. v2: the supported stop also had to end in the scripted 1 s belly hold. v3: the supported stop is the model's success; the
    scripted belly hold is a diagnostic (user 2026-10-12 22:00). v4 and v5 judge as v3 does; v5 only adds the settle phase between the stop
    and the scripted lowering, recorded as a diagnostic (settle_summary)."""
    reached = any(_arrival(r, bool(rows)) for r in (rows or [trial]))
    delivered = bool(reached and not transport_safety_failure(trial, rows))
    contract = trial.get('docking_contract') or (rows[0].get('docking_contract') if rows else None)
    return delivered and (contract != 'goal-reach-v2' or docking_success(trial, rows))
