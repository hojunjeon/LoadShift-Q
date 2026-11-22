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
# v6 (2026-10-13, 3rd-stage 2800 review): v5's fixed 0.12 m settle target never paid (0 settled of 64,036 stops) and the deterministic policy
# stood at the edge of the 0.25 m training stop radius. Training now judges the stop inside 0.15 m (the formal radius stays 0.25 m), the settle
# target is an automatic curriculum (0.24 m down to 0.12 m) and the arrival bonus is 100 again (settled +50 stays). The success rule is v4's.
CONTRACT = 'goal-reach-v12'  # v12 (2026-10-14, user: the model learns everything, the docking too); v9 and v10 were withdrawn
CONTRACTS = ('goal-reach-v1', 'goal-reach-v2', 'goal-reach-v3', 'goal-reach-v4', 'goal-reach-v5', 'goal-reach-v6', 'goal-reach-v7', 'goal-reach-v8', 'goal-reach-v9', 'goal-reach-v10', CONTRACT)
STOP_CONTRACTS = ('goal-reach-v2', 'goal-reach-v3', 'goal-reach-v4', 'goal-reach-v5', 'goal-reach-v6', 'goal-reach-v7', 'goal-reach-v8', 'goal-reach-v9', 'goal-reach-v10', CONTRACT)  # arrival = the supported stop (< 0.05 m/s held 0.5 s), not the v1 0.3 m/s pass
SCHEMA = 'delivery701-goal-v1'
LAYOUT = 'goal-reach-706-v3'
# v12f (conductor, 4200 review): two docking-phase inputs follow the three near-goal inputs: the qualified-stop flag and the time since the
# stop over DOCK_TEACH_S (0..1). The 4200 policy stood unchanged for the 6 s after every formal stop (joints and belly height constant to
# 0.001): before and after the qualified stop the policy saw the same state, so "stand still to qualify" and "fold now" were one input, and
# the time-varying dock_reference could not be followed. A 704-input checkpoint (LAYOUT_704) loads with two zero columns.
LAYOUT_704 = 'goal-reach-704-v2'
# 2026-10-14 (3rd-stage 3800 review): three near-goal inputs at a 1 m scale (body-yaw x, y clipped to +-1 m, distance clipped to 1 m) follow the
# 701 inputs. The goal inputs over 8 m left 0.3 m and 0.2 m 0.0125 apart: the policy acted the same just outside and just inside the 0.25 m
# circle (0.02 sigma, 2800 diagnosis), and formal missions stood still at 0.25-0.49 m until the timeout in four reviews running (3200-3800).
# A 701-input checkpoint (LAYOUT_701) loads through expand_near_goal: zero columns, the same actions and values.
LAYOUT_701 = 'goal-reach-701-v1'
NEAR_INPUTS = 5  # v12f: x, y, distance (704-v2) + stop flag, docking time
NEAR_INPUT_SCALE_M = 1.
import os as _os
_TERRAIN_VARIANT = _os.environ.get('LOADSHIFT_TERRAIN_VARIANT','v16')  # v16 since 2026-11-10 (stepping-v3, trainlog 143); v13 2026-10-28..11-09 and 11-10 morning (trainlog 142); v14 2026-11-09 and v15 (s8 2800 review) before
TERRAIN = f"mixed-natural-obstacles-{_TERRAIN_VARIANT}" if _TERRAIN_VARIANT in ('v8','v9','v10','v11','v12','v13','v14','v15','v16') else 'mixed-natural-obstacles-v5'  # default v11 since 2026-10-19 evening (goal_terrain)
STONES_ACTIVE = _TERRAIN_VARIANT in ('v14','v15')  # 2026-11-09: stone fields (crossings.STONES_VERSION) and the planned-foothold terms below
STEPPING_V3 = _TERRAIN_VARIANT == 'v16'  # 2026-11-10: stones-v3 fields and the touchdown outcome terms (touchdown_quality); no planner target
STEP_REPLAY_ACTIVE = STONES_ACTIVE or STEPPING_V3  # the stage-4/5 stone-map replay (STEP_REPLAY_SHARE)
INPUTS_701, NEAR_INPUTS_AT = 701, 701
INPUTS, PRIVILEGED = 706, 17
INPUTS_706, PRIVILEGED_706, LAYOUT_706 = 706, 17, 'goal-reach-706-v3'
# Onboard perception (2026-10-23, user: "the height maps are simulator ground truth; reality has none", docs/SENSOR_STUDENT_DESIGN_20261023.md).
# On: the actor's fine and coarse scans come from the onboard elevation map (onboard_map: four depth cameras, occlusion, noise, fusion,
# rolling memory) and ONBOARD_INPUTS known flags follow the 706 inputs; the goal estimate drifts; the critic keeps the ground truth: the
# ground-truth scans follow its 17 privileged inputs. A 706-input checkpoint widens through expand_onboard (zero columns, same actions).
ONBOARD_PERCEPTION = True
ONBOARD_INPUTS = 187+221
ONBOARD_REWARM_UPDATES = 50
# Mirror loss (2026-10-26, stage-7 2200 review): every formal mission bent right of the goal bearing (0.77-0.84 rad, flat stage 1 too) while
# routes and ground are left-right balanced, so the policy itself is handed. rsl_rl's mirror loss (loadshift_q.mirror) pulls the actor's mean
# action on the mirrored observation onto the mirror of its own mean action, with this weight, from the onboard layout on.
MIRROR_LOSS_COEFF = .05  # 1.0 collapsed the gait in 40 updates (body-contact ends 0.03 -> 0.58, 2257-2302); trainlog 121
MIRROR_SAMPLE = 8192  # rows of each PPO mini-batch the mirror loss uses (memory, 2026-10-26)
# Teacher-student distillation (DAgger, Miki 2022; 2026-10-26). For DISTILL_UPDATES updates after the switch to onboard perception the
# actor learns only by imitation: the ground-truth teacher (the switch checkpoint's own 706-input actor, fed the ground-truth scans) labels
# every state of the rollout and the student regresses its mean action onto the teacher's (DISTILL_EPOCHS x DISTILL_MINIBATCHES Adam steps at
# DISTILL_LR per update). The executed action is the teacher's with probability beta, 1 at the start, falling linearly to 0 over
# DISTILL_BETA_UPDATES, so early states stay on the teacher's distribution. PPO trains the critic meanwhile; the actor resumes PPO after.
DISTILL_UPDATES = 200
DISTILL_BETA_UPDATES = 60
DISTILL_EPOCHS, DISTILL_MINIBATCHES, DISTILL_LR = 4, 4, 5.e-4
# policy columns of the 706 layout that the onboard map replaces, and their ground-truth source in the privileged group (after payload 17)
FINE_COLUMNS, COARSE_COLUMNS = (48, 235), (240, 461)


# DAgger restart (trainlog 136, 2026-11-06, stage-8 1200 review). The only stage-8 imitation ran with the teacher executing every action
# (trainlog 133), so the student never met its own states; its first 94 PPO updates then cut validation supported stops 0.313 -> 0.107 and
# broke goal tracking on flat stage-1 ground. A checkpoint whose distillation is over (a record without this version) restarts it once as
# DAgger: the student executes (teacher with probability DAGGER_BETA0 falling to 0 over DAGGER_BETA_UPDATES), the teacher labels every
# state, for DAGGER_UPDATES updates on full stage ground (the validation's and the formal missions' ground). The actor takes no PPO step.
DAGGER_VERSION = "dagger-136"
DAGGER_UPDATES = 600
DAGGER_BETA0, DAGGER_BETA_UPDATES = .5, 20


def distill_schedule(distill=None):
    """(window, starting beta, beta updates) of a distillation record: DAgger for a dagger-136 record, else the onboard switch schedule."""
    if distill and distill.get("version") == DAGGER_VERSION:
        return DAGGER_UPDATES, DAGGER_BETA0, DAGGER_BETA_UPDATES
    return DISTILL_UPDATES, 1., DISTILL_BETA_UPDATES


def dagger_restart(distill):
    """trainlog 136: a recorded distillation of another version (the onboard switch's, over or not) restarts once as DAgger with the same
    teacher. A dagger-136 record, or no record, stays as it is."""
    if not distill or not distill.get("teacher") or distill.get("version") == DAGGER_VERSION:
        return distill
    return {"start": None, "teacher": distill["teacher"], "teacher_sha256": distill.get("teacher_sha256"), "version": DAGGER_VERSION,
            "previous": {k: distill.get(k) for k in ("start", "level", "done")}}


def carried_distill(distill, saved_level, level):
    """trainlog 137: the distillation record a checkpoint carries into training at `level`. A record saved at another stage is over
    (as distill_finished rules): it is marked done and neither runs nor restarts as DAgger. Alternative B restarts stage 8 from the
    stage-7 PPO student model_5400, whose record (start 2001, no level) would otherwise restart DAgger. A same-stage record goes to
    dagger_restart as before."""
    if not distill:
        return distill
    # trainlog 138 fix: the record's own level decides (a stage-8 checkpoint carries the stage-7 record marked done with level 6; comparing
    # the checkpoint's level restarted DAgger at 2016)
    recorded = distill.get("level", saved_level)
    if recorded is not None and int(recorded) != int(level):
        return {**distill, "done": True, "level": int(recorded)}
    return dagger_restart(distill)


def dagger_full_ground(distill):
    """True while a dagger-136 distillation is pending or running: training maps use the full stage ground (blend 1.0)."""
    return bool(distill) and distill.get("version") == DAGGER_VERSION and not distill.get("done")


def distill_beta(completed, start, distill=None):
    """Probability that the teacher's action is executed at `completed` (distillation started at `start`)."""
    _, beta0, updates = distill_schedule(distill)
    return min(beta0, max(0., beta0*(1.-(completed-start)/updates))) if updates > 0 else 0.


def distilling(completed, start, distill=None):
    # start <= completed: the stage-local count restarts at a promotion, so a start above the count belongs to an earlier stage (trainlog 133)
    window = distill_schedule(distill)[0]
    return start is not None and window > 0 and start <= completed < start+window


def distill_finished(distill, completed, level):
    """True when a recorded distillation can no longer run (trainlog 133, 2026-11-06). The stage-7 switch recorded start 2001 in the
    stage-local count; stage 8 restarted the count at 0, so distilling(0..1001, 2001) held and for 1001 stage-8 updates the frozen stage-7
    teacher executed every action while the actor learned only by imitation. A distillation is over once it was marked done, it began in
    another stage (its recorded level, or a start above the count), or its window has passed."""
    if not distill or distill.get("done"):
        return True
    start = distill.get("start")
    if start is None:
        return False
    if distill.get("level") is not None and distill["level"] != level:
        return True
    return not distilling(completed, start, distill)


def teacher_view(policy, privileged):
    """The student's policy observations with the onboard fine and coarse scans replaced by the ground truth (privileged columns after the
    17 payload inputs): what the ground-truth teacher saw in training."""
    view = policy.clone();(f0, f1), (c0, c1) = FINE_COLUMNS, COARSE_COLUMNS
    view[:, f0:f1] = privileged[:, PRIVILEGED_706:PRIVILEGED_706+(f1-f0)]
    view[:, c0:c1] = privileged[:, PRIVILEGED_706+(f1-f0):PRIVILEGED_706+(f1-f0)+(c1-c0)]
    return view
# Worlds per batch. 8192 for the 706 layout (nvidia-smi about 7.1 GB). Onboard perception adds about 0.72 MiB per world (rollout inputs
# 1114 + 1539, the map, sensing): 8192 worlds would need about 8.6 GB of the 8.2 GB GPU, and both 8192 launches ended in a hard power-off
# (2026-10-23, 2026-10-26). 5120 worlds measured 6.41 GB peak and about 5,000 transitions/s, CPU-bound (runs/experiments/onboard-envs-20261026).
NUM_ENVS_706, NUM_ENVS_ONBOARD = 8192, 5120
ONBOARD_PERIOD = 2  # control steps between depth sweeps: 25 Hz at 20 ms (a real elevation map updates at about 20 Hz)
if ONBOARD_PERCEPTION:
    LAYOUT, INPUTS, PRIVILEGED = 'goal-reach-1114-onboard-v1', INPUTS_706+ONBOARD_INPUTS, PRIVILEGED_706+ONBOARD_INPUTS
# Planned stepping (2026-10-28, user: "the robot cannot see the whole obstacle field from the start: plan a rough route at the start, then
# judge in real time where to put each foot, when to push and which joints; no detour along the easy outer path, no flailing until a foot
# happens to catch"). route_field replans on the onboard map (every PLAN_PERIOD steps, a 1/PLAN_PERIOD share of the worlds at a time); the
# actor reads PLAN_INPUTS after the onboard inputs: three waypoints of the route in the base yaw frame, per foot the planned foothold minus
# the foot (base yaw frame; the swinging foot keeps the foothold it lifted off for), and the four feasible flags. A touchdown of a foot that
# swung to a feasible foothold earns FOOTHOLD_WEIGHT x exp(-(error / FOOTHOLD_SIGMA_M)^2) (positive only: a signed score penalised the
# untrained 0.4 m touchdowns and would pay shuffling under MIN_SWING_S instead of stepping; DTC's tracking rewards are positive too).
# The footholds belong to the body STRIDE_TIME_S x speed ahead on the route (Raibert: the swing time plus half the stance time of a trot).
# LOADSHIFT_PLANNED=0 selects the 1114 layout (to replay the onboard baseline); a 1114-input checkpoint widens through expand_plan.
PLANNED_STEPPING = ONBOARD_PERCEPTION and _os.environ.get('LOADSHIFT_PLANNED', '1') == '1'  # default on since 2026-10-28 (0: the 1114 layout)
INPUTS_1114, LAYOUT_1114 = INPUTS_706+ONBOARD_INPUTS, 'goal-reach-1114-onboard-v1'
PLAN_INPUTS = 22
PLAN_SCALE_M = 1.
PLAN_PERIOD = 5
PLAN_CHUNK = 256  # 512 peaked at 7.57 GB with 5120 worlds (smoke 2026-10-28; the 1114 baseline 7.19 GB)
FOOTHOLD_WEIGHT = 1. if STONES_ACTIVE else 0. if STEPPING_V3 else .25  # 0.25 -> 1.0 on stone fields only (2026-11-09; see FOOTHOLD_PRECISE_SIGMA_M and the 2026-11-10 notes below); 0 under stepping-v3
# 0.08 -> 0.25 (s7 3600 review, 2026-10-28): touchdowns missed by 0.27-0.50 m (median about 0.35) scored exp(-(0.35/0.08)^2) ~ 0, so the
# term averaged 0.015 (2 % of the failure penalty) and gave no gradient toward the plan: all 14 formal missions walked 0.27-1.13 rad right
# of the route. At 0.25 m a 0.35 m miss scores 0.14 and the steepest slope sits at 0.18 m. Narrow it again once touchdowns gather near it.
FOOTHOLD_SIGMA_M = .25
STRIDE_TIME_S, STRIDE_MIN_M, STRIDE_MAX_M = .45, .1, .5
MIN_SWING_S = .1  # a contact gap shorter than this is a scuff, not a step: it neither scores nor freezes a new foothold (smoke 2026-10-28)
# Stepping (2026-11-09, terrain v14 stone fields, user: "it still does not judge where to step and place the foot"). In 32 runs the term paid
# 0.11-0.12 per second against a stuck end of -1.5 per second of episode: aiming never paid. (1) FOOTHOLD_WEIGHT 0.25 -> 1.0, and a touchdown
# within a few centimetres earns as much again (FOOTHOLD_PRECISE_SIGMA_M): the score rewards a foot placed on the hold, not one near it.
# (2) Only a real step scores: the foot must land at least MIN_STEP_M from where it lifted off, so stepping in place under a slow body (the
# footholds are STRIDE_MIN_M ahead) cannot farm the term. (3) A foot that slides while loaded pays FOOT_SLIP_WEIGHT per (m/s) per second:
# scuffing along a face until it catches costs, a placed foot does not slide.
# 2026-11-10 (s8 3200 review, trainlog 142): withdrawn outside the stone-field variants. In 489 updates the policy did not follow the plan
# (formal touchdowns within 5 cm 0.032, corr(step length, commanded length) 0.20, heading 38 deg off the route), stage-8 validation stops
# fell 0.225 -> 0.145 and safety failures rose 0.139 -> 0.203. The terms below are the 2026-11-08 values unless STONES_ACTIVE.
FOOTHOLD_PRECISE_SIGMA_M = .06
FOOTHOLD_PRECISE_SHARE = 1. if STONES_ACTIVE else 0.
MIN_STEP_M = .08 if STONES_ACTIVE else 0.
FOOT_SLIP_WEIGHT = .5 if STONES_ACTIVE else 0.
# Stepping-v3 (terrain v16, 2026-11-10, user: "like climbing: perceive the surroundings, decide which foot goes where, then place it; not
# flailing until a run gets lucky"). The planner target above is a method the policy could not follow (it ignores the gait phase and the
# foot; trainlog 142), so its weight is 0 here. Instead every placement is judged by its outcome on the real ground (touchdown_quality):
# (1) a touchdown pays TOUCHDOWN_BAD_WEIGHT x its badness (1: on a rim or in a hole), once per landed swing (MIN_SWING_S), so a foot that
# chose a hold pays nothing and stepping in place on good ground neither pays nor earns; (2) a foot whose contact pushes sideways into a face
# (|F_xy| > STUMBLE_RATIO |F_z|, above STUMBLE_MIN_N) pays STUMBLE_WEIGHT per second: kicking a stone or a rock face until it catches.
# The slope of the ground is not judged (no placement avoids a 32 deg hill). The actor sees nothing new: its 0.1 m onboard scan already
# covers every foot's reach (x -0.8..0.8 m, y -0.5..0.5 m); the critic sees the ground truth as before.
# Weights: CPU check 2026-11-10 (touchdown_quality-v1), 23-26 % of stage-8 ground (rims 19-20 %), 17-20 % of stage 7 and 83-89 % of a
# stone band are bad cells; the gaps are bad everywhere. At about 8 touchdowns per second a robot placing its feet blind on stage 8 pays
# 0.3 x 8 x 0.25 = 0.6 per second (the time cost is 1 per second; at 0.5 it would be 1.0 and walking slower would pay): a clear gradient,
# and one avoided bad landing is worth 0.3 against about 1.0 of progress per 0.25 m step. On a band a blind foot also falls in.
# Halved at stage-8 4000 (trainlog 144, 2026-11-11): the stage-8 validation safety rose 0.196 -> 0.235 (trainlog 143 falsification 1) while
# its touchdowns per episode fell 204 -> 184 and start stalls rose 0.0035 -> 0.032: the policy stepped less instead of choosing holds.
TOUCHDOWN_BAD_WEIGHT = .15 if STEPPING_V3 else 0.
STUMBLE_WEIGHT = .25 if STEPPING_V3 else 0.
STUMBLE_RATIO, STUMBLE_MIN_N = 2., 5.
if PLANNED_STEPPING:
    LAYOUT, INPUTS = 'goal-reach-1136-plan-v1', INPUTS_1114+PLAN_INPUTS


def plan_inputs(waypoints, targets, feasible):
    """The PLAN_INPUTS: waypoints [E, 3, 2] and foothold-minus-foot targets [E, 4, 3] in the base yaw frame over PLAN_SCALE_M clipped to
    +-2, then the four feasible flags."""
    return torch.cat(((waypoints/PLAN_SCALE_M).clamp(-2., 2.).flatten(1), (targets/PLAN_SCALE_M).clamp(-2., 2.).flatten(1), feasible.float()), -1)


def foothold_score(error):
    """Touchdown score in 0..1 + FOOTHOLD_PRECISE_SHARE from the distance [m] between the foot and the foothold it swung to: a broad term
    (FOOTHOLD_SIGMA_M, a gradient from far misses) plus a precise one (FOOTHOLD_PRECISE_SIGMA_M, the foot on the hold)."""
    return torch.exp(-(error/FOOTHOLD_SIGMA_M).square())+FOOTHOLD_PRECISE_SHARE*torch.exp(-(error/FOOTHOLD_PRECISE_SIGMA_M).square())


# Route heading (s7 3800 review, 2026-10-29, trainlog 124): every formal mission since 5-3400 kept the goal about 1 rad to the left and
# arced 2-5 m right of the line (s7 200..3800, all but 2000: 13-14 of 14), because the progress rate saturates at PROGRESS_CAP and
# 1.6 m/s x cos(1 rad) still reaches it. The planned footholds lie along the route, so the error grew with the route bearing: 0.19 m at
# 0..0.2 rad, 0.45 m at 1..1.5 rad (3800 formal, 1498 touchdowns). A walking robot pays ROUTE_HEADING_WEIGHT x (cos - 1) x
# min(speed / PROGRESS_CAP, 1) per second, the cosine between its horizontal motion and the route heading 0.8 m ahead: 0 on the route,
# -0.69 /s at 1 rad and 1.6 m/s. A penalty, not a bonus, so moving earns nothing by itself; no speed threshold to creep under.
# Unlike trainlog 116 (withdrawn) the progress term stays as it was and the heading comes from the onboard route, not the geodesic descent.
# WITHDRAWN at s7 4263 (4200 review, trainlog 125): 1.5 -> 0. In 253 updates the travel-route error fell only 1.146 -> 1.087 rad and every
# formal mission of 4000 and 4200 (27 of 27, flat stage 1 too) still walked right of the route, while the validation batches lost safety
# (3800 / 4000 / 4200: falls 0.068 / 0.069 / 0.086, body contact 0.164 / 0.160 / 0.188, arrival 0.663 / 0.649 / 0.635). The goal and
# route inputs are exact and the cameras, cross slopes and mission layouts are balanced: the policy itself is handed (as at 2200, trainlog
# 120-121). The heading point is the route 0.5 m ahead (route_field), not 0.8 m as written above.
ROUTE_HEADING_WEIGHT = 0.
ROUTE_HEADING_NEAR_M = .5  # off within this distance of the goal: the stop and the docking own the last half metre


def route_heading_score(velocity, heading):
    """Per world, (cos - 1) x min(speed / PROGRESS_CAP, 1) in -2..0 from the horizontal velocity [E, 2] (world) and the route heading [E]
    (world yaw, rad)."""
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    along = velocity[:, 0]*torch.cos(heading)+velocity[:, 1]*torch.sin(heading)
    cosine = torch.where(speed > 1e-6, along/speed.clamp_min(1e-6), torch.ones_like(speed))
    return (cosine-1.)*torch.clamp(speed/PROGRESS_CAP, max=1.)


def stride_ahead(speed):
    """How far ahead on the route the body of the next footholds stands [m], from the horizontal speed [m/s]."""
    return (speed*STRIDE_TIME_S).clamp(STRIDE_MIN_M, STRIDE_MAX_M)


def pad_partner(actor_state, width):
    """A frozen partner or teacher actor (706 or 1114 inputs) run on a learner's observations of `width` inputs: zero columns at the end of
    its first weight (the onboard flags, then the planned route and footholds), so its actions are its own. Other widths come back unchanged
    (the caller's shape check rejects them). `actor_state` is not modified. 2026-10-28: the s7 3600 validation crashed on the 1136 layout."""
    first = actor_state.get('mlp.0.weight')
    if first is None or first.shape[1] not in (INPUTS_706, INPUTS_1114) or first.shape[1] >= width:return actor_state
    return {**actor_state, 'mlp.0.weight':torch.cat((first, first.new_zeros(first.shape[0], width-first.shape[1])), 1)}


def expand_plan(saved):
    """A 1114-input onboard checkpoint widened to the planned-stepping layout with the same actions and values: the actor's first weight gets
    PLAN_INPUTS zero columns at its end; the critic's (1114 policy inputs, then PRIVILEGED) gets them after the policy inputs. Adam moments
    padded as in expand_near_goal. `saved` is not modified."""
    import copy
    if not PLANNED_STEPPING:raise ValueError('expand_plan needs PLANNED_STEPPING')
    actor, critic = saved['actor_state_dict']['mlp.0.weight'], saved['critic_state_dict']['mlp.0.weight']
    if actor.shape[1] != INPUTS_1114 or critic.shape[1] != INPUTS_1114+PRIVILEGED:raise ValueError(f'Expected {INPUTS_1114}/{INPUTS_1114+PRIVILEGED} inputs, got {actor.shape[1]}/{critic.shape[1]}')
    order = [('actor_state_dict', k) for k in saved['actor_state_dict']]+[('critic_state_dict', k) for k in saved['critic_state_dict']]
    state = saved['optimizer_state_dict'].get('state', {})
    def widen(tensor, fill):
        pad = fill(tensor).expand(tensor.shape[0], PLAN_INPUTS) if fill else tensor.new_zeros(tensor.shape[0], PLAN_INPUTS)
        return torch.cat((tensor[:, :INPUTS_1114], pad, tensor[:, INPUTS_1114:]), 1)
    row_mean = lambda tensor:tensor.mean(1, keepdim=True)
    expanded = copy.deepcopy(saved)
    for kind in ('actor_state_dict', 'critic_state_dict'):
        expanded[kind]['mlp.0.weight'] = widen(saved[kind]['mlp.0.weight'], None)
        index = order.index((kind, 'mlp.0.weight'))
        if index in state:
            moments = expanded['optimizer_state_dict']['state'][index]
            moments['exp_avg'] = widen(saved['optimizer_state_dict']['state'][index]['exp_avg'], None)
            moments['exp_avg_sq'] = widen(saved['optimizer_state_dict']['state'][index]['exp_avg_sq'], row_mean)
    infos = dict(expanded.get('infos') or {})
    infos['observation_layout'] = LAYOUT;infos['plan_upgrade'] = {'from': LAYOUT_1114, 'to': LAYOUT, 'added': PLAN_INPUTS}
    expanded['infos'] = infos
    return expanded
NUM_ENVS = NUM_ENVS_ONBOARD if ONBOARD_PERCEPTION else NUM_ENVS_706
# planned stepping on terrain v13: 5120 worlds held 7.44 GB (the 1114 baseline 7.06 GB, the guard 7.4 GB); 512 fewer worlds free about 0.37 GB
# The November 19 device-wide 7 GB budget uses a smaller GPU batch.
NUM_ENVS_PLANNED = 2048
if PLANNED_STEPPING:NUM_ENVS = NUM_ENVS_PLANNED
INPUTS_704 = 704
WIDENABLE = (INPUTS_701, INPUTS_704)
CRITERIA=json.loads(Path(__file__).with_name('criteria.json').read_text(encoding='utf-8'))['tasks'][CONTRACT]
RADIUS=CRITERIA['gating']['goal_radius_m']
STOP_RADIUS=RADIUS  # v4: the model's supported stop counts anywhere inside the destination circle (formal missions)
# Training only (goal-reach-v6, 2026-10-13, 3rd-stage 2800): the supported stop, the stance reward, the arrival and the settle start are judged
# inside this radius. Training stops were spread over the whole 0.25 m circle (median 0.125 m, p95 0.238 m), so the deterministic policy stood at its
# edge and 6 of 6 formal stops sat at 0.242 m or more. The formal radius and the success rule stay 0.25 m.
# goal-reach-v7 (2026-10-13, 3rd-stage 2960) withdraws the 0.15 m: the dwell timer still started at the 0.25 m circle, so 40-49 % of the training
# episodes ended by dwell and the training success fell from 0.90 to 0.41-0.59 in 2850..2960. The edge stop is addressed by the graded arrival
# bonus (arrival_quality) instead: training and formal missions judge the stop inside the same 0.25 m circle again.
TRAIN_STOP_RADIUS=RADIUS
# Stable stop (2026-10-13): brake no harder than the cargo tolerates. The formal tray friction is 0.08, so a deceleration above
# 0.08 x 9.81 = 0.78 m/s^2 slides the cargo; 29 formal stops at stage-3 1400-2200 braked at 4.2 m/s^2 (median) and slid it 0.20 m.
BRAKE_DECEL=.08*9.81
BRAKE_ZONE_M=2.  # the braking curve applies within 2 m of the goal (v_max(2 m) = 1.77 m/s), so the terrain run is untouched


def brake_excess(speed, distance):
    """Horizontal speed (m/s) above the braking curve sqrt(2 a d) to the goal centre, inside BRAKE_ZONE_M; 0 elsewhere."""
    limit = (2.*BRAKE_DECEL*distance.clamp_min(0.)).sqrt()
    return (speed-limit).clamp_min(0.)*(distance<BRAKE_ZONE_M)


def stop_radius(evaluation):
    """Radius of the supported stop: the 0.25 m destination circle in a formal mission, TRAIN_STOP_RADIUS in training."""
    return STOP_RADIUS if evaluation else TRAIN_STOP_RADIUS


ARRIVAL_SPEED=CRITERIA['gating']['horizontal_speed_mps_below']
V1_ARRIVAL_SPEED=.3  # goal-reach-v1 evidence: arrival at < 0.3 m/s, docking only a diagnostic
LOWER_S=CRITERIA['scripted_docking']['lowering_s'];LOWER_WAIT_S=CRITERIA['scripted_docking']['lowering_wait_s']
# Training only, not a gate (2026-10-12, stage 3 814): a world that entered the goal circle ends DWELL_S later unless the supported stop
# qualified. Without it, 699..814 worlds trotted in the circle until the deadline: those episodes ran 1400..2000 steps (v1: mean 210).
DWELL_S=3.  # v10 had 5 s (withdrawn)
# goal-reach-v10 (conductor, 3rd-stage 3445; the user's option "learn to stop in the proper stance"). Training qualifies the supported stop
# only with the mean foot offset from the nominal stance at most stop_stance_target(completed updates). The settle phase never moved a foot
# (formal 3000-3400: 0-10 mm): before the stop the policy must stand still, after it the policy had to step, and its inputs cannot tell the two
# apart (0.16 s of history, no arrival flag), so it stood still. Scripted fixes fell on the GPU (crawl 2/2 and v2 3/3, official policy stand,
# wider lowering). With the stance in the stop itself one consistent goal remains: arrive, place the feet under the body, stand still.
# The target starts at STOP_STANCE_START (training stops: median 0.224 m at v8, 0.262 m at v9) and falls by STOP_STANCE_STEP every
# STOP_STANCE_EVERY completed updates after STOP_STANCE_FROM, down to STOP_STANCE_FLOOR. Formal missions keep the v4 success rule.
# WITHDRAWN at 3rd-stage 3522: with the stance required for the stop, training success fell 0.85 -> 0.57-0.63, dwell 0.08 -> 0.24 and body
# contact rose to 0.050-0.055 (the loaded policy's own stance is about 5 rad from q_default; forcing the nominal one destabilised it).
# The schedule stays for reading v10 rows only.
STOP_STANCE_START=.30
STOP_STANCE_STEP=.02
STOP_STANCE_EVERY=50
STOP_STANCE_FROM=3445
STOP_STANCE_FLOOR=.12


# goal-reach-v12 (user 2026-10-14: "the model learns everything; the main goal first, then the detailed motions"). The scripted lowering is
# gone: its foot-fixed descent from the policy's mid-stride stop laid the legs out flat or fell in every formal mission of 3200-3800 (belly
# hold 0 of 20). The policy keeps control after the supported stop and lowers itself: the legacy delivery task's learned docking (dock
# potential = fold pose + belly height, model_8500 held 4 of 4) pays DOCK_PROGRESS_WEIGHT, the verified 1 s belly hold (docking phase 4)
# pays DOCK_BONUS and ends the episode, and DOCK_TIME_S after the stop without it the episode ends with neither. The formal success is
# the supported stop plus the verified belly hold (numeric_success, as v2 required it).
LEARNED_DOCKING=True
DOCK_TIME_S=6.
DOCK_BONUS=300.  # v12b (3992): 200 -> 300, the delivery is the largest reward
# v12b (conductor, 3992; user: "check for entrenched thinking, judge the rewards against the main goal"). After 28 updates of v12 no world
# docked, 64 % of the episodes ended by dock_timeout and the docking shaping summed to -1.35 per episode while the stop bonus paid +1.04: the
# intermediate stop was still the largest sure reward and not delivering after it cost nothing. The stop bonus falls to STOP_BONUS_V12 (x the
# v7 quality), and both ways of not delivering inside the circle (dwell without a stop, dock_timeout after it) pay -UNDELIVERED_PENALTY, so
# delivered (+20 + 300) > stopped only (+20 - 50) > never stopped in the circle (-50) > fall (-200).
STOP_BONUS_V12=20.
UNDELIVERED_PENALTY=50.
DOCK_PROGRESS_WEIGHT=50.  # v12c: 8 -> 50 on a pure potential (the total over a full descent is at most 50)
# v12c (conductor, 4000 review): the legacy docking_progress charged -0.25/s and the fold deficits (about 1.06 standing) every step of the
# docking phase, about -10/s at weight 8, while its fold potential exp(-2 err) is ~0.005 standing: no gradient toward folding and a phase
# worse than never qualifying the stop (training 3963-4000: docked 0 of 10,105, folding 0 %, shaping -1.35..-1.79 per episode). v12c pays only
# the change of a potential Phi = (fold + height)/2: fold = exp(-DOCK_FOLD_WIDTH x mean squared error to the fold pose, default x 3.6),
# height = isaac.delivery.height_potential (peak at the 0.08 m belly clearance); plus DOCK_HOLD_RATE per second while the hold runs (phase 3)
# and a tilt cost DOCK_TILT_WEIGHT x (tilt / 12.5 deg)^2 per second in the docking phase.
DOCK_FOLD_WIDTH=4.  # 5200: 0.5 -> 4 (the fold potential paid 0.896 at 70 % of the fold)
# v12d (conductor, 4085): v12c paid folding, but no world folded in 55 updates (docked 0, docking shaping -0.10..-0.20 = tilt cost only,
# dwell 0.07 -> 0.23): a docking attempt only follows a 5..8 m rough mission and a qualified stop, so few worlds ever reach the phase to
# explore folding. Training draws the legacy 0 m practice start again (learning_strategy.ZERO_FRACTION = 25 %): the goal is the spawn
# point, the stop qualifies at once and the episode is a docking exercise. Its rows are kind "zero", outside the full-mission statistics.
# Formal missions stay full missions (evaluation).
DOCK_PRACTICE=True
# v12e (conductor, 4140): with the 0 m practice no world folded either (docked 0, docking shaping -0.12..-0.16, dwell 0.31). The fold pose
# (HFE, KFE at 3.6 x default) is 2..4 action units from a stance and the action noise is about 0.36: exploration does not find it, and the
# legacy learned docking needed thousands of updates. A reference motion guides it (motion imitation, DeepMimic style): from the joint angles
# at the qualified stop, the HFE and KFE targets move to the fold pose and HAA to its default over DOCK_TEACH_S (smoothstep); the policy is paid
# DOCK_IMITATION_RATE x exp(-mean squared joint error / DOCK_IMITATION_SIGMA) per second in the docking phase. Standing still loses the reward
# as the reference moves on, so following it pays. The policy still drives every joint; the tilt cost and the hold bonus stay.
DOCK_TEACH_S=3.
DOCK_IMITATION_RATE=10.
DOCK_IMITATION_SIGMA=.15  # 5200: .5 -> .15; v12f: .05 -> .5. At .05 a still stance earned 0.83 at +0.5 s, 0.09 at +1 s and ~0 from +1.5 s (mse 0.45): no gradient
# toward the fold once the reference moved on; training dock_imitation stayed 0.03-0.05 per step (4170-4199).
# v12f: the 0 m practice starts in the docking phase (DOCK_PRACTICE_PHASE): the world spawns standing at the goal with the stop already
# qualified (reference start = the spawn joints). In 4180-4199 only 6.8 % of the 0 m starts qualified a stop within DWELL_S (2,548 episodes,
# median end 3.02 s, dwell), so the practice never reached the docking phase it was added for.
DOCK_PRACTICE_PHASE=True
# v12g (conductor, 4259): the legacy fold-rate limiter (isaac.delivery.limit_lower_folding, 1.5 rad/s in the docking phase) is off. With the 0 m
# practice in the docking phase from the spawn, the policy walked as before and the limiter cut every fold-direction action step while letting
# extension through: 77.5 % of the 0 m starts tipped over (tilt > 45 deg, median 2.38 s, 0.74 m from the spawn; 4240-4259, 2,550 episodes),
# while full missions, which reach the phase standing still, kept 0.034. The limiter edited the policy's own actions; the tilt cost and the
# failure end stay.
DOCK_FOLD_LIMIT=False
# v12h (conductor, 4290): the two docking-phase inputs are scaled by DOCK_INPUT_SCALE. They joined as zero columns and Adam at LR 1e-4 moves a
# weight about the same amount whatever the input, so after 39 updates the stop-flag column of the actor's first layer had a norm of 0.043
# (median input column 0.60, joint-position columns 5.1; interrupt_4259.pt): the policy still could not act differently after the stop. A
# scale of 10 makes the same weight steps move the hidden layer ten times as far; observations are not normalised (obs_normalization False).
DOCK_INPUT_SCALE=10.
# v12i (conductor, 4340, user on the 4200 trial 5 video): the policy brakes from 0.95-1.56 m/s inside 1 m of the goal (2.97-4.41 m/s^2, the
# cargo curve allows 0.78) by throwing its legs wide (5.6 s: tilt 16 deg, one foot down, stance offset 0.17 -> 0.31 m) and freezes in that
# pose; no reward asked for a normal stance after the stop (v9/v10 withdrawn, the v12b stop bonus 20 left only +-8 for the stance quality).
# The reference first returns every joint to the default stance (DOCK_STAND_S), then folds; the braking cost goes 5 -> BRAKING_WEIGHT.
DOCK_STAND_S=1.
BRAKING_WEIGHT=15.
# v12j (conductor, 4400 review): the v12c docking potential paid belly height however it was reached, and spreading the legs lowers the base
# from about 0.38-0.42 m to 0.28 m clearance without any fold. The policy learned it: 0 m practice starts spawn in the default stance and still
# ended with a mean foot offset of 0.27 m (4388-4399, 685 episodes); every 4400 formal stop stood splayed (offset 0.23-0.28 m, frames). The
# height term now counts only with the feet under the body: x exp(-(stance offset / DOCK_STANCE_WIDTH)^2). A proper fold moves the feet about
# 0.04 m horizontally; 0.27 m keeps 4 % of the height term. Stepping back under the body after a splayed stop now raises the potential.
DOCK_STANCE_WIDTH=.12
STOP_BANK_SIZE=20000  # dock skill: real full-mission stop poses kept for the docking-skill start states
# Docking skill (conductor, 2026-10-14, user: research and rebuild the training): one policy did not learn the fold in 4031-4800 (docked 0 in
# every formal review 4000-4800 and every training window) while locomotion and the stop reached 0.8-0.9. No ANYmal work found trains locomotion
# and a posture transition in one policy from scratch; the working designs train a separate skill policy and switch on a rule (Lee, Hwangbo,
# Hutter 2019, ANYmal recovery controller with a behaviour selector; Hoeller et al. 2024 ANYmal parkour, frozen skill policies), and DeepMimic
# (Peng 2018) needed reference state initialisation to learn hard motions. Training now runs only the docking skill: every world starts at its
# goal with the stop qualified, from a real stop pose of the locomotion policy (DOCK_SKILL_MIX[0], stop-states.pt), a point of the reference
# (DOCK_SKILL_MIX[1]) or a noisy default stance (rest), the base placed by dock_skill.stand_height + DOCK_SKILL_LIFT. The locomotion policy is
# frozen (DOCK_SKILL_APPROACH); formal missions run it until the qualified stop and the docking-skill policy after it.
TRAIN_SKILL='approach'  # 2026-10-15 user: terrain first. # 'dock': the docking-skill policy trains (below); 'approach': the locomotion policy fine-tunes its braking and stop pose
DOCK_SKILL=TRAIN_SKILL=='dock'  # 2026-10-14: stop-states.pt (8,715 real stops, policy 4805-4836) and approach.pt (interrupt_4836) are in place
DOCK_SKILL_MIX=(.7,.2)
DOCK_SKILL_LIFT=.02
DOCK_SKILL_BANK='runs/delivery/goal-reach-20261011/dock-skill/stop-states.pt'
DOCK_SKILL_APPROACH='runs/delivery/goal-reach-20261011/dock-skill/approach.pt'
# Dock skill start offset (conductor, 5000 review): the training started every world on its goal centre, but formal stops qualify 0.10-0.25 m
# off centre; at 5000 four of six missions drifted out of the 0.25 m circle while folding (final 0.28-0.42 m). The goal is now placed
# uniformly 0..DOCK_SKILL_OFFSET_M from the start in a random direction.
DOCK_SKILL_OFFSET_M=.22
# Dock skill, keep the circle (conductor, 5000 review): the training also drifted while gathering the legs (39 % of the episodes ended outside
# the 0.25 m circle, 4976-4995) and nothing in the docking potential cared. The height term now also needs the base inside the circle:
# x exp(-(max(0, distance - DOCK_INSIDE_FREE_M) / DOCK_INSIDE_WIDTH_M)^2), so leaving the circle while lowering loses the potential.
DOCK_INSIDE_FREE_M=.15
DOCK_INSIDE_WIDTH_M=.07
# Dock skill, sharpen the last stretch (conductor, 5200 review): the docking policy folds to about 70 % of the target (HFE 0.65-0.84, KFE
# 1.5-1.9 rad) and stops at 0.13-0.18 m belly clearance, where the wide kernels already pay 75-90 % of their maximum (height 0.885 at 0.15 m,
# fold 0.896, imitation 0.75), while the hold bonus needs 0.10 m. The potential gets a sharp height term exp(-((clearance - 0.08) / 0.05)^2)
# (0.15 m: 0.14, 0.10 m: 0.85), the fold kernel narrows (DOCK_FOLD_WIDTH 0.5 -> 4) and the imitation sigma 0.5 -> 0.15.
DOCK_SHARP_HEIGHT_M=.03  # 6000 validation: .05 -> .03 (0.103 m paid 0.81 of the peak, 0.09 m 0.96: no pull through the last 3 mm)
# Dock skill, ready pose (conductor, 6000 validation batch, 8,192 full missions): stop 85.3 %, delivered 23.6 %; 5,058 stopped worlds stood
# still (0.007 m/s, 0.03 rad/s) at a median belly clearance of 0.103 m, 25 % at or under 0.10 m (light cargo worse: 19 % delivered at 5-10 kg,
# 35 % at 20-25 kg). The +300 hold bonus never fires in training (action noise breaks the 1 s stillness), so nothing paid the last
# millimetres. Every pose clause of the hold except stillness pays DOCK_READY_RATE per second: folded (HFE >= 0.85, KFE >= 1.7), belly
# clearance -0.005..0.10 m, inside the circle, 3+ feet down.
DOCK_READY_RATE=10.
# Dock skill, exploration noise (conductor, 6112, user: "stuck at stage 3"): the 1 s hold needs < 0.05 m/s and < 0.2 rad/s, and the training
# action noise (std 0.23-0.34, 4-13x the deterministic action change) broke it in every training episode: docked 0 of about 900,000 training
# episodes 4837-6112 while the deterministic formal missions held 2-4 of 6. The +300 hold bonus never reached PPO. The docking policy's
# action std is clamped to DOCK_SKILL_STD_MAX before every update, so the hold can happen in training and its bonus trains the policy.
DOCK_SKILL_STD_MAX=.1
# Approach skill, exploration noise (stage-4 1000 review, 2026-10-16): 82 % of the validation stalls and 63 % of the safety failures come from
# tiles whose near wall end is within 0.8 m of the tile edge (131 of 529). The deterministic policy walks to the blocked gap and stands
# (validation success 0.42-0.50 on those tiles), while the noisy training policy (action std 0.32-0.60) gets out of it (training success
# 0.73-0.82 on the same tile class): PPO rarely sees the stall the deployed policy makes. The approach policy's action std is clamped to
# APPROACH_STD_MAX before every update so that training meets the deterministic behaviour more closely, as DOCK_SKILL_STD_MAX did for docking.
# Stage-7 5000 review (2026-11-02, trainlog 127): 0.3 -> 0.2. The std sat at the 0.3 cap from 3600 on; twice in a row (3800 -> 4800, and
# 3800 -> 5000 after the rollback) the noisy training batch stayed flat while the deterministic validation drifted (falls 0.076 -> 0.099,
# swing apex 0.138 -> 0.161 m in 200 updates).
# Stage-8 7600 review (2026-11-22, trainlog 149): 0.2 -> 0.1, the docking value. On the same 8000 batch the deterministic policy stands at
# the start when the goal is behind (start freeze 0.090, 0.598 for goal bearings over 135 deg) while std-0.2 actions never freeze (0.001)
# but fail on safety 2.5x as often (0.282 vs 0.113): PPO never meets the freeze and learns mostly from noise-made falls.
APPROACH_STD_MAX=.1
# Stage-7 5200 review (2026-11-03, trainlog 128): the goal-reach learning rate 1e-4 -> 2.5e-5 (the legacy delivery profile keeps 1e-4).
# The 3800 policy falls 0.068-0.076 in three validation draws, and every run continued from it drifts toward 0.10 (4800 after 1000
# updates, 5000 and 5200 after 200) while the noisy training batch stays flat. A quarter step slows the drift (a mitigation, not the cause)
# so a boundary near 3800 can be promoted. delivery_workflow.task_profile puts it in the frozen profile; a restart records it with --profile-change.
# Stage-8 start (2026-11-03, trainlog 129): back to 1e-4. Stage 8 ran 120 updates at 2.5e-5 with mission success 0.16-0.19 and no rise (stage 7
# rose 0.34 -> 0.48 in its first 150 updates at 1e-4); stuck ends 0.38-0.56. It did not stop the drift either (5400 -> 5600 falls 0.068 -> 0.095).
LEARNING_RATE=1e-4
# Discount of the approach policy (stage-7 400 review, 2026-10-22, trainlog 114). gamma .99 at the 20 ms control step sees about 2 s:
# the 8 s stuck cost (-138) weighs -2.5 and an arrival 6 s away (+100) +4.9, while a fall now costs the full -200. On the stage-7 slopes
# (worlds that kept moving failed 0.050..0.068/s, 3..6x the break-even rate) standing still became the better bet: validation stalls
# 0.143 -> 0.159, training stuck ends 0.13..0.25, the deterministic policy froze for 25..43 s. .995 (about 4 s) lets the stuck cost and
# the arrival reach the value. The value scale changes, so the critic alone trains for GAMMA_REWARM_UPDATES after the switch.
APPROACH_GAMMA=.995
GAMMA_REWARM_UPDATES=20


def ppo_gamma():
    """PPO discount of this run: APPROACH_GAMMA for the approach skill, the shared .99 otherwise (dock skill, legacy)."""
    return APPROACH_GAMMA if APPROACH_SKILL else .99
# Stage gate (user decision 2026-10-15, after "this training looks like it is only about the belly"): the terrain is the first priority, and
# requiring the 1 s belly hold for every stage promotion had stopped all terrain learning since 4836 (docking-only training 4837-6200). Stage
# promotion is judged on the transport: the supported stop inside the circle with no fall or cargo loss (stop_success). The belly hold is a
# separate track: every review measures it with the frozen docking policy, it is re-trained briefly per stage, and the final stage must
# reach it. STAGE_GATE_DOCKING False selects this rule.
STAGE_GATE_DOCKING=False
DOCK_SKILL_POLICY='runs/delivery/goal-reach-20261011/dock-skill/dock.pt'  # the frozen docking policy that runs after the stop while the approach trains
# Dock skill, keep still (conductor, 5400 review): all six formal missions folded (HFE 0.98-1.07, KFE 2.06-2.20 rad) and lowered the belly to
# 0.072-0.094 m inside the circle, but the body kept moving (0.11-0.15 m/s, 0.5-1.1 rad/s; the hold needs < 0.05 m/s and < 0.2 rad/s), so the
# 1 s hold never ran (longest 0.1 s). Once the belly is low (clearance <= DOCK_STILL_CLEARANCE_M) the docking phase pays
# DOCK_STILL_RATE x exp(-(speed / 0.05)^2) x exp(-(angular speed / 0.2)^2) per second.
DOCK_STILL_RATE=20.
DOCK_STILL_CLEARANCE_M=.10  # 5800: .12 -> .10. Standing still at 0.10-0.12 m was paid too: training clearance <= 0.10 fell 89 -> 83 % (5701-5796),
# median 0.0898 -> 0.0928 m, and two of four formal successes held with under 1 mm to spare.
# 5400 numeric review: the deterministic policy's actions oscillate at 3-4 Hz with the belly low (0.33-0.49 per step, 0.001-0.005 in the
# missions that stood still at 5200), bouncing the base (vertical RMS 0.065-0.098 m/s) and rolling it (0.34-0.72 rad/s). With the belly low
# the action change also costs DOCK_CALM_WEIGHT x sum (a_t - a_t-1)^2 per second (the gait-wide action_rate_l2 is -0.01).
DOCK_CALM_WEIGHT=2.
# Approach skill (conductor, 2026-10-15, user: the braking and the splayed stop are not "unresolved", fix them): the frozen locomotion
# policy (approach.pt, 4836) brakes at 4.0-4.8 m/s^2 inside 0.5 m (cargo curve 0.78) and stops with the feet 0.26-0.31 m off the stance in
# every formal mission 5000-5200; the docking policy tidies afterwards, but the user's detail goal is a gentle stop on an even stance. With
# TRAIN_SKILL 'approach' only the locomotion policy trains, on full missions only: the episode ends APPROACH_HOLD_S after the qualified stop,
# the stop bonus APPROACH_STOP_BONUS pays mostly for the stance (approach_quality), a stand reward pays a still, tidy stance after the stop,
# and the braking curve costs APPROACH_BRAKING_WEIGHT per m/s over it (15 left 1.4 m/s at 0.5 m at about -8/s for half a second).
APPROACH_SKILL=TRAIN_SKILL=='approach'
APPROACH_HOLD_S=1.
APPROACH_STOP_BONUS=100.
APPROACH_STAND_RATE=20.
APPROACH_BRAKING_WEIGHT=60.
APPROACH_STANCE_WIDTH=.12
# Standard pose at the goal (user 2026-10-16: "make the stop pose the standard pose"; "why are you trapped in your own criteria"). The target
# is the end state itself: at the goal the robot stands in the default pose. Within GOAL_POSE_ZONE_M of the goal the approach policy is paid
# GOAL_POSE_RATE per second for standing there in the default pose: 3+ feet down x exp(-(speed / 0.1)^2) x standard_pose, where standard_pose =
# exp(-(foot offset / GOAL_POSE_OFFSET_SCALE)^2) x exp(-(mean squared joint error to the default / GOAL_POSE_SIGMA)). The stop bonus uses the same
# standard_pose.
# Stage-4 400 review (2026-10-16): the first widths (0.12 m, 0.02 rad^2) gave no signal. The 8 formal stops had a foot offset of 0.20-0.26 m and a
# joint error of 0.235-0.315 rad^2 (about 0.5 rad RMS per joint), where the kernel was 1e-9 to 3e-7, so no pose was better than another. The widths
# are now set from those stops: the stops measured score about 0.15, the default pose 1, and every step toward it pays. The zone is the stop
# circle: a wide kernel paid outside it could pay loitering next to the circle instead of stopping.
GOAL_POSE_ZONE_M=RADIUS
# Earlier-stage replay (stage-4 800 review, 2026-10-16): a replay batch switches the whole batch to an earlier stage, and a map lives until every
# world has ended its first mission (about 50-80 updates). 622-715 trained about 90 updates on stage-1 batches only (no obstacles); back on
# stage 4 the training safety failure rose to 0.585 and the validation supported stop fell 0.839 -> 0.775 (trench crossings collapsed). The
# goal-reach training keeps the learner's stage; the formal sweeps still test every earlier stage at each 200n review.
REPLAY_SHARE=0.
# Stepping replay (2026-11-09, terrain v14). A stone field needs ground of at most crossings.STONE_GROUND_MAX_DEG (25 deg) under it: every
# stage-8 tile and 8 of 10 stage-6 tiles are steeper (CPU check), so the stage-8 batches carry no field and teach no aiming. From stage 6
# on, STEP_REPLAY_SHARE of the training maps are built on a stage of STEP_REPLAY_STAGES (stage-4/5 ground: every field kept, 22/22 planner
# walks crossed them); the rest stay on the learner's stage, so the batches alternate map by map. The 2026-10-16 replay failure was 90
# updates of stage-1 maps only; here half of the maps keep the learner's ground. Training only: formal missions and the validation batch
# always run their own stage.
# Stage-8 5200 review (2026-11-13, trainlog 146): .5 -> .25. The stage-8 maps held stuck .48-.56 / approach_done .11-.15 through 4235;
# after three stage-4 band maps in a row (4236-4474, about 240 updates, bad touchdowns .39-.43) the next stage-8 map fell to .70 / .046 and
# never came back (4475-5071: stuck .70-.76, done .03-.05; validation supported stop .181 (4000) -> .064 (5200)). A quarter keeps the
# fields in training and gives stage 8 three maps in four.
# Stage-8 5600 review (2026-11-13, trainlog 147): the per-map draw gave band maps on the first three of four maps (5223-5482, about 0.71 of
# the updates against 0.25; three in a row has p ~ 0.016) and the stage-8 map after them fell to stuck .69 again. A map lives ~90 updates,
# so a 400-update window holds ~4 draws and the share is never what it says. The trainer now passes its map count: every
# STEP_REPLAY_EVERY-th map is a band map (3 stage-8 : 1 band, never two band maps in a row); only the band stage (4 or 5) is drawn.
STEP_REPLAY_EVERY=4
STEP_REPLAY_SHARE=1/STEP_REPLAY_EVERY
STEP_REPLAY_STAGES=(4,5)


def replay_level(level, draw, index=None):
    """The batch level (0-based) of a training map of a learner at `level`: a stage of STEP_REPLAY_STAGES (drawn with `draw`, a
    random.Random) on every STEP_REPLAY_EVERY-th map when `index` (the trainer's 0-based map count) is given, else with probability
    STEP_REPLAY_SHARE; otherwise `level` (also when REPLAY_SHARE draws its own earlier stage first, see the workflow)."""
    stages=[s for s in STEP_REPLAY_STAGES if s-1<level]
    if not stages or level+1<6:return level
    if index is None:band=draw.random()<STEP_REPLAY_SHARE
    else:band=index%STEP_REPLAY_EVERY==STEP_REPLAY_EVERY-1
    return draw.choice(stages)-1 if band else level
# Stuck end (stage-5 600 review, 2026-10-17): on tiles whose near wall end is within 0.8 m of the tile edge the policy walks to the blocked end
# and stands (validation success 0.45; training first-episode success the same, 0.45-0.50; the 0.77 training figure was episode-weighted).
# A stuck world uses up to its whole deadline (37-58 s) for one attempt, about one map lifetime, so the hard tiles get few attempts. Training
# only: the episode ends when the geodesic distance has not improved by STUCK_PROGRESS_M for STUCK_WINDOW_S (outside 0.5 m of the goal, before
# the stop). The end costs the timeout penalty plus the time and stall costs the world would have paid until its deadline (STUCK_COST_RATE per
# second), so giving up early is never cheaper than standing; the restart gives the tile another attempt.
# Off-area end (stage-8 200 review, 2026-11-04, trainlog 130): on stage 8 the apron (the tile edge height carried 3 m outward, roughness only)
# is far easier than the 32 deg tile, so the policy spent 0.438 of its validation time off the tile (stage 7: 0.17) and 723 of its 896 falls
# happened there (stage 7: 136 of 313; on-tile falls 173 vs 177). 155 falls went over the apron's 3 m edge, off the world (formal trial 15),
# against the user's 2026-10-19 rule. Training only: the episode ends when the body is more than OFF_AREA_M outside its tile, with the fall
# penalty, so leaving the work area is as costly as a fall. 1.5 m keeps every recorded formal pass (stage-7 5400 max 1.43 m, stage-8 200 max
# 1.16 m) and the 0.8-1.2 m strips beside edge obstacles that v8 data found harmless. Formal missions and validation are unchanged.
OFF_AREA_M=1.5
# Work-area geofence (stage-8 400 review, 2026-11-05, trainlog 131): the off-area end did not move the 400 validation (off-tile falls 723 -> 719,
# past 2.6 m 155 -> 184, off-tile time 0.438 -> 0.407) and formal trial 7 walked 6.5 m off its tile and fell off the world, against the
# user's 2026-10-19 rule (nothing falls off the world, as in reality; no walls). The 3 m apron ends in the 1 m gap to the next tile, an
# artificial cliff. A real delivery robot stops at its work-area geofence, so formal missions and the validation batch now end there: the body
# more than OFF_AREA_EVAL_M outside the tile ends the mission undelivered (a failure, not a fall). 2.4 m keeps the front feet (about 0.45 m
# ahead of the body) inside the 3 m apron and every recorded formal pass (max 1.43 m). Training keeps OFF_AREA_M.
OFF_AREA_EVAL_M=2.4
# Recovered body contacts in training (stage-8 400 review, trainlog 131). Training and the validation batch ended an episode at any body
# contact over 1 N with the -200 failure penalty, while a formal mission (user 2026-10-20: a recovered bump is a defect, not a fall) runs on
# and passes if the robot recovers: 29 of the 65 formal stage-7/8 missions with a body contact passed (45 %). On stage 8 the contact end
# was 0.236 of the training episodes (stage 7: 0.184) and 0.240 of the 400 validation missions, so a bump on a ledge cost as much as a fall
# and the robot learned to avoid climbing (stuck end 0.457 vs 0.251 at stage 7). Training and validation now run on after a bump before the
# stop (BatchedDockingState recover_approach_contacts, as in formal missions); the fall (tilt past FALL_TILT_DEG), the cargo loss and a hard
# impact still end the episode with -200, and each second of body contact before the stop costs BODY_BUMP_RATE (a 0.5 s scrape costs a
# tenth of the stop bonus).
TRAIN_RECOVER_CONTACTS=True
BODY_BUMP_RATE=20.
STUCK_WINDOW_S=8.
STUCK_PROGRESS_M=.3
STUCK_COST_RATE=2.
TIMEOUT_PENALTY=50.
# Stuck cost floor (stage-8 2400 review, 2026-11-09, trainlog 139). On the full stage-8 ground the stuck end cost -102..-182 (8 s stuck,
# deadlines 46-74 s) while a fall costs -200, so standing became the cheaper bet: training stuck ends 0.42-0.46 -> 0.53-0.64, validation
# far timeouts 0.448 -> 0.604 (+718), falls 0.226 -> 0.132 (-433), supported stops 0.282 -> 0.225; formal trial 14 stood 52 s. The stuck
# and near-stall ends now cost at least the fall penalty, so giving up is never cheaper than a failed attempt. Training only.
STUCK_COST_FLOOR=200.
# Stuck ramp (stage-8 4800 review, 2026-11-12, trainlog 145). The stuck end's cost arrives STUCK_WINDOW_S after the last progress, and with
# APPROACH_GAMMA (.995 at 20 ms, about 4 s) it weighs about 200 x .995^400 = 27 when the robot stops, while a fall costs 200 at once.
# On the stage-8 maps the policy drifted from moving to standing: training stuck ends .56-.58 (3950-4000) -> .66-.79 (4500-4650),
# approach_done .16 -> .002-.053, falls -0.65 -> -0.36..-0.96; validation supported stop .181 -> .117 -> .086; formal 4800 timeouts
# (7 of 16) all stood 29-62 s. Training only: after STUCK_RAMP_GRACE_S without STUCK_PROGRESS_M of geodesic progress the robot pays a
# rate that rises linearly and adds up to STUCK_RAMP_TOTAL by the stuck end, so the cost of standing is felt while it stands (about 24 at
# the stop instead of 0). Walking at 0.15 m/s or faster never pays it; a 4 s pause pays 11.
# WITHDRAWN at the stage-8 5200 review (2026-11-13, trainlog 146): 100 -> 0 (0 registers no term). Stage-8 map stuck ends stayed .745-.765
# and approach_done .048-.054 (falsification 1); validation supported stop .086 -> .064, safety .143 -> .169, bad touchdowns .116 -> .174;
# formal falls 1 -> 5, four of them on the retry after a 6-30 s stand. Training resumes from the 4800 weights.
STUCK_RAMP_GRACE_S=2.
STUCK_RAMP_TOTAL=0.


def stuck_ramp(stalled_s):
    """Per-second stuck ramp after stalled_s seconds without progress: zero in the grace, then rising linearly so its integral over the
    rest of STUCK_WINDOW_S is STUCK_RAMP_TOTAL."""
    span=STUCK_WINDOW_S-STUCK_RAMP_GRACE_S
    return 2.*STUCK_RAMP_TOTAL/span**2*(stalled_s-STUCK_RAMP_GRACE_S).clamp(0.,span)
# Near-goal stall end (stage-8 2000 review, 2026-11-08, trainlog 138). Formal 2000 failed 4 of 5 missions by standing 0.25-0.36 m from the
# goal for 18-43 s (trials 0, 1, 5, 8; 11 and 12 slid in after 30 and 41 s): four feet down, level, no last step, the goal 0.22-0.33 m ahead.
# The policy saw the goal about 0.3 m ahead (policy-io near-goal inputs 0.29-0.42 m), so localisation drift is not the main cause. Training
# had no end for this state (the stuck end works outside 0.5 m, the dwell end inside the circle) and its stochastic actions reached the circle
# (training time_out 0.005-0.016 against deterministic validation near-goal timeout 0.028). Training only: before the stop, NEAR_STALL_S
# below NEAR_STALL_SPEED within NEAR_STALL_ZONE_M but outside the stop radius ends the episode with the stuck end's cost.
NEAR_STALL_S=3.
NEAR_STALL_ZONE_M=.5
NEAR_STALL_SPEED=.05
# Re-approach practice starts beyond the 0.25 m stop circle, including the 0.27-0.36 m diagnostic stalls.
NEAR_RECOVERY_DISTANCES=(.30,.40,.50)
GOAL_POSE_RATE=20.
GOAL_POSE_OFFSET_SCALE=.25
GOAL_POSE_SIGMA=.25


def standard_pose(stance_offset, pose_error):
    """1 in the default standing pose, falling with the foot offset (m) and the mean squared joint error to the default (rad^2)."""
    import torch
    return torch.nan_to_num(torch.exp(-(stance_offset/GOAL_POSE_OFFSET_SCALE).square())*torch.exp(-pose_error/GOAL_POSE_SIGMA), nan=0.)


def approach_quality(distance, stance_offset):
    """Approach-skill stop bonus multiplier: (0.3 + 0.7 exp(-(stance / 0.12)^2)) x (0.6 + 0.4 exp(-(distance / 0.2)^2)); a splayed stop
    (0.28 m) earns about 0.3 of a tidy one (0.05 m: 0.89) at the same place."""
    import torch
    stance = torch.nan_to_num(torch.exp(-(stance_offset/APPROACH_STANCE_WIDTH).square()), nan=0.)
    return (.3+.7*stance)*(.6+.4*torch.exp(-(distance/ARRIVAL_QUALITY_SCALE).square()))


def approach_quality_pose(distance, stance_offset, pose_error):
    """Stop bonus multiplier with the full standard pose (2026-10-16): (0.3 + 0.7 standard_pose) x centring as approach_quality."""
    import torch
    return (.3+.7*standard_pose(stance_offset, pose_error))*(.6+.4*torch.exp(-(distance/ARRIVAL_QUALITY_SCALE).square()))
FOLD_SCALE=2.9
# v12k (conductor, 4490, user asked to see the taught pose): forward kinematics of the ANYmal-C USD (Newton, CPU) shows that 3.6 x default puts
# the base 0.092 m below the feet and the thighs under the belly: on the ground the robot would rest on its thighs with the feet in the air, so
# the hold (3 feet supported) was impossible. 3.6 came from the legacy docking potential and was never checked. Scan (belly clearance with the
# feet on the ground): 2.6 -> 0.147 m, 2.8 -> 0.101 m, 2.9 -> 0.08 m, 3.0 -> 0.054 m (knees reach foot level), 3.2 -> 0.006 m. 2.9 meets the
# 0.08 m target; HFE 1.16 and KFE 2.32 rad pass the folded check (0.85, 1.7). Render: model_4400/operator-review/conductor-frames/reference-pose.png.


def dock_reference(start, default, fold_mask, elapsed):
    """Reference joint angles (N, J) at `elapsed` seconds after the qualified stop (v12i, two stages): every joint from `start` to the default
    stance over DOCK_STAND_S, then the fold joints (fold_mask) from default to FOLD_SCALE x default until DOCK_TEACH_S (smoothstep each)."""
    goal = torch.where(fold_mask, FOLD_SCALE*default, default)
    stand = start+(default-start)*smoothstep(elapsed/DOCK_STAND_S)[:, None]
    fold = default+(goal-default)*smoothstep((elapsed-DOCK_STAND_S)/(DOCK_TEACH_S-DOCK_STAND_S))[:, None]
    return torch.where((elapsed < DOCK_STAND_S)[:, None], stand, fold)
DOCK_HOLD_RATE=10.
DOCK_TILT_WEIGHT=5.
APPROACH_CROUCH_WEIGHT=4.


def stop_stance_target(completed):
    """Training stop-stance target (m) after `completed` updates (goal-reach-v10)."""
    steps = max(0, int(completed)-STOP_STANCE_FROM)//STOP_STANCE_EVERY
    return max(STOP_STANCE_FLOOR, round(STOP_STANCE_START-STOP_STANCE_STEP*steps, 4))
# Formal missions only (user 2026-10-13): after the fall or cargo-loss trigger the episode keeps running and recording this long.
# 2400 trial 5 ended at the first body contact (1.9 s), so the video could not show whether the robot fell or climbed the box.
FALL_RECORD_S=5.
# A fall in a formal mission (user 2026-10-20, devlog 218): the body tilts past this angle, as promotion_rule.FALL_TILT_DEG. A body bump the
# robot recovers from is recorded (body_contact) but is not a fall. Training still ends at any unsafe body contact (dock.failed).
FALL_TILT_DEG=45.
# Training only (2026-10-12, stage 3 1000): the supported stop is judged on the horizontal velocity averaged over STOP_SPEED_TAU. The
# deterministic policy stood at 0.001 m/s in the formal sweep, but with action std 0.5 no training world ever kept the instantaneous
# speed under 0.05 m/s for 0.5 s (0 stops in 699..1000). Formal missions keep the instantaneous clause.
STOP_SPEED_TAU=.2
# Settle phase (goal-reach-v5, 2026-10-13). A training episode used to end at the step that confirmed the supported stop (+100), so the policy
# never lived through what follows a stop: the 3rd-stage 1000..2600 formal stops stood in a mid-stride pose (feet 0.24..0.30 m from the
# nominal stance on average). Now the policy keeps control for at most SETTLE_S after the stop and is paid for tidying its stance.
# Settled = the supported-stop clauses (inside the stop radius, < 0.05 m/s, >= 3 feet, tilt <= 12.5 deg) plus a mean foot offset <= the settle
# target for SETTLE_HOLD_S. v5 split the +100 of the stop into 50 and 50; v6 pays ARRIVAL_BONUS at the stop and SETTLED_BONUS on top of it.
# Training only; the formal missions record the same measures as a diagnostic and run the scripted lowering after the settle phase.
SETTLE_S=3.
SETTLE_HOLD_S=.5
# goal-reach-v6: the settle target is a curriculum (SettleCurriculum). v5's fixed 0.12 m never paid: 3rd-stage 2636..2800 had 0 settled of
# 64,036 stops and the closest stop was 0.164 m, so there was no reward signal to climb. The target starts at SETTLE_OFFSET_START and falls by
# SETTLE_OFFSET_STEP whenever the last SETTLE_WINDOW updates completed at least SETTLE_RATE_MIN of their settle phases; it never rises.
# SETTLE_OFFSET_REF is the v5 target: the curriculum floor, and the reference every formal mission and training row records beside the target.
SETTLE_OFFSET_REF=.12
SETTLE_OFFSET_FLOOR=SETTLE_OFFSET_REF
SETTLE_OFFSET_START=.24
SETTLE_OFFSET_STEP=.02
SETTLE_WINDOW=20
SETTLE_RATE_MIN=.5
SETTLED_BONUS=50.
ARRIVAL_BONUS=100.  # the supported-stop bonus (v5: 50); v7 scales it by arrival_quality (0.6..1.4)
# goal-reach-v7 (conductor, 3rd-stage 2960): the stop bonus pays for where and how the robot stops. A flat bonus anywhere inside the circle let the
# deterministic policy stop at its edge (formal 2800: 6 of 6 stops at 0.242 m or more, 3 timeouts at 0.265-0.316 m) in a mid-stride pose (feet
# 0.27-0.30 m from the nominal stance), and the scripted lowering then fell 10 of 10 times. quality = 0.6 + 0.4 exp(-(d/0.2)^2) + 0.4 exp(-(s/0.2)^2)
# with d = base distance to the centre and s = mean foot offset from the nominal stance at the stop: edge + mid-stride about 0.70 (70), the
# training median (0.125 m, 0.27 m) about 0.94, centre + nominal stance 1.4 (140). Moving the stop 0.10 m inward or the feet 0.10 m closer
# to the nominal stance is worth +8 to +14 at the current poses, the size of the 0.5 s stop rewards (stop_ready + stance).
ARRIVAL_QUALITY_BASE=.6
ARRIVAL_QUALITY_GAIN=.4
ARRIVAL_QUALITY_SCALE=.2


def arrival_quality(distance, stance_offset):
    """Multiplier of the stop bonus (goal-reach-v7): ARRIVAL_QUALITY_BASE plus ARRIVAL_QUALITY_GAIN for the centring and for the stance, each
    exp(-(x / ARRIVAL_QUALITY_SCALE)^2). A missing stance (nan) counts as no stance credit."""
    import torch
    centre = torch.exp(-(distance/ARRIVAL_QUALITY_SCALE).square())
    stance = torch.nan_to_num(torch.exp(-(stance_offset/ARRIVAL_QUALITY_SCALE).square()), nan=0.)
    return ARRIVAL_QUALITY_BASE+ARRIVAL_QUALITY_GAIN*(centre+stance)
SETTLE_POSE_SCALE=.25
TIME_MARGIN=CRITERIA['gating']['time_margin_s']
METRICS = ('geodesic_start_m', 'geodesic_end_m', 'path_length_over_straight', 'arrival_time_s',
           'steps_per_foot_per_s', 'one_or_no_contact_share', 'median_swing_apex_m', 'off_tile_share', 'off_tile_max_m')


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


def observations(official, fine, goal, remaining, coarse, history, near, known=None):
    terms = (official, fine, goal, remaining, coarse, history.flatten(1), near)+((known,) if known is not None else ())
    expected = [48, 187, 4, 1, 221, 240, NEAR_INPUTS]+([ONBOARD_INPUTS] if known is not None else [])
    if [t.shape[1] for t in terms] != expected:raise ValueError('goal-reach observation order/dimensions mismatch')
    return torch.cat(terms, -1)


def near_goal_inputs(local_xy, distance, stopped=None, since_stop=None):
    """The five near-goal inputs (goal-reach-706-v3): body-yaw x and y of the goal over NEAR_INPUT_SCALE_M clipped to +-1, distance over it clipped
    to 0..1 (704-v2), then the qualified-stop flag and the seconds since the stop over DOCK_TEACH_S clipped to 0..1 (v12f, 0 before the stop),
    both times DOCK_INPUT_SCALE (v12h)."""
    stopped = torch.zeros_like(distance) if stopped is None else stopped.float()
    since = torch.zeros_like(distance) if since_stop is None else (since_stop.nan_to_num(0.)/DOCK_TEACH_S).clamp(0., 1.)*stopped
    return torch.cat(((local_xy/NEAR_INPUT_SCALE_M).clamp(-1., 1.), (distance[:, None]/NEAR_INPUT_SCALE_M).clamp(0., 1.), DOCK_INPUT_SCALE*stopped[:, None], DOCK_INPUT_SCALE*since[:, None]), -1)


def expand_near_goal(saved):
    """A 701- or 704-input goal-reach checkpoint (WIDENABLE) widened to INPUTS with the same actions and values: the actor's first weight gets the
    missing zero columns at its end, the critic's (actor inputs, then PRIVILEGED) gets them at the old width, before the privileged inputs. Adam: exp_avg zero, exp_avg_sq the
    row mean of the old columns (as training_gate.expand_policy_inputs). Raises ValueError on any other layout; `saved` is not modified."""
    import copy
    kinds = ('actor_state_dict', 'critic_state_dict', 'optimizer_state_dict')
    if not isinstance(saved, dict) or not all(isinstance(saved.get(k), dict) for k in kinds):raise ValueError('Not an RSL-RL 5 checkpoint')
    actor, critic = saved['actor_state_dict']['mlp.0.weight'], saved['critic_state_dict']['mlp.0.weight']
    width = actor.shape[1];added = INPUTS_706-width
    if width not in WIDENABLE or critic.shape[1] != width+PRIVILEGED_706:raise ValueError(f'Expected {WIDENABLE} (+{PRIVILEGED_706}) inputs, got {actor.shape[1]}/{critic.shape[1]}')
    order = [('actor_state_dict', k) for k in saved['actor_state_dict']]+[('critic_state_dict', k) for k in saved['critic_state_dict']]
    state = saved['optimizer_state_dict'].get('state', {})
    def insert(tensor, at, fill):
        return torch.cat((tensor[:, :at], fill(tensor).expand(tensor.shape[0], added) if fill else tensor.new_zeros(tensor.shape[0], added), tensor[:, at:]), 1)
    row_mean = lambda tensor:tensor.mean(1, keepdim=True)
    expanded = copy.deepcopy(saved)
    for kind, at in (('actor_state_dict', width), ('critic_state_dict', width)):
        expanded[kind]['mlp.0.weight'] = insert(expanded[kind]['mlp.0.weight'], at, None)
        index = order.index((kind, 'mlp.0.weight'))
        if index in state:
            moments = expanded['optimizer_state_dict']['state'][index]
            if tuple(moments['exp_avg'].shape) != tuple(saved[kind]['mlp.0.weight'].shape):raise ValueError(f'Optimizer state {index} does not match {kind}')
            moments['exp_avg'] = insert(moments['exp_avg'], at, None);moments['exp_avg_sq'] = insert(moments['exp_avg_sq'], at, row_mean)
    infos = dict(expanded.get('infos') or {})
    infos['observation_layout'] = LAYOUT_706;infos['near_goal_upgrade'] = {'from': LAYOUT_701 if width==INPUTS_701 else LAYOUT_704, 'to': LAYOUT_706, 'added': added}
    expanded['infos'] = infos
    return expanded


def expand_onboard(saved):
    """A 706-input checkpoint widened to the onboard layout with the same actions and values: the actor's first weight gets ONBOARD_INPUTS zero
    columns at its end (the known flags); the critic's (706 policy inputs, 17 privileged) gets them after the policy inputs and another
    ONBOARD_INPUTS at its end (the ground-truth scans). Adam moments padded as in expand_near_goal. `saved` is not modified."""
    import copy
    if not ONBOARD_PERCEPTION:raise ValueError('expand_onboard needs ONBOARD_PERCEPTION')
    actor, critic = saved['actor_state_dict']['mlp.0.weight'], saved['critic_state_dict']['mlp.0.weight']
    if actor.shape[1] != INPUTS_706 or critic.shape[1] != INPUTS_706+PRIVILEGED_706:raise ValueError(f'Expected 706/723 inputs, got {actor.shape[1]}/{critic.shape[1]}')
    order = [('actor_state_dict', k) for k in saved['actor_state_dict']]+[('critic_state_dict', k) for k in saved['critic_state_dict']]
    state = saved['optimizer_state_dict'].get('state', {})
    def widen(tensor, kind, fill):
        pad = lambda n:(fill(tensor).expand(tensor.shape[0], n) if fill else tensor.new_zeros(tensor.shape[0], n))
        if kind=='actor_state_dict':return torch.cat((tensor, pad(ONBOARD_INPUTS)), 1)
        return torch.cat((tensor[:, :INPUTS_706], pad(ONBOARD_INPUTS), tensor[:, INPUTS_706:], pad(ONBOARD_INPUTS)), 1)
    row_mean = lambda tensor:tensor.mean(1, keepdim=True)
    expanded = copy.deepcopy(saved)
    for kind in ('actor_state_dict', 'critic_state_dict'):
        expanded[kind]['mlp.0.weight'] = widen(saved[kind]['mlp.0.weight'], kind, None)
        index = order.index((kind, 'mlp.0.weight'))
        if index in state:
            moments = expanded['optimizer_state_dict']['state'][index]
            moments['exp_avg'] = widen(saved['optimizer_state_dict']['state'][index]['exp_avg'], kind, None)
            moments['exp_avg_sq'] = widen(saved['optimizer_state_dict']['state'][index]['exp_avg_sq'], kind, row_mean)
    infos = dict(expanded.get('infos') or {})
    infos['observation_layout'] = LAYOUT;infos['onboard_upgrade'] = {'from': LAYOUT_706, 'to': LAYOUT, 'added_actor': ONBOARD_INPUTS, 'added_critic': 2*ONBOARD_INPUTS}
    expanded['infos'] = infos
    return expanded


# Direction-efficient progress (stage-7 1400 review, 2026-10-23, trainlog 116; user: "it detours everything, slides and takes longer").
# The progress rate was capped at PROGRESS_CAP, and the robot walks at about 1.6 m/s: 68..86 % of the moving rows of the formal sweeps
# (5-3400, 6-1600, 7-1400) closed the distance faster than the cap, so walking 0.8 rad off the goal paid the same as walking at it.
# All 194 formal missions since 5-3400 kept the goal about 0.8 rad to the left (0.55 -> 0.87 rad) and arced right; path / straight
# rose 1.17 -> 1.53, 1.54..1.71 even on flat stage 1. With the speed, a positive rate above the cap pays PROGRESS_CAP x (rate / speed):
# PROGRESS_CAP times the cosine between the motion and the geodesic descent. Straight at any speed above the cap still earns the cap,
# so more speed earns nothing; a 46 deg arc earns 0.69 of it. Necessary detours follow the geodesic field and lose nothing.
PROGRESS_CAP=.6


def progress(previous, current, dt, arrived, speed=None):
    rate=torch.nan_to_num((previous-current)/dt, nan=0., posinf=PROGRESS_CAP, neginf=-1.)
    if speed is not None:rate=torch.where(rate>0, rate*torch.clamp(PROGRESS_CAP/speed.clamp_min(1e-6), max=1.), rate)
    return rate.clamp(-1., PROGRESS_CAP)*(~arrived)


# goal-reach-v8 (conductor, 3rd-stage 3000; research: Hoeller et al. 2024 ANYmal parkour "don't wait", Rudin et al. 2022, Isaac Lab navigation).
# Up to v7 the stall cost stopped at 0.5 m and the stop rewards started at 0.25 m, so standing still at 0.25..0.5 m cost only the -1/s time
# cost: formal 2600 and 2800 stood there 20..32 s until the timeout (6 of 12 missions). v8 closes the gap with two continuous terms:
# stall = (speed < STALL_SPEED) x (1 - exp(-(d/STALL_SCALE)^2)): about 1 beyond 0.3 m, 0.36 at 0.1 m, 0 at the centre, and
# near_goal = 1 - tanh(d/NEAR_SCALE) within NEAR_ZONE_M (weight 3/s): 3 at the centre, 1.25 at 0.2 m, 0.71 at 0.3 m, 0.27 at 0.5 m.
STALL_SPEED=.1
STALL_SCALE=.15
NEAR_SCALE=.3
NEAR_ZONE_M=1.5


def stall(speed, distance):
    """Standing still away from the goal centre (goal-reach-v8): speed < STALL_SPEED times 1 - exp(-(d/STALL_SCALE)^2). v1..v7: d > 0.5 m only."""
    return (speed<STALL_SPEED).float()*(1.-(-(distance/STALL_SCALE).square()).exp())


# goal-reach-v9 (conductor, 3rd-stage 3243; user on 3200 trial 2: "is this the hardcoded sitting pose?"). The scripted lowering keeps the feet
# where the policy stopped, so a mid-stride stop (a foot up to 0.8 m forward, mean foot offset 0.21-0.28 m) laid the legs out flat; the settle
# phase never moved a foot (formal 3000/3200: 0-6 mm). Scripted fixes failed on the GPU (runs/experiments/dock-*-20261013): an open-loop crawl
# to the nominal stance sagged and fell (2 of 2), the official rough policy at zero command kept trotting and fell with 22.6 kg, and a wider
# lowering fell 2 of 2. From a near-nominal stance the same lowering folded the legs under a level body (tilt < 7 deg). So the policy itself
# learns to stand in the nominal pose near the goal: stand_pose = sum |q - q_default| (rad) per second while slow near the goal before the stop
# (d < STAND_POSE_ZONE_M, speed < STAND_POSE_SPEED) and through the settle phase, weight -STAND_POSE_WEIGHT. Research: Hoeller et al. 2024
# ANYmal parkour (-0.5 |q - q_d|_1 within 0.25 m), He et al. 2024 ABS (-10 |q - q_default|_1 near the goal in the last second), Isaac Lab
# stand_still_joint_deviation_l1.
# WITHDRAWN at 3rd-stage 3445 (3400 review): the stop pose deviates about 5 rad from q_default, so the cost (-5/s) made slow approaches to the
# centre costly: timeouts within 0.8 m 2.6x, settled 0.32 -> 0.02, stop foot offset 0.224 -> 0.262 m. The term stays for reading v9 rows only.
STAND_POSE_WEIGHT=1.
STAND_POSE_ZONE_M=.5
STAND_POSE_SPEED=.2


def near_goal(distance):
    """Continuous pull to the goal centre (goal-reach-v8): 1 - tanh(d/NEAR_SCALE) inside NEAR_ZONE_M, 0 beyond."""
    return (1.-(distance/NEAR_SCALE).tanh())*(distance<NEAR_ZONE_M)


def arrival(distance, speed, elapsed, deadline):
    return (distance<=RADIUS)&(speed<ARRIVAL_SPEED)&(elapsed<=deadline)


def timeout(elapsed, deadline, arrived):
    return (elapsed>=deadline)&~arrived


def settle_ready(stop_ok, offset, target):
    """One step of the settled condition: the supported-stop clauses hold and the mean foot offset from the nominal stance is at most `target`
    (the curriculum value, or SETTLE_OFFSET_REF for the reference diagnostic)."""
    return stop_ok & (offset<=target)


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
        # The same hold at SETTLE_OFFSET_REF (goal-reach-v6, a diagnostic): whether the 0.12 m target was reached inside the phase. It never ends it.
        self.ref_hold = torch.zeros(count, dtype=torch.long, device=device)
        self.ref_settled, self.ref_tick = flags(), ticks()

    def reset(self, ids):
        for name in ('hold', 'settled', 'over', 'started', 'ref_hold', 'ref_settled'):getattr(self, name)[ids] = 0
        for name in ('settled_tick', 'end_tick', 'start_tick', 'ref_tick'):getattr(self, name)[ids] = -1

    def update(self, arrived, reach_tick, ready, tick, active, begin=False, ready_ref=None):
        """Advance one control step. arrived: the supported stop is confirmed; reach_tick: its step; ready: settle_ready now at the settle target;
        tick: the episode step; begin: evaluation, where the end of the settle phase starts the scripted lowering (started, start_tick);
        ready_ref: settle_ready now at SETTLE_OFFSET_REF, counted like `ready` but only recorded (ref_settled, ref_tick).
        Returns (settled_now, over_now): the worlds this call settled, and those whose settle phase this call ended (settled or timed out)."""
        counting = arrived & ~self.over
        self.hold = torch.where(active, torch.where(counting & ready, self.hold+1, torch.zeros_like(self.hold)), self.hold)
        if ready_ref is not None:
            self.ref_hold = torch.where(active, torch.where(counting & ready_ref, self.ref_hold+1, torch.zeros_like(self.ref_hold)), self.ref_hold)
            ref_now = counting & (self.ref_hold>=self.hold_steps) & ~self.ref_settled
            self.ref_settled = self.ref_settled | ref_now
            self.ref_tick = torch.where(ref_now, tick, self.ref_tick)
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


class SettleCurriculum:
    """The settle target the training episodes are judged on (goal-reach-v6): SETTLE_OFFSET_START, lowered by SETTLE_OFFSET_STEP whenever the last
    SETTLE_WINDOW completed updates settled at least SETTLE_RATE_MIN of the settle phases they ended (settled / (settled + timed out)), down
    to SETTLE_OFFSET_FLOOR and never up. After a step the window starts empty, so the next decision comes SETTLE_WINDOW updates later. The value
    and the window are saved in every checkpoint (infos['settle_curriculum']) and survive a restart, a correction and a stage change."""
    def __init__(self, offset=SETTLE_OFFSET_START, window=()):
        offset = round(float(offset), 4)
        if not SETTLE_OFFSET_FLOOR-1e-9<=offset<=SETTLE_OFFSET_START+1e-9:raise ValueError(f'Settle target {offset} is outside {SETTLE_OFFSET_FLOOR}..{SETTLE_OFFSET_START}')
        self.offset = offset
        self.window = [(int(settled), int(timeout)) for settled, timeout in window][-SETTLE_WINDOW:]
        self.last_rate = None  # the window's pooled rate right after the last record(), before a step clears the window (for the log)

    @classmethod
    def from_infos(cls, infos):
        """The curriculum a checkpoint saved; a checkpoint without one (v5 and earlier, or the official start) begins at SETTLE_OFFSET_START."""
        saved = (infos or {}).get('settle_curriculum')
        return cls(saved['offset'], saved.get('window', ())) if isinstance(saved, dict) else cls()

    def state(self):
        return {'offset': self.offset, 'window': [list(entry) for entry in self.window]}

    @property
    def rate(self):
        """Settle completion rate over the window; None while no stop has ended its settle phase in it."""
        settled = sum(s for s, _ in self.window);total = settled+sum(t for _, t in self.window)
        return settled/total if total else None

    def record(self, settled, timeout):
        """Add one completed update (training episodes that ended settled / at the settle time limit). True when this update lowered the target."""
        self.window.append((int(settled), int(timeout)));del self.window[:-SETTLE_WINDOW]
        rate = self.last_rate = self.rate
        if len(self.window)<SETTLE_WINDOW or self.offset<=SETTLE_OFFSET_FLOOR+1e-9 or rate is None or rate<SETTLE_RATE_MIN:return False
        self.offset = max(SETTLE_OFFSET_FLOOR, round(self.offset-SETTLE_OFFSET_STEP, 4));self.window = []
        return True


# Terrain curriculum (stage-8 600 review, 2026-11-05, trainlog 132). The same lineage stopped 0.651 of its validation missions on stage-7 ground
# and 0.26-0.30 on stage-8 ground; 400 updates on stage 8 kept the training success at 0.11-0.20. The training batches of a curriculum stage
# use ground blended from the previous stage (mixed_terrain.terrain_parameters: stage-1+blend), raised by TERRAIN_BLEND_STEP when the last
# TERRAIN_WINDOW updates on maps built at the current blend succeeded at least TERRAIN_RATE_MIN, or after TERRAIN_MAX_UPDATES such updates
# (the deadline, user 2026-11-02). Formal missions and the validation batch always run the full stage; rows on a blended map carry
# terrain_parameters.stage = stage-1+blend, so the promotion rule never counts them as the stage.
TERRAIN_CURRICULUM_STAGES=(8,9)
TERRAIN_BLEND_START=.25
TERRAIN_BLEND_STEP=.25
TERRAIN_WINDOW=20
TERRAIN_RATE_MIN=.40
TERRAIN_MAX_UPDATES=150


class TerrainCurriculum:
    """The ground blend of one stage's training batches: TERRAIN_BLEND_START..1 (1 = the full stage). Saved in every checkpoint
    (infos['terrain_curriculum']) with its stage; a checkpoint of another stage, or without one, starts the stage afresh."""
    def __init__(self, stage, blend=None, window=(), counted=0):
        self.stage = int(stage)
        if blend is None:blend = TERRAIN_BLEND_START if self.stage in TERRAIN_CURRICULUM_STAGES else 1.
        self.blend = round(float(blend), 4)
        if not 0.<self.blend<=1.:raise ValueError(f'Terrain blend {self.blend} is outside (0, 1]')
        self.window = [(int(s), int(n)) for s, n in window][-TERRAIN_WINDOW:]
        self.counted = int(counted)  # updates counted at this blend
        self.last_rate = None

    @classmethod
    def from_infos(cls, infos, stage):
        saved = (infos or {}).get('terrain_curriculum')
        # trainlog 135: a saved state without driver 'student' rose on the frozen teacher's success (the trainlog 133 defect, stage 8
        # 653-1001: 0.25 -> 0.75 while the teacher executed every action); the student starts the stage's curriculum afresh
        if isinstance(saved, dict) and int(saved.get('stage', -1)) == int(stage) and saved.get('driver') == 'student':
            return cls(stage, saved['blend'], saved.get('window', ()), saved.get('counted', 0))
        return cls(stage)

    def state(self):
        return {'stage': self.stage, 'blend': self.blend, 'window': [list(e) for e in self.window], 'counted': self.counted, 'driver': 'student'}

    @property
    def terrain_stage(self):
        """The ground of a training batch: stage-1+blend, the stage itself at blend 1."""
        return self.stage if self.blend >= 1. else round(self.stage-1+self.blend, 4)

    @property
    def rate(self):
        n = sum(e for _, e in self.window)
        return sum(s for s, _ in self.window)/n if n else None

    def record(self, successes, ended, map_blend):
        """One completed update: training missions that ended in it (successes, ended) on a map built at map_blend. Only updates on a map of
        the current blend count. True when this update raised the blend."""
        if self.blend >= 1. or map_blend is None or abs(float(map_blend)-self.blend) > 1e-6 or ended <= 0:return False
        self.window.append((int(successes), int(ended)));del self.window[:-TERRAIN_WINDOW];self.counted += 1
        rate = self.last_rate = self.rate
        if not ((len(self.window) >= TERRAIN_WINDOW and rate >= TERRAIN_RATE_MIN) or self.counted >= TERRAIN_MAX_UPDATES):return False
        self.blend = min(1., round(self.blend+TERRAIN_BLEND_STEP, 4));self.window = [];self.counted = 0
        return True


def curriculum_offset(infos):
    """The settle target of a formal mission: the checkpoint's curriculum value. A checkpoint without one was trained to SETTLE_OFFSET_REF (v5)."""
    return SettleCurriculum.from_infos(infos).offset if isinstance((infos or {}).get('settle_curriculum'), dict) else SETTLE_OFFSET_REF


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


def critic_warmup(algorithm, completed, new_stage=True, rewarm_until=None):
    """Freeze every actor parameter, including std; Adam leaves parameters with no gradient unchanged (2026-10-11). rewarm_until: also
    before that update count (a discount change, trainlog 114)."""
    warm = (new_stage and completed<100) or (rewarm_until is not None and completed<rewarm_until)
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
    """Fall (tilt > FALL_TILT_DEG), cargo loss, the largest tilt and any body contact (a diagnostic, not a fall: user 2026-10-20) over one phase's rows."""
    from loadshift_q.training_gate import body_tilt_deg as tilt  # the tilt the formal fall_end ends a mission on (s7 4200 review)
    return dict(rows=len(rows), fall=any(tilt(r)>FALL_TILT_DEG for r in rows), cargo_loss=any(r.get('cargo_lost') for r in rows),
                max_tilt_deg=max((tilt(r) for r in rows), default=None),
                body_contact=any(r.get('body_contact') or r.get('unsafe_body_contact') for r in rows))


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
    """Settle-phase diagnostics of one formal mission (never gating): whether the stance settled at the checkpoint's curriculum target
    (settle_target_m), how long that took, the mean foot offset from the nominal stance at the stop and when the phase ended, the same result at
    the 0.12 m reference (settled_ref, settle_ref_time_s, settle_ref_target_m; goal-reach-v6), the stop radius used, and the phase's own fall and cargo
    loss (the model's, because the policy controls it, but not part of the success rule, which stays v4's)."""
    settle = phase_outcome(split_phases(rows)[1]);last = rows[-1] if rows else {}
    return dict(settled=bool(last.get('settled')), settle_time_s=last.get('settle_time_s'), stop_stance_offset_m=last.get('stop_stance_offset_m'),
                settle_stance_offset_m=last.get('settle_stance_offset_m'), settle_rows=settle['rows'], settle_fall=settle['fall'], settle_cargo_loss=settle['cargo_loss'],
                settle_target_m=last.get('settle_target_m'), settled_ref=bool(last.get('settled_ref')), settle_ref_time_s=last.get('settle_ref_time_s'),
                settle_ref_target_m=last.get('settle_ref_target_m'), stop_radius_m=last.get('stop_radius_m'))


def transport_safety_failure(trial, rows=()):
    """A fall or cargo loss up to the arrival. With rows it is measured; without, the trial's transport fields decide."""
    if rows:
        outcome = phase_outcome(split_transport(rows)[0])
        return outcome['fall'] or outcome['cargo_loss']
    return bool(trial.get('fall') or trial.get('cargo_loss') or (trial.get('max_tilt_deg') or 0.)>FALL_TILT_DEG)


def docking_success(trial, rows=()):
    """goal-reach-v2: after the supported stop the scripted lowering reaches the belly hold (docking_verified) with no fall and the cargo kept."""
    if rows:
        docking = split_transport(rows)[1];out = phase_outcome(docking)
        return bool(docking) and any(r.get('docking_verified') for r in docking) and not out['fall'] and not out['cargo_loss']
    return bool(trial.get('docking_verified')) and not trial.get('docking_fall') and not trial.get('cargo_loss')


def stop_success(trial, rows=()):
    """Stage-gate success without the belly hold (user 2026-10-15, STAGE_GATE_DOCKING False): the supported stop within the deadline and no
    fall or cargo loss before it."""
    return bool(any(_arrival(r, bool(rows)) for r in (rows or [trial])) and not transport_safety_failure(trial, rows))


def gate_success(trial, rows=()):
    """The promotion gate's per-mission verdict: numeric_success with the belly hold when STAGE_GATE_DOCKING, else stop_success (user 2026-10-15).
    numeric_success stays the recorded delivery result of a mission."""
    return numeric_success(trial, rows) if STAGE_GATE_DOCKING else stop_success(trial, rows)


def numeric_success(trial, rows=()):
    """Arrival within the deadline with no fall or cargo loss before it is gating. v1: arrival was a 0.3 m/s pass and the docking a
    diagnostic. v2: the supported stop also had to end in the scripted 1 s belly hold. v3: the supported stop is the model's success; the
    scripted belly hold is a diagnostic (user 2026-10-12 22:00). v4, v5 and v6 judge as v3 does; v5 only adds the settle phase between the stop
    and the scripted lowering, recorded as a diagnostic (settle_summary); v6 changes training (stop radius, settle curriculum, arrival bonus), not this rule."""
    reached = any(_arrival(r, bool(rows)) for r in (rows or [trial]))
    delivered = bool(reached and not transport_safety_failure(trial, rows))
    contract = trial.get('docking_contract') or (rows[0].get('docking_contract') if rows else None)
    return delivered and (contract not in ('goal-reach-v2', 'goal-reach-v12') or docking_success(trial, rows))
