"""Goal-reaching task beside the unchanged delivery environment (2026-10-11)."""
import math
import numpy as np
import torch
from isaaclab.utils import configclass, math as math_utils
from isaaclab.envs import ManagerBasedRLEnv, mdp
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg, SceneEntityCfg
from loadshift_q import goal_reach as task
from loadshift_q.geodesic import GeodesicGrid, sample_distances
from loadshift_q.height_map import sample_heights
from loadshift_q import onboard_map as om
from loadshift_q import route_field as rf
from loadshift_q import touchdown_quality as tq
from loadshift_q.touchdown_quality import VERSION as TQ_VERSION
from loadshift_q.mission_speed import goal_velocity
from loadshift_q.isaac.delivery import DeliveryCfg, DeliveryEnv, goal_relative, cargo_lost, cargo_motion, delivery_failure, unsafe_contact


import json,os
PLAN_DEBUG=os.environ.get('LOADSHIFT_PLAN_DEBUG','0')=='1'  # print world 0's plan every 25 steps (diagnosis only)
TRAIL_STEP_M=.25  # planned stepping: the trail is marked every 0.25 m walked (route_field's visit cost is per 0.25 m step)


def onboard(env):
    """The env's onboard elevation map when goal_reach.ONBOARD_PERCEPTION is on (2026-10-23), else None."""
    return getattr(env,'onboard_map',None) if task.ONBOARD_PERCEPTION else None


def height_scan(env, coarse=False, truth=False, known=False):
    """The fine (coarse=False) or coarse scan around the base. With onboard perception the actor reads it from the onboard map (unknown
    points read 0, the nominal ground); truth=True is the ground-truth scan (the critic's privileged input); known=True returns the
    known flags (1/0) of the onboard map at the scan points instead of heights."""
    data=env.scene['robot'].data;position=data.root_link_pos_w.torch
    offsets=task.scan_offsets(position.device,coarse);yaw=math_utils.yaw_quat(data.root_link_quat_w.torch)
    c,s=1-2*yaw[:,2].square(),2*yaw[:,2]*yaw[:,3];parts=[];mapped=None if truth else onboard(env)
    for lo in range(0,len(position),2048):
        p=position[lo:lo+2048];cos,sin=c[lo:lo+2048,None],s[lo:lo+2048,None]
        x=p[:,0:1]+cos*offsets[:,0]-sin*offsets[:,1];y=p[:,1:2]+sin*offsets[:,0]+cos*offsets[:,1]
        xy=torch.stack((x,y),-1)
        if mapped is not None:
            ground,seen=mapped.sample(xy,env_ids=torch.arange(lo,lo+len(p),device=p.device))
            if known:parts.append(seen.float());continue
            value=torch.where(seen,p[:,2:3]-ground-.5,torch.zeros_like(ground))
        else:
            if known:parts.append(torch.ones(len(p),len(offsets),device=p.device));continue
            value=p[:,2:3]-sample_heights(getattr(env,'height_grid',None),xy)-.5
        if coarse:value=value.clamp(-2,2)/2
        else:
            value=value.clamp(-1,1)
            if not env.cfg.evaluation and not truth:value=value+(torch.rand_like(value)*.2-.1)
        parts.append(value)
    return torch.cat(parts)


def scan_known(env):
    """Onboard perception: the known flags of the fine then the coarse scan points (goal_reach.ONBOARD_INPUTS)."""
    return torch.cat((height_scan(env,known=True),height_scan(env,coarse=True,known=True)),1)


def truth_scans(env):
    """Onboard perception: the ground-truth fine then coarse scans, the critic's privileged view of the terrain."""
    return torch.cat((height_scan(env,truth=True),height_scan(env,coarse=True,truth=True)),1)


def observed_goal(env):
    """The goal as the robot believes it: the true goal plus the localisation drift of onboard perception."""
    drift=getattr(env,'goal_drift',None)
    if drift is None or not task.ONBOARD_PERCEPTION:return env.goal
    return env.goal+torch.cat((drift,torch.zeros_like(drift[:,:1])),1)


def goal_relative_observed(env):
    """delivery.goal_relative with the believed goal (onboard perception)."""
    if not hasattr(env,'goal'):return goal_relative(env)
    data=env.scene["robot"].data;position=data.root_link_pos_w.torch;goal=observed_goal(env)
    delta=goal-position
    local=math_utils.quat_apply_inverse(math_utils.yaw_quat(data.root_link_quat_w.torch),delta)
    distance=torch.linalg.vector_norm(delta[:,:2],dim=-1)
    rise=env.goal_ground-sample_heights(getattr(env,"height_grid",None),position[:,:2])
    return torch.stack(((local[:,0]/8.).clamp(-1.,1.),(local[:,1]/8.).clamp(-1.,1.),(distance/8.).clamp(0.,1.),(rise/2.).clamp(-1.,1.)),-1)


def remaining_time(env):
    limit=task.time_limit(env.cfg.level,env.episode_distance) if hasattr(env,'episode_distance') else torch.ones(env.num_envs,device=env.device)
    return ((limit-env.episode_length_buf*env.step_dt)/limit).clamp(0,1)[:,None]


def history(env):
    if not hasattr(env,'proprio_history'):return torch.zeros(env.num_envs,240,device=env.device)
    return env.proprio_history.flatten(1).clone()


def command_alpha(env):
    """The command scaffold of this env: task.alpha of the learner's stage (cfg.learner_level), not of a replay batch's terrain stage."""
    learner=getattr(env.cfg,"learner_level",-1);level=learner if learner>=0 else env.cfg.level
    return task.alpha(env.completed_updates,env.cfg.evaluation,level)


def privileged(env):
    if not hasattr(env,'payload_mass'):return torch.zeros(env.num_envs,task.PRIVILEGED_706,device=env.device)  # the 17 privileged inputs (truth_scans follow them)
    contacts=torch.linalg.vector_norm(env.scene['contact_forces'].data.net_normal_forces_w.torch[:,env.foot_sensor_ids],dim=-1)>1.
    return torch.cat((env.cargo_relative,env.cargo_relative_velocity,env.payload_mass[:,None],env.payload_friction[:,None],
                      env.base_com_offset,contacts.float(),torch.full((env.num_envs,1),env.cfg.level+1,device=env.device),
                      torch.full((env.num_envs,1),command_alpha(env),device=env.device)),1)


def reached(env):
    """Training ends when the settle phase ends: the stance settled, or task.SETTLE_S after the supported stop (the terms `settled` and
    `settle_timeout` say which). An evaluation runs the same settle phase with the deterministic policy, then lowers the belly (scripted)
    and ends at the verified 1 s hold or after the wait counted from the start of the lowering."""
    env._command()
    if task.LEARNED_DOCKING:return (env.dock.phase==4)&~env.dock.failed  # v12: the model's own verified 1 s belly hold, training and formal alike
    if not env.cfg.evaluation:return env.reach_arrived&env.settle.over
    waited=env.settle.lowering_steps(env.episode_length_buf)>=round((task.LOWER_S+task.LOWER_WAIT_S)/env.step_dt)
    return env.settle.started&((env.dock.phase==4)|waited)


def dock_timeout(env):
    """goal-reach-v12: task.DOCK_TIME_S after the supported stop without the verified belly hold the episode ends (no bonus, not a failure)."""
    env._command()
    return env.reach_arrived&(env.dock.phase<4)&((env.episode_length_buf*env.step_dt-env.reach_time)>=task.DOCK_TIME_S)


def dock_phi(env):
    """goal-reach-v12c docking potential in [0, 1]: (fold + height x feet-under-body (v12j)) / 2, see goal_reach.DOCK_FOLD_WIDTH, DOCK_STANCE_WIDTH."""
    from loadshift_q.isaac.delivery import height_potential
    data=env.scene['robot'].data
    error=(data.joint_pos.torch[:,env.fold_ids]-task.FOLD_SCALE*data.default_joint_pos.torch[:,env.fold_ids]).square().mean(-1)  # v12k: 3.6 -> FOLD_SCALE
    under=torch.exp(-(env.stance_now/task.DOCK_STANCE_WIDTH).square())  # v12j: lowering by spreading the legs earns no height
    if hasattr(env,'distance'):under=under*torch.exp(-((env.distance-task.DOCK_INSIDE_FREE_M).clamp_min(0.)/task.DOCK_INSIDE_WIDTH_M).square())  # dock skill: inside the circle
    from loadshift_q.isaac.delivery import PAD_BOTTOM
    from loadshift_q.docking import BELLY_CLEARANCE_TARGET
    clearance=data.root_link_pos_w.torch[:,2]-env.goal_ground-PAD_BOTTOM
    sharp=torch.exp(-((clearance-BELLY_CLEARANCE_TARGET)/task.DOCK_SHARP_HEIGHT_M).square())  # 5200: the last 5 cm pays
    return torch.exp(-task.DOCK_FOLD_WIDTH*error)/3+(height_potential(data.root_link_pos_w.torch[:,2],env.goal_ground)+sharp)*under/3


def docking_reward(env):
    """goal-reach-v12c, from the supported stop on (weight task.DOCK_PROGRESS_WEIGHT): the change of dock_phi per second, the hold rate while
    the hold runs and the tilt cost, the last two divided by the weight so they keep their own per-second scale."""
    active=((env.dock.phase>=2)&~env.dock.failed).float()
    change=(dock_phi(env)-env.previous_dock_phi)/env.step_dt
    hold=task.DOCK_HOLD_RATE*(env.dock.phase==3).float()
    tilt=task.DOCK_TILT_WEIGHT*(env.dock_sample['tilt']/12.5).square()
    return (change+(hold-tilt)/task.DOCK_PROGRESS_WEIGHT)*active


def dock_imitation(env):
    """goal-reach-v12e: per second in the docking phase, exp(-mean squared error of all joints to goal_reach.dock_reference / sigma); weight
    task.DOCK_IMITATION_RATE."""
    data=env.scene['robot'].data;default=data.default_joint_pos.torch
    mask=torch.zeros_like(default,dtype=torch.bool);mask[:,env.fold_ids]=True
    elapsed=(env.episode_length_buf*env.step_dt-env.reach_time).nan_to_num(0.).clamp_min(0.)
    reference=task.dock_reference(env.dock_ref_start,default,mask,elapsed)
    error=(data.joint_pos.torch-reference).square().mean(-1)
    return torch.exp(-error/task.DOCK_IMITATION_SIGMA)*((env.dock.phase>=2)&~env.dock.failed).float()


def dock_still(env):
    """Dock skill (5400): per second in the docking phase with the belly low, exp(-(speed / 0.05)^2) x exp(-(angular speed / 0.2)^2)."""
    s=env.dock_sample;low=(s['belly_clearance_m']<=task.DOCK_STILL_CLEARANCE_M)&(env.dock.phase>=2)&~env.dock.failed
    return low.float()*torch.exp(-(s['linear_speed']/.05).square())*torch.exp(-(s['angular_speed']/.2).square())


def dock_ready(env):
    """Dock skill (6000 validation): per second, the hold's pose clauses without the stillness: folded, clearance -0.005..0.10 m, inside, 3+ feet."""
    from loadshift_q.docking import HFE_MIN,KFE_MIN,BELLY_CLEARANCE_MAX,RADIUS
    s=env.dock_sample;c=s['belly_clearance_m']
    pose=(s['min_hfe_abs']>=HFE_MIN)&(s['min_kfe_abs']>=KFE_MIN)&(c>=-.005)&(c<=BELLY_CLEARANCE_MAX)&(env.distance<RADIUS)&(s['feet_supported']>=3)
    return (pose&(env.dock.phase>=2)&~env.dock.failed).float()


def dock_calm(env):
    """Dock skill (5400): per second in the docking phase with the belly low, the squared action change (weight -DOCK_CALM_WEIGHT)."""
    s=env.dock_sample;low=(s['belly_clearance_m']<=task.DOCK_STILL_CLEARANCE_M)&(env.dock.phase>=2)&~env.dock.failed
    return low.float()*(env.action_manager.action-env.action_manager.prev_action).square().sum(-1)


def pose_error(env):
    """Mean squared joint error (rad^2) to the default standing pose."""
    data=env.scene['robot'].data
    return (data.joint_pos.torch-data.default_joint_pos.torch).square().mean(-1)


def approach_arrival(env):
    """Approach skill: one-off at the qualified stop, task.approach_quality_pose of its place and standard pose; weight task.APPROACH_STOP_BONUS."""
    fresh=(env.reach_arrived & (env._reach_tick==env.episode_length_buf) & ~delivery_failure(env)).float()
    return fresh*task.approach_quality_pose(env.distance,env.stance_now,pose_error(env))/env.step_dt


def goal_pose(env):
    """Approach skill (2026-10-16): per second within GOAL_POSE_ZONE_M of the goal, standing in the default pose: 3+ feet down x
    exp(-(speed / 0.1)^2) x task.standard_pose; weight task.GOAL_POSE_RATE."""
    feet=(env.dock_sample['feet_supported']>=3).float()
    near=(env.distance<task.GOAL_POSE_ZONE_M).float()
    return near*feet*torch.exp(-(env.horizontal_speed/.1).square())*task.standard_pose(env.stance_now,pose_error(env))


def stand_after_stop(env):
    """Approach skill: per second after the qualified stop, 3+ feet down x exp(-(speed / 0.05)^2) x exp(-(stance / 0.12)^2)."""
    feet=(env.dock_sample['feet_supported']>=3).float()
    return env.reach_arrived.float()*feet*torch.exp(-(env.horizontal_speed/.05).square())*torch.exp(-(env.stance_now/task.APPROACH_STANCE_WIDTH).square())


def approach_done(env):
    """Approach skill: the episode ends task.APPROACH_HOLD_S after the qualified stop (no docking)."""
    env._command()
    return env.reach_arrived&((env.episode_length_buf*env.step_dt-env.reach_time)>=task.APPROACH_HOLD_S)


def approach_contacts(env, threshold, sensor_cfg):
    """Thigh contacts before the qualified stop only (dock skill, 2026-10-14): the 2.9 x default fold brings the knees to the foot level."""
    return mdp.undesired_contacts(env,threshold,sensor_cfg)*(env.dock.phase<2)


def docked_reward(env):
    """goal-reach-v12: one-off at the step the 1 s belly hold is verified; weight task.DOCK_BONUS."""
    return ((env.dock.phase==4)&(env._telemetry_previous_phase<4)&~env.dock.failed).float()/env.step_dt


def crouch_away(env):
    """goal-reach-v12: whole-body crouching away from the goal (isaac.delivery.approach_crouch); weight -task.APPROACH_CROUCH_WEIGHT."""
    from loadshift_q.isaac.delivery import approach_crouch
    return approach_crouch(env)


def settled_end(env):
    """Training only, a subset of `arrived`: the settle phase ended with the stance settled."""
    env._command()
    return torch.zeros_like(env.reach_arrived) if env.cfg.evaluation else env.settle.settled


def settle_timeout_end(env):
    """Training only, a subset of `arrived`: task.SETTLE_S passed after the supported stop without a settled stance. No bonus, no failure."""
    env._command()
    return torch.zeros_like(env.reach_arrived) if env.cfg.evaluation else env.settle.over&~env.settle.settled


def expired(env):
    env._command()
    return task.timeout(env.episode_length_buf*env.step_dt,env.reach_limit,env.reach_arrived)


def _recorded_end(env, triggered, name):
    """Training ends at the trigger. A formal mission ends FALL_RECORD_S after the first trigger, so the clip shows what followed."""
    if not env.cfg.evaluation:return triggered
    first=getattr(env,name);now=env.episode_length_buf*env.step_dt
    first=torch.where(triggered&torch.isnan(first),now,first);setattr(env,name,first)
    return (now-first)>=task.FALL_RECORD_S


def fall_end(env):
    """Training ends at any unsafe body contact (dock.failed). A formal mission (user 2026-10-20, devlog 218) ends only after a fall, a tilt past
    task.FALL_TILT_DEG: a body bump the robot recovers from no longer cuts the clip 5 s later (3200 trial 8 stopped 0.48 m short)."""
    if not env.cfg.evaluation:return unsafe_contact(env)
    g=env.scene["robot"].data.projected_gravity_b.torch
    fallen=torch.rad2deg(torch.acos((-g[:,2]).clamp(-1.,1.)))>task.FALL_TILT_DEG
    return _recorded_end(env,fallen,'fall_time')


def cargo_end(env):
    return _recorded_end(env,cargo_lost(env),'cargo_lost_time')


def stuck_end(env):
    """Training only (stage-5 600): the geodesic distance has not improved by task.STUCK_PROGRESS_M for task.STUCK_WINDOW_S, outside 0.5 m
    of the goal and before the stop. Tracks the best distance (idempotent within a step)."""
    env._command()
    if env.cfg.evaluation or not hasattr(env,'stuck_best'):return torch.zeros_like(env.reach_arrived)
    now=env.episode_length_buf*env.step_dt
    better=torch.isfinite(env.geo_distance)&(env.geo_distance<env.stuck_best-task.STUCK_PROGRESS_M)
    env.stuck_best=torch.where(better,env.geo_distance,env.stuck_best);env.stuck_since=torch.where(better,now,env.stuck_since)
    return ~env.reach_arrived&(env.distance>.5)&((now-env.stuck_since)>=task.STUCK_WINDOW_S)


def off_area_end(env):
    """The body is more than cfg.off_area_m outside its 8 x 8 m tile, before the stop. Training (stage-8 200): task.OFF_AREA_M with the fall
    penalty. Formal missions and the validation batch (stage-8 400, the work-area geofence): task.OFF_AREA_EVAL_M, an undelivered end."""
    grid=getattr(env,'geodesic_grid',None)
    if grid is None:return torch.zeros_like(env.reach_arrived)
    xy=env.scene['robot'].data.root_link_pos_w.torch[:,:2]
    local=xy-grid.origins[torch.arange(env.num_envs,device=xy.device)%len(grid.distances)]
    depth=torch.linalg.vector_norm(torch.clamp(torch.maximum(-local,local-8.),min=0.),dim=-1)
    return ~env.reach_arrived&(depth>getattr(env.cfg,'off_area_m',task.OFF_AREA_M))


def body_bump(env):
    """Training (stage-8 400, trainlog 131): body contact over 1 N before the supported stop, on a step that is not a fall or cargo loss;
    weight -task.BODY_BUMP_RATE per second. The bump no longer ends the episode (train_recover_contacts)."""
    contact=mdp.illegal_contact(env,1.,env.base_sensor_cfg)
    return (contact&(env.dock.phase<2)&~delivery_failure(env)).float()


def off_area_reward(env):
    """One-off at the off-area end, weight -200 (the failure penalty); not on a step that is already a fall or a cargo loss."""
    return (off_area_end(env)&~delivery_failure(env)).float()/env.step_dt


def give_up_cost(left):
    """Stuck and near-stall end cost in timeout-penalty units: 1 + the time and stall costs left until the deadline, at least the fall
    penalty (task.STUCK_COST_FLOOR, trainlog 139)."""
    return (1.+task.STUCK_COST_RATE*left/task.TIMEOUT_PENALTY).clamp_min(task.STUCK_COST_FLOOR/task.TIMEOUT_PENALTY)


def stuck_reward(env):
    """One-off at the stuck end, weight -task.TIMEOUT_PENALTY: give_up_cost of the time left until the deadline."""
    if not hasattr(env,'stuck_best'):return torch.zeros_like(env.distance)
    now=env.episode_length_buf*env.step_dt
    left=(env.reach_limit-now).clamp_min(0.)
    hit=~env.reach_arrived&(env.distance>.5)&((now-env.stuck_since)>=task.STUCK_WINDOW_S)&~delivery_failure(env)
    return hit.float()*give_up_cost(left)/env.step_dt


def stuck_ramp_reward(env):
    """Training (trainlog 145): task.stuck_ramp of the time since the last stuck progress, outside 0.5 m and before the stop; weight -1."""
    if not hasattr(env,'stuck_best'):return torch.zeros_like(env.distance)
    active=~env.reach_arrived&(env.distance>.5)&~delivery_failure(env)
    return active.float()*task.stuck_ramp(env.episode_length_buf*env.step_dt-env.stuck_since)


def near_stall_end(env):
    """Training only (trainlog 138): before the stop, task.NEAR_STALL_S below task.NEAR_STALL_SPEED within task.NEAR_STALL_ZONE_M of the goal and
    outside the stop radius. Keeps the start of the still spell (idempotent within a step) and the hit for near_stall_reward."""
    env._command()
    if env.cfg.evaluation or not hasattr(env,'near_since'):return torch.zeros_like(env.reach_arrived)
    now=env.episode_length_buf*env.step_dt
    still=~env.reach_arrived&(env.distance>env.stop_radius)&(env.distance<=task.NEAR_STALL_ZONE_M)&(env.horizontal_speed<task.NEAR_STALL_SPEED)
    env.near_since=torch.where(still,torch.where(torch.isnan(env.near_since),now,env.near_since),torch.full_like(env.near_since,float('nan')))
    env.near_hit=still&((now-env.near_since)>=task.NEAR_STALL_S)
    return env.near_hit


def near_stall_reward(env):
    """One-off at the near-stall end, weight -task.TIMEOUT_PENALTY: the stuck end's cost (give_up_cost)."""
    hit=getattr(env,'near_hit',None)
    if hit is None:return torch.zeros_like(env.distance)
    left=(env.reach_limit-env.episode_length_buf*env.step_dt).clamp_min(0.)
    return (hit&~delivery_failure(env)).float()*give_up_cost(left)/env.step_dt


def dwelled(env):
    """Training only: DWELL_S after the first entry into the goal circle without a qualified stop the episode ends (terminal, no bonus)."""
    env._command()
    if env.cfg.evaluation:return torch.zeros_like(env.reach_arrived)
    return ~env.reach_arrived&((env.episode_length_buf*env.step_dt-env.circle_time)>=task.DWELL_S)


def geodesic_progress(env):
    # trainlog 117 (2026-10-23): the direction-efficient progress of trainlog 116 is withdrawn (validation 0.759 -> 0.732 -> 0.702, body contact
    # 0.080 -> 0.114 over 370 updates, path ratio 1.71 -> 1.62); task.progress(speed=...) stays available.
    return task.progress(env.previous_geo,env.geo_distance,env.step_dt,env.reach_arrived)


def arrival_reward(env):
    """One-off at the step that confirms the supported stop; weight task.ARRIVAL_BONUS = 100 (v6; v5 paid 50 and split the other 50 off to settled_reward),
    times task.arrival_quality of the stop: its distance to the centre and its stance offset (goal-reach-v7, 0.6..1.4)."""
    fresh=(env.reach_arrived & (env._reach_tick==env.episode_length_buf) & ~delivery_failure(env)).float()
    return fresh*task.arrival_quality(env.distance,env.stance_now)/env.step_dt


def plan_obs(env):
    """Planned stepping (2026-10-28): task.plan_inputs of the latest plan. The route waypoints relative to the base and, per foot, the
    planned foothold minus the foot (a swinging foot keeps the foothold it lifted off for), both in the base yaw frame, and the feasible flags."""
    if not hasattr(env,'plan_contacts'):return torch.zeros(env.num_envs,task.PLAN_INPUTS,device=env.device)  # the managers size the terms first
    data=env.scene['robot'].data;base=data.root_link_pos_w.torch;yaw=math_utils.yaw_quat(data.root_link_quat_w.torch)
    feet=data.body_link_pos_w.torch[:,env.foot_body_ids];swinging=~env.plan_contacts
    target=torch.where(swinging[...,None],env.swing_targets,env.plan_targets);feasible=torch.where(swinging,env.swing_feasible,env.plan_feasible)
    def to_base(v):
        n=v.shape[1];return math_utils.quat_apply_inverse(yaw[:,None].expand(-1,n,-1).reshape(-1,4),v.reshape(-1,3)).view(v.shape)
    way=torch.cat((env.plan_waypoints-base[:,None,:2],torch.zeros_like(env.plan_waypoints[...,:1])),-1)
    return task.plan_inputs(to_base(way)[...,:2],to_base(target-feet),feasible)


def foot_contacts(env):
    return torch.linalg.vector_norm(env.scene['contact_forces'].data.net_normal_forces_w.torch[:,env.foot_sensor_ids],dim=-1)>1.


def foothold_reward(env):
    """Planned stepping: task.foothold_score of every foot that lands this step after swinging to a feasible foothold, per second (one
    touchdown pays the term weight times its score)."""
    if not hasattr(env,'plan_contacts'):return torch.zeros(env.num_envs,device=env.device)
    landed=foot_contacts(env)&~env.plan_contacts&env.swing_feasible&(env.swing_steps>=round(task.MIN_SWING_S/env.step_dt))
    feet=env.scene['robot'].data.body_link_pos_w.torch[:,env.foot_body_ids]
    # 2026-11-09: only a real step scores (task.MIN_STEP_M from the lift-off point; nan after a reset compares False)
    if task.MIN_STEP_M:landed=landed&(torch.linalg.vector_norm(feet[...,:2]-env.swing_start[...,:2],dim=-1)>=task.MIN_STEP_M)
    error=torch.linalg.vector_norm(feet[...,:2]-env.swing_targets[...,:2],dim=-1)
    return (task.foothold_score(error)*landed).sum(-1)/env.step_dt


def landed_feet(env):
    """Feet [B, 4] that touch down this step after a real swing (at least task.MIN_SWING_S in the air); the planner's flags play no part."""
    return foot_contacts(env)&~env.plan_contacts&(env.swing_steps>=round(task.MIN_SWING_S/env.step_dt))


def touchdown_badness(env, xy):
    """touchdown_quality badness 0..1 of the ground-truth cells under world xy [..., 2] (nearest cell); 0 without a grid."""
    grid=getattr(env,'touch_badness',None)
    if grid is None:return torch.zeros_like(xy[...,0])
    values,origin,res=grid;nx,ny=values.shape
    i=((xy[...,0]-origin[0])/res).round().long().clamp(0,nx-1);j=((xy[...,1]-origin[1])/res).round().long().clamp(0,ny-1)
    return values[i,j].float()/255.


def touchdown_bad_reward(env):
    """Stepping-v3: the badness of every foot that lands this step, per second (weight -task.TOUCHDOWN_BAD_WEIGHT: one landing on a rim or
    in a hole costs the weight, one on a hold nothing)."""
    if not hasattr(env,'plan_contacts'):return torch.zeros(env.num_envs,device=env.device)
    feet=env.scene['robot'].data.body_link_pos_w.torch[:,env.foot_body_ids]
    return (touchdown_badness(env,feet[...,:2])*landed_feet(env)).sum(-1)/env.step_dt


def stumbling_feet(env):
    """Feet [B, 4] whose contact pushes sideways into a face: horizontal force above task.STUMBLE_RATIO x the vertical, above STUMBLE_MIN_N."""
    force=env.scene['contact_forces'].data.net_normal_forces_w.torch[:,env.foot_sensor_ids]
    return (torch.linalg.vector_norm(force[...,:2],dim=-1)>task.STUMBLE_RATIO*force[...,2].abs())&(torch.linalg.vector_norm(force,dim=-1)>task.STUMBLE_MIN_N)


def stumble_reward(env):
    """Stepping-v3: the number of stumbling feet (weight -task.STUMBLE_WEIGHT per foot-second)."""
    if not hasattr(env,'plan_contacts'):return torch.zeros(env.num_envs,device=env.device)  # the managers may size the terms first
    return stumbling_feet(env).float().sum(-1)


def foot_slip(env):
    """Stepping (2026-11-09): the horizontal speed [m/s] of every foot in contact, summed over the feet (weight -task.FOOT_SLIP_WEIGHT):
    a loaded foot that slides is scuffing along a face instead of standing on a hold."""
    speed=torch.linalg.vector_norm(env.scene['robot'].data.body_link_lin_vel_w.torch[:,env.foot_body_ids,:2],dim=-1)
    return (speed*foot_contacts(env)).sum(-1)


def route_heading_active(env):
    """The worlds route_heading_reward scores: on the way (not stopped, beyond task.ROUTE_HEADING_NEAR_M) with a route that moves."""
    return ~env.reach_arrived&~env.plan_blocked&(env.distance>task.ROUTE_HEADING_NEAR_M)


def route_heading_reward(env):
    """Planned stepping (s7 3800 review, 2026-10-29): task.route_heading_score of the walking robot against the planned route heading,
    per second, weight task.ROUTE_HEADING_WEIGHT (a penalty: 0 on the route)."""
    if not hasattr(env,'plan_heading') or not hasattr(env,'reach_arrived'):return torch.zeros(env.num_envs,device=env.device)
    velocity=env.scene['robot'].data.root_lin_vel_w.torch[:,:2]
    return task.route_heading_score(velocity,env.plan_heading)*route_heading_active(env)


def near_goal_obs(env):
    """Three near-goal inputs at a 1 m scale (task.near_goal_inputs): the goal in the base yaw frame and its horizontal distance."""
    if not hasattr(env,'goal'):return torch.zeros(env.num_envs,task.NEAR_INPUTS,device=env.device)
    data=env.scene['robot'].data;delta=observed_goal(env)-data.root_link_pos_w.torch  # onboard: the believed goal
    local=math_utils.quat_apply_inverse(math_utils.yaw_quat(data.root_link_quat_w.torch),delta)
    stopped=env.reach_arrived if hasattr(env,'reach_arrived') else None
    since=(env.episode_length_buf*env.step_dt-env.reach_time) if stopped is not None else None
    return task.near_goal_inputs(local[:,:2],torch.linalg.vector_norm(delta[:,:2],dim=-1),stopped,since)


def settling(env):
    """The settle phase: from the supported-stop step through the step that ends it (goal-reach-v5)."""
    return env.settle.in_phase(env.reach_arrived,env.episode_length_buf)


def settled_reward(env):
    """One-off at the step the stance is settled (the curriculum target env.settle_offset held task.SETTLE_HOLD_S); weight task.SETTLED_BONUS = 50, on top of the arrival bonus."""
    return (env.settle.settled & (env.settle.settled_tick==env.episode_length_buf) & ~delivery_failure(env)).float()/env.step_dt


def settle_pose(env):
    """Per second while settling, weight 5: exp(-(mean foot offset from the nominal stance / 0.25 m)^2). The nominal stance pays 5/s, the
    0.12 m floor of the target 4.0/s and the 0.24..0.30 m mid-stride pose of the 3rd-stage 1000..2600 stops 1.2..2.0/s. The formula does not follow the
    curriculum target (goal-reach-v6)."""
    return settling(env).float()*task.settle_pose(env.stance_now)


def failure_reward(env):return delivery_failure(env).float()/env.step_dt
def timeout_reward(env):return (expired(env)&~delivery_failure(env)).float()/env.step_dt
def undelivered_reward(env):
    """goal-reach-v12b: one-off when the episode ends in the circle without a delivery (dwell, or dock_timeout after the stop); weight -50."""
    return ((dwelled(env)|dock_timeout(env))&~delivery_failure(env)).float()/env.step_dt if task.LEARNED_DOCKING else torch.zeros_like(env.distance)
def time_cost(env):
    """-1/s until the supported stop and also through the settle phase, so the policy tidies quickly (v5)."""
    return torch.ones_like(env.distance) if task.LEARNED_DOCKING else ((~env.reach_arrived)|settling(env)).float()
def stall_reward(env):return task.stall(env.horizontal_speed,env.geo_distance)*(~env.reach_arrived)
def stand_pose(env):
    """goal-reach-v9: sum |q - q_default| (rad) per second, while slow near the goal before the stop and through the settle phase; weight -1."""
    data=env.scene['robot'].data;ids=env.action_manager.get_term('joint_pos')._joint_ids
    deviation=(data.joint_pos.torch[:,ids]-data.default_joint_pos.torch[:,ids]).abs().sum(-1)
    near=(~env.reach_arrived)&(env.distance<task.STAND_POSE_ZONE_M)&(env.horizontal_speed<task.STAND_POSE_SPEED)
    return deviation*(near|settling(env)).float()
def near_goal_reward(env):
    """goal-reach-v8: per second, 1 - tanh(d/0.3) within 1.5 m of the goal, until the stop and through the settle phase; weight 3."""
    return task.near_goal(env.distance)*(torch.ones_like(env.reach_arrived) if task.LEARNED_DOCKING else ((~env.reach_arrived)|settling(env))).float()
def braking(env):
    """Speed above the cargo-safe braking curve near the goal (task.brake_excess), per second; the weight is -5 (2026-10-13 stable stop).
    The measured 1.39 m/s at 0.5 m is 0.5 m/s over the 0.89 m/s curve: -2.5/s, more than the -1/s time cost of braking gently."""
    return task.brake_excess(env.horizontal_speed,env.distance)*(~env.reach_arrived)
def stop_ready(env):
    """Each step inside the brake radius that meets the supported-stop clauses (dock.stopped_s grows) before the 0.5 s stop qualifies.
    goal-reach-v2 diagnostic 2026-10-12: the stage-3 policy trotted in place in the circle and kept the clauses for 2 steps at most, so the
    +100 at 0.5 s was out of reach. Weight 10/s: with gamma .99 at 20 ms (about 2 s) repeated partial stops are worth under 20 < 100."""
    return ((env.dock.stopped_s>0)&(env.dock.phase<2)&~env.reach_arrived).float()
def stance(env):
    """Smooth guidance to the supported stop inside the brake radius: share of feet in contact times exp(-(speed/0.1 m/s)^2). A trot in
    place (2 feet, 0.13 m/s) earns about 0.09, a stance (4 feet, 0.02 m/s) about 0.96 (2026-10-12, stage 3 814: stop_ready alone stayed at
    0 arrivals in 115 updates with action std 0.5)."""
    return (env.dock_sample['feet_supported'].float()/4)*torch.exp(-(env.horizontal_speed/.1).square())*((env.dock.phase==1)&~env.reach_arrived).float()


def feet_air_time(env, threshold=.5):
    sensor=env.scene['contact_forces'];ids=env.foot_sensor_ids
    contact=sensor.compute_first_contact(env.step_dt).torch[:,ids]
    return ((sensor.data.last_air_time.torch[:,ids]-threshold)*contact).sum(-1)*(env.distance>.25)


SETTLE_REFERENCE=task.SETTLE_OFFSET_REF  # the class body below names a field `task`, so the module is not reachable there
TRAIN_RECOVER=task.TRAIN_RECOVER_CONTACTS
OFF_AREA_TRAIN=task.OFF_AREA_M


@configclass
class GoalReachCfg(DeliveryCfg):
    recover_approach_contacts: bool = True  # formal missions (BatchedDockingState): a recovered bump before the stop does not void the belly hold
    train_recover_contacts: bool = TRAIN_RECOVER  # stage-8 400 (trainlog 131): training and validation recover the same way
    off_area_m: float = OFF_AREA_TRAIN  # make_cfg sets task.OFF_AREA_EVAL_M for formal missions and the validation batch
    task: str = task.TASK
    bridge_practice: bool = False
    full_missions_only: bool = True
    settle_offset: float = SETTLE_REFERENCE  # the settle target of this env (goal-reach-v6): the curriculum value in training, the checkpoint's in a formal mission
    # The learner's stage (-1: cfg.level). A replay batch runs an earlier stage's terrain (cfg.level) but the command scaffold follows the learner
    # (stage-4 400 review: a stage-1 replay at stage count 285 got alpha 0.915 and the policy a walking command it never sees at stage 4).
    learner_level: int = -1

    def sync_perception(self):
        policy=self.observations.policy
        # scan_known too (2026-10-26, s7 2000 collapse): a second call kept it from the first one ahead of the re-added terms, at column 48
        for name in ('height_scan','goal_relative','remaining_time','coarse_scan','history','near_goal','scan_known','plan'):policy.__dict__.pop(name,None)
        policy.dock_phase=None
        policy.height_scan=ObservationTermCfg(func=height_scan)
        policy.goal_relative=ObservationTermCfg(func=goal_relative)
        policy.remaining_time=ObservationTermCfg(func=remaining_time)
        policy.coarse_scan=ObservationTermCfg(func=height_scan,params={'coarse':True})
        policy.history=ObservationTermCfg(func=history)
        policy.near_goal=ObservationTermCfg(func=near_goal_obs)  # 2026-10-14: goal-reach-704-v2, after the 701 inputs; v12f 706-v3 adds the stop flag and docking time
        self.observations.privileged=ObservationGroupCfg(concatenate_terms=True,enable_corruption=False)
        self.observations.privileged.payload=ObservationTermCfg(func=privileged)
        if task.ONBOARD_PERCEPTION:  # 2026-10-23: the actor sees the onboard map and its known flags; the critic also sees the ground truth
            policy.goal_relative=ObservationTermCfg(func=goal_relative_observed)
            policy.scan_known=ObservationTermCfg(func=scan_known)
            if task.PLANNED_STEPPING:policy.plan=ObservationTermCfg(func=plan_obs)  # 2026-10-28: the onboard route and footholds (1136 layout)
            self.observations.privileged.truth_scans=ObservationTermCfg(func=truth_scans)

    def __post_init__(self):
        super().__post_init__()
        self.bridge_practice=False;self.scene.num_envs=task.NUM_ENVS
        self.full_missions_only=not task.DOCK_PRACTICE  # v12d: training also draws the 0 m docking practice (formal missions are full missions)
        self.zero_fraction=1. if task.DOCK_SKILL else None  # dock skill: every training world practises docking at its goal
        for name in list(self.rewards.__dict__):setattr(self.rewards,name,None)
        for name,func,weight in (('geodesic_progress',geodesic_progress,4.),('arrival',arrival_reward,task.STOP_BONUS_V12 if task.LEARNED_DOCKING else task.ARRIVAL_BONUS),('docking',docking_reward,task.DOCK_PROGRESS_WEIGHT),('docked',docked_reward,task.DOCK_BONUS),('dock_imitation',dock_imitation,task.DOCK_IMITATION_RATE),('dock_still',dock_still,task.DOCK_STILL_RATE),('dock_calm',dock_calm,-task.DOCK_CALM_WEIGHT),('dock_ready',dock_ready,task.DOCK_READY_RATE),('undelivered',undelivered_reward,-task.UNDELIVERED_PENALTY),('crouch_away',crouch_away,-task.APPROACH_CROUCH_WEIGHT),
                ('time',time_cost,-1.),('stall',stall_reward,-1.),('near_goal',near_goal_reward,3.),('stop_ready',stop_ready,10.),('stance',stance,5.),('braking',braking,-task.BRAKING_WEIGHT),('failure',failure_reward,-200.),('timeout',timeout_reward,-50.),
                ('lin_vel_z_l2',mdp.lin_vel_z_l2,-2.),('ang_vel_xy_l2',mdp.ang_vel_xy_l2,-.05),
                ('dof_torques_l2',mdp.joint_torques_l2,-1e-5),('dof_acc_l2',mdp.joint_acc_l2,-2.5e-7),
                ('action_rate_l2',mdp.action_rate_l2,-.01),('cargo_motion',cargo_motion,-.05)):
            setattr(self.rewards,name,RewardTermCfg(func=func,weight=weight))
        self.rewards.feet_air_time=RewardTermCfg(func=feet_air_time,weight=.125,params={'threshold':.5})
        if task.PLANNED_STEPPING:
            self.rewards.foothold=RewardTermCfg(func=foothold_reward,weight=task.FOOTHOLD_WEIGHT)
            if task.FOOT_SLIP_WEIGHT:self.rewards.foot_slip=RewardTermCfg(func=foot_slip,weight=-task.FOOT_SLIP_WEIGHT)  # 2026-11-09
            if task.TOUCHDOWN_BAD_WEIGHT:self.rewards.touchdown_bad=RewardTermCfg(func=touchdown_bad_reward,weight=-task.TOUCHDOWN_BAD_WEIGHT)  # stepping-v3
            if task.STUMBLE_WEIGHT:self.rewards.stumble=RewardTermCfg(func=stumble_reward,weight=-task.STUMBLE_WEIGHT)  # stepping-v3
            if task.ROUTE_HEADING_WEIGHT:self.rewards.route_heading=RewardTermCfg(func=route_heading_reward,weight=task.ROUTE_HEADING_WEIGHT)  # withdrawn at s7 4263
        self.rewards.undesired_contacts=RewardTermCfg(func=approach_contacts,weight=-1.,params={'threshold':1.,'sensor_cfg':SceneEntityCfg('contact_forces',body_names='.*THIGH')})
        self.terminations.arrived=TerminationTermCfg(func=reached)
        self.terminations.dock_timeout=TerminationTermCfg(func=dock_timeout)  # v12: the settle phase and the scripted lowering are gone
        self.terminations.time_out=TerminationTermCfg(func=expired,time_out=True)
        self.terminations.dwell=TerminationTermCfg(func=dwelled)
        self.terminations.base_contact=TerminationTermCfg(func=fall_end)
        self.terminations.cargo_lost=TerminationTermCfg(func=cargo_end)
        if task.APPROACH_SKILL and not self.evaluation:
            # approach skill (2026-10-15): the locomotion policy alone, full missions, braking and stop pose; no docking terms
            self.zero_fraction=0.
            for name in ('docking','docked','dock_imitation','dock_still','dock_calm','dock_ready'):setattr(self.rewards,name,None)
            self.rewards.arrival=RewardTermCfg(func=approach_arrival,weight=task.APPROACH_STOP_BONUS)
            self.rewards.stand_after_stop=RewardTermCfg(func=stand_after_stop,weight=task.APPROACH_STAND_RATE)
            self.rewards.goal_pose=RewardTermCfg(func=goal_pose,weight=task.GOAL_POSE_RATE)  # 2026-10-16: stand in the default pose at the goal
            self.rewards.braking.weight=-task.APPROACH_BRAKING_WEIGHT
            self.terminations.approach_done=TerminationTermCfg(func=approach_done)
            self.terminations.stuck=TerminationTermCfg(func=stuck_end)  # stage-5 600: training only, another attempt instead of standing to the deadline
            self.rewards.stuck=RewardTermCfg(func=stuck_reward,weight=-task.TIMEOUT_PENALTY)
            if task.STUCK_RAMP_TOTAL:self.rewards.stuck_ramp=RewardTermCfg(func=stuck_ramp_reward,weight=-1.)  # trainlog 145
            if task.NEAR_STALL_S:  # trainlog 138: training only, standing just outside the circle ends like the stuck end
                self.terminations.near_stall=TerminationTermCfg(func=near_stall_end)
                self.rewards.near_stall=RewardTermCfg(func=near_stall_reward,weight=-task.TIMEOUT_PENALTY)
            self.terminations.off_area=TerminationTermCfg(func=off_area_end)  # stage-8 200: training only, leaving the work area ends like a fall
            self.rewards.off_area=RewardTermCfg(func=off_area_reward,weight=-200.)
            if task.TRAIN_RECOVER_CONTACTS:self.rewards.body_bump=RewardTermCfg(func=body_bump,weight=-task.BODY_BUMP_RATE)


class GoalReachEnv(DeliveryEnv):
    def __init__(self,cfg,**kwargs):
        super().__init__(cfg,**kwargs)
        zeros=lambda *s:torch.zeros(self.num_envs,*s,device=self.device)
        # goal-reach-v6: the settle target (a curriculum in training, the checkpoint's value in a formal mission) and the supported-stop radius
        # (task.TRAIN_STOP_RADIUS in training, the 0.25 m destination circle in a formal mission). The trainer updates settle_offset between updates.
        self.settle_offset=float(cfg.settle_offset);self.stop_radius=task.stop_radius(cfg.evaluation)
        self.geodesic_grid=None;self.geo_distance=zeros();self.previous_geo=zeros();self.geo_start=zeros()
        self.reach_arrived=zeros().bool();self.reach_time=torch.full_like(self.distance,float('nan'));self.reach_limit=torch.ones_like(self.distance)
        self.circle_time=torch.full_like(self.distance,float('nan'));self.velocity_avg=zeros(2)
        self.stuck_best=torch.full_like(self.distance,float('inf'));self.stuck_since=zeros()  # stuck end (stage-5 600): best geodesic and its time
        self.near_since=torch.full_like(self.distance,float('nan'));self.near_hit=zeros().bool()  # near-stall end (trainlog 138)
        self.fall_time=torch.full_like(self.distance,float('nan'));self.cargo_lost_time=self.fall_time.clone()
        self._reach_tick=torch.full_like(self.episode_length_buf,-1);self._metric_tick=self._reach_tick.clone()
        self.proprio_history=zeros(8,30);self.payload_mass=torch.full_like(self.distance,cfg.cargo_mass);self.payload_friction=torch.full_like(self.distance,.08)
        if task.ONBOARD_PERCEPTION:  # 2026-10-23: the onboard elevation map (memory), its depth rays, the goal drift and the sensing clock
            self.onboard_map=om.RollingMap(self.num_envs,self.device)
            self.onboard_points=torch.cat((task.scan_offsets(self.device),task.scan_offsets(self.device,True)))  # the fine and coarse scan points
            self.goal_drift=zeros(2);self.onboard_fresh=torch.ones(self.num_envs,dtype=torch.bool,device=self.device);self.onboard_step=0
        if task.PLANNED_STEPPING:  # 2026-10-28: the replanned route and footholds, the trail, the swing targets and the touchdown tally
            names=self.scene['robot'].body_names;feet_names=[names[i] for i in self.foot_body_ids]
            if [n[:2] for n in feet_names]!=['LF','LH','RF','RH']:raise RuntimeError(f'route_field expects the feet LF, LH, RF, RH, got {feet_names}')
            # the trail on the 0.2 m route grid (32 x 32 cells for the same 6.4 m): a quarter of the 0.1 m map's 168 MB at 5120 worlds
            self.trail=rf.TrailMap(self.num_envs,self.device,cells=32,resolution=rf.ROUTE_CELL_M);self.trail_xy=torch.full((self.num_envs,2),float('nan'),device=self.device)
            self.plan_waypoints=zeros(3,2);self.plan_targets=zeros(4,3);self.plan_feasible=zeros(4).bool();self.plan_blocked=zeros().bool()
            self.swing_targets=zeros(4,3);self.swing_feasible=zeros(4).bool();self.plan_contacts=torch.ones(self.num_envs,4,dtype=torch.bool,device=self.device)
            self.swing_start=torch.full((self.num_envs,4,3),float('nan'),device=self.device)  # 2026-11-09: the foot at lift-off (task.MIN_STEP_M)
            self.plan_fresh=torch.ones(self.num_envs,dtype=torch.bool,device=self.device);self.plan_tick=0
            self.touchdowns=zeros();self.touchdowns_close=zeros();self.touchdown_error_sum=zeros();self.plan_step_errors=zeros(4)
            # stepping-v3 tallies (every real touchdown, planner or not): count, badness sum, bad (> 0.5) count, stumbling foot-steps
            self.landings=zeros();self.landing_bad_sum=zeros();self.landing_bad=zeros();self.stumble_steps=zeros();self.step_badness=zeros(4)
            self.swing_steps=torch.zeros(self.num_envs,4,dtype=torch.long,device=self.device);self.plan_heading=zeros()
        self.base_com_offset=zeros(3);self.next_impulse=zeros();self.dock_start=zeros(12);self.dock_progress=zeros()
        # Scripted lowering state: commanded joints, foot positions in the body frame at the stop, world up in that frame, descent.
        self.dock_q=zeros(12);self.dock_offset=zeros(12);self.dock_feet_b=zeros(4,3);self.dock_up_b=zeros(3);self.dock_drop=zeros()
        self.stop_stance_offset=torch.full_like(self.distance,float('nan'))
        self.dock_ref_start=torch.zeros_like(self.scene['robot'].data.joint_pos.torch)  # v12e: joint angles at the qualified stop (reference start)
        # dock skill (2026-10-14): the joint angles of real qualified stops of full missions, a ring buffer the workflow saves as stop-states.pt;
        # the docking-skill training starts most worlds from these poses (the splayed braking stops included)
        self.stop_bank=torch.zeros(task.STOP_BANK_SIZE,self.dock_ref_start.shape[1],device=self.device);self.stop_bank_count=0
        self.dock_start_bank=self._load_start_bank() if task.DOCK_SKILL and not self.cfg.evaluation else None
        # Settle phase (goal-reach-v5): the policy keeps control after the supported stop. stance_now = mean foot offset from the nominal stance,
        # settle_stance_offset = that offset at the step the phase ended, scripted_step = the step just taken applied the scripted lowering.
        self.settle=task.SettleState(self.num_envs,self.device,self.step_dt);self.stance_now=zeros();self.scripted_step=zeros().bool()
        self.settle_stance_offset=torch.full_like(self.distance,float('nan'))
        names=self.scene['robot'].joint_names;feet=self.scene['robot'].find_bodies('.*FOOT')
        self.leg_joint_ids=torch.tensor([[names.index(f"{n.split('_')[0]}_{j}") for j in ('HAA','HFE','KFE')] for n in feet[1]],device=self.device)
        self.leg_foot_ids=torch.tensor(feet[0],device=self.device)
        # Nominal stance: the spawned default pose, mirrored to one value per axis and signed by the leg name (LF, LH, RF, RH).
        signs=torch.tensor([[1. if n[1]=='F' else -1.,1. if n[0]=='L' else -1.] for n in feet[1]],device=self.device)
        self.nominal_feet_xy=self._feet_in_body()[0][:,:,:2].abs().mean((0,1)).expand(4,2)*signs
        print({'nominal_feet_xy':[[round(v,3) for v in r] for r in self.nominal_feet_xy.tolist()],'feet':list(feet[1])},flush=True)
        self.path_length=zeros();self.last_xy=zeros(2);self.contact_steps=zeros(4);self.low_contact_steps=zeros();self.metric_steps=zeros()
        self.off_tile_steps=zeros();self.off_tile_max=zeros()  # 2026-10-28: time and depth off the 8 x 8 m tile (on the apron)
        # shortcut: 512 completed swings per foot; enlarge if swing_metric_overflow is reported.
        self.last_contacts=zeros(4).bool();self.swing_apex=zeros(4);self.swing_count=zeros(4).long();self.swing_peaks=zeros(4,512)
        self.payload_randomization={'mass':True,'friction':True,'offset':True,'velocity':True,'impulse':True,'base_com':True}
        self.cargo_default_inertia=self.scene['cargo'].data.body_inertia.torch.clone()
        self.base_body_ids=self.scene['robot'].find_bodies('base')[0]
        self.base_default_com=self.scene['robot'].data.body_com_pos_b.torch[:,self.base_body_ids].clone()
        if not cfg.evaluation:
            from isaaclab_newton.physics import NewtonManager as SimulationManager
            model=SimulationManager.get_model();starts=model.shape_world_start.numpy();labels=model.shape_label
            indices=[[i for i in range(int(starts[w]),int(starts[w+1])) if '/Robot/box/' in labels[i] and labels[i].endswith(('/floor','/front','/rear','/left','/right'))] for w in range(self.num_envs)]
            if any(len(i)!=5 for i in indices):raise RuntimeError('Cannot identify per-world tray friction shapes')
            self.tray_shape_ids=torch.tensor(indices,device=self.device)

    def set_geodesic(self,tiles,origins):
        distances=torch.as_tensor(np.stack([t['geodesic'] for t in tiles]),device=self.device)
        starts=torch.tensor([t['origin_xy'] for t in tiles],device=self.device)
        lower={float(t.get('geodesic_lower',0.)) for t in tiles}
        if len(lower)!=1:raise ValueError(f'tiles disagree on the geodesic grid extent: {sorted(lower)}')
        self.geodesic_grid=GeodesicGrid(distances,origins[:,:2]-starts,lower=lower.pop())
        self._command();self.geo_start=self.geo_distance.clone();self.previous_geo=self.geo_distance.clone()
        # stage-5 800 review: the first episode on a new map started the stuck end from the straight-line distance (set before the grid)
        if hasattr(self,'stuck_best'):self.stuck_best=self.geo_distance.clone();self.stuck_since=self.episode_length_buf*self.step_dt

    def close(self):
        self.geodesic_grid=None;self.touch_badness=None
        super().close()

    def _command(self):
        if not hasattr(self,'goal'):return
        data=self.scene['robot'].data;delta=self.goal-data.root_link_pos_w.torch
        self.distance=torch.linalg.vector_norm(delta[:,:2],dim=-1)
        local=math_utils.quat_apply_inverse(math_utils.yaw_quat(data.root_link_quat_w.torch),delta)
        self.command_manager.get_term('base_velocity').vel_command_b[:]=command_alpha(self)*goal_velocity(local[:,:2],self.distance,self.cfg.level)
        if not hasattr(self,'reach_arrived'):return
        self.horizontal_speed=torch.linalg.vector_norm(data.root_lin_vel_w.torch[:,:2],dim=-1)
        self.reach_limit=task.time_limit(self.cfg.level,self.episode_distance)
        tiles=torch.arange(self.num_envs,device=self.device)%len(self.geodesic_grid.distances) if self.geodesic_grid is not None else None
        self.geo_distance=sample_distances(self.geodesic_grid,data.root_link_pos_w.torch[:,:2],tiles) if tiles is not None else self.distance.clone()
        if hasattr(self,'episode_sample_kind'):
            # Practice targets are local; the geodesic grid points to the full mission goal.
            self.geo_distance=torch.where(self.episode_sample_kind==1,self.geo_distance,self.distance)
        now=self.episode_length_buf*self.step_dt
        entered=(self.distance<=task.RADIUS)&torch.isnan(self.circle_time)&(self.episode_length_buf>0)
        self.circle_time[entered]=now[entered]
        # goal-reach-v2 (2026-10-12): the shared docking state machine qualifies the supported stop (stop_trigger held 0.5 s), then judges the
        # scripted belly lowering and the 1 s hold with legal belly contact. Before, the arrival was a 0.3 m/s pass and the phase was overwritten.
        self.dock_sample=self._measure_dock()
        active=(self._metric_tick!=self.episode_length_buf)&(self.episode_length_buf>0)
        velocity=data.root_lin_vel_w.torch[:,:2]
        self.stance_now=self.stance_offset()  # v10: the training stop needs it, so it is measured before the stop is judged
        self.velocity_avg=torch.where(active[:,None],self.velocity_avg+(velocity-self.velocity_avg)*(self.step_dt/task.STOP_SPEED_TAU),self.velocity_avg)
        judged=self._judged_sample()
        self.dock.update(judged,self.step_dt,active)
        fresh=(self.dock.phase>=2)&~self.reach_arrived&(self.episode_length_buf>0)&(now<=self.reach_limit)
        self.reach_arrived|=fresh;self.reach_time[fresh]=now[fresh];self._reach_tick[fresh]=self.episode_length_buf[fresh]
        self.arrival_steps=torch.where(self.reach_arrived,torch.full_like(self.arrival_steps,50),torch.zeros_like(self.arrival_steps))
        self.approach.time_s=self.reach_time.clone()
        self.stance_now=self.stance_offset()
        if bool(fresh.any()):
            self.stop_stance_offset[fresh]=self.stance_now[fresh]
            self.dock_ref_start[fresh]=data.joint_pos.torch[fresh]
            if not self.cfg.evaluation and hasattr(self,'episode_sample_kind'):
                stops=data.joint_pos.torch[fresh&(self.episode_sample_kind==1)]
                if len(stops):
                    slots=(torch.arange(len(stops),device=self.device)+self.stop_bank_count)%task.STOP_BANK_SIZE
                    self.stop_bank[slots]=stops;self.stop_bank_count+=len(stops)
        over=self._settle_step(judged,active)
        # An evaluation lowers the belly (scripted) once the settle phase has ended, from the pose the policy settled into (v5; v4 started it at
        # the supported stop). The lowering starts from the targets the policy commanded, not the measured angles: their difference is the PD
        # offset that carries the body. Starting from the measured angles dropped it, and the body sagged at 0.4-0.6 m/s (stage-3 1000, trials 0/3/5).
        if self.cfg.evaluation and bool(over.any()):
            from loadshift_q.docking import BELLY_CLEARANCE_TARGET
            term=self.action_manager.get_term('joint_pos');start=data.joint_pos.torch.clone();start[:,term._joint_ids]=term.processed_actions
            self.dock_start[over]=start[over];self.dock_progress[over]=0.
            self.dock_q[over]=data.joint_pos.torch[over];self.dock_offset[over]=(start-data.joint_pos.torch)[over]
            feet_b,up_b=self._feet_in_body()
            self.dock_feet_b[over]=feet_b[over];self.dock_up_b[over]=up_b[over]
            self.dock_drop[over]=(self.dock_sample['belly_clearance_m']-BELLY_CLEARANCE_TARGET).clamp_min(0.)[over]
        self._update_metrics()

    def _judged_sample(self):
        """The measurement the supported stop and the settle phase are judged on. v4: the destination circle, not the 0.12 m docking zone. Training
        (goal-reach-v6, v7 = 0.25 m again): the stop radius is task.TRAIN_STOP_RADIUS and the speed is the 0.2 s average; a formal mission keeps the 0.25 m circle and
        the instantaneous speed."""
        judged={**self.dock_sample,'stop_radius':self.stop_radius}
        if not self.cfg.evaluation:
            judged['speed']=torch.linalg.vector_norm(self.velocity_avg,dim=-1)
        return judged

    def _settle_step(self,judged,active):
        """The settle phase of this state refresh (goal-reach-v5). Settled = the supported-stop clauses, judged as the stop is (`judged`: the
        0.2 s average speed and the training stop radius in training, the instantaneous speed and the 0.25 m circle in a formal mission), and a
        mean foot offset from the nominal stance of at most the settle target (self.settle_offset, goal-reach-v6 curriculum), held
        task.SETTLE_HOLD_S within task.SETTLE_S of the stop. The same hold at task.SETTLE_OFFSET_REF is tracked beside it as a diagnostic.
        Returns the worlds whose phase ended in this call."""
        from loadshift_q.docking import stop_trigger
        stop=stop_trigger(judged)
        ready=task.settle_ready(stop,self.stance_now,self.settle_offset);ready_ref=task.settle_ready(stop,self.stance_now,task.SETTLE_OFFSET_REF)
        _,over=self.settle.update(self.reach_arrived,self._reach_tick,ready,self.episode_length_buf,active,begin=self.cfg.evaluation,ready_ref=ready_ref)
        self.settle_stance_offset=torch.where(over,self.stance_now,self.settle_stance_offset)
        return over

    def stance_offset(self):
        """Mean horizontal distance (m) of the four feet from the nominal stance, in the base frame."""
        feet,_=self._feet_in_body()
        return torch.linalg.vector_norm(feet[:,:,:2]-self.nominal_feet_xy,dim=-1).mean(-1)

    def _feet_in_body(self):
        """Foot positions relative to the base in the base frame (N,4,3) and world up in the base frame (N,3)."""
        data=self.scene['robot'].data;rot=math_utils.matrix_from_quat(data.root_link_quat_w.torch).transpose(-1,-2)
        rel=data.body_link_pos_w.torch[:,self.leg_foot_ids]-data.root_link_pos_w.torch[:,None]
        return (rot[:,None]@rel.unsqueeze(-1)).squeeze(-1),rot[:,:,2]

    def _lowering_action(self):
        """Foot-fixed lowering: the feet keep their body-frame positions from the start of the lowering (the end of the settle phase, v5)
        shifted by world up x descent, so the body goes straight down with that attitude until the belly clearance target
        (docking.BELLY_CLEARANCE_TARGET), then holds."""
        from loadshift_q.docking import BELLY_CLEARANCE_TARGET
        data=self.scene['robot'].data;term=self.action_manager.get_term('joint_pos')
        before=task.smoothstep(self.dock_progress)
        lowering=self.settle.started&(self.dock_sample['belly_clearance_m']>BELLY_CLEARANCE_TARGET)
        self.dock_progress=torch.where(lowering,(self.dock_progress+self.step_dt/task.LOWER_S).clamp(max=1.),self.dock_progress)
        after=task.smoothstep(self.dock_progress)
        lift=self.dock_up_b[:,None]*self.dock_drop[:,None,None]
        desired=self.dock_feet_b+lift*after[:,None,None];feedforward=lift*(after-before)[:,None,None]
        actual,_=self._feet_in_body()
        rot=math_utils.matrix_from_quat(data.root_link_quat_w.torch).transpose(-1,-2)
        jac=data.body_link_jacobian_w.torch[:,self.leg_foot_ids,0:3,:]
        cols=6+self.leg_joint_ids
        legs=torch.stack([jac[:,i][:,:,cols[i]] for i in range(4)],1)
        dq=task.ik_step(rot[:,None]@legs,desired-actual,feedforward)
        moved=self.dock_q.clone()
        for i in range(4):moved[:,self.leg_joint_ids[i]]+=dq[:,i]
        self.dock_q=torch.where(self.settle.started[:,None],moved,self.dock_q)
        command=self.dock_q+task.lowering_offset(self.dock_offset,self.settle.lowering_steps(self.episode_length_buf).float()*self.step_dt)
        return (command[:,term._joint_ids]-data.default_joint_pos.torch[:,term._joint_ids])/term.cfg.scale

    def _update_metrics(self):
        data=self.scene['robot'].data;active=(self._metric_tick!=self.episode_length_buf)&(self.episode_length_buf>0)
        if not bool(active.any()):return
        ids=active.nonzero().flatten();xy=data.root_link_pos_w.torch[:,:2]
        self.path_length[ids]+=torch.linalg.vector_norm(xy[ids]-self.last_xy[ids],dim=-1);self.last_xy[ids]=xy[ids]
        contacts=self.dock_sample['foot_contacts'];self.contact_steps[ids]+=((contacts&~self.last_contacts)&(self._metric_tick[:,None]>=0))[ids].float()
        self.low_contact_steps[ids]+=(contacts.sum(-1)<=1)[ids].float();self.metric_steps[ids]+=1
        grid=getattr(self,'geodesic_grid',None)
        if grid is not None and hasattr(self,'off_tile_steps'):
            local=xy[ids]-grid.origins[ids%len(grid.distances)]
            depth=torch.linalg.vector_norm(torch.clamp(torch.maximum(-local,local-8.),min=0.),dim=-1)
            self.off_tile_steps[ids]+=(depth>0).float();self.off_tile_max[ids]=torch.maximum(self.off_tile_max[ids],depth)
        feet=data.body_link_pos_w.torch[:,self.foot_body_ids];clearance=feet[:,:,2]-sample_heights(self.height_grid,feet[:,:,:2])
        self.swing_apex[ids]=torch.where(contacts[ids],self.swing_apex[ids],torch.maximum(self.swing_apex[ids],clearance[ids]))
        ended=(contacts&~self.last_contacts)&active[:,None]&(self._metric_tick[:,None]>=0)
        env,foot=ended.nonzero(as_tuple=True)
        self.swing_peaks[env,foot,self.swing_count[env,foot]%512]=self.swing_apex[env,foot]
        self.swing_count[env,foot]+=1;self.swing_apex[contacts]=0.;self.last_contacts[ids]=contacts[ids]
        joint_ids=self.action_manager.get_term('joint_pos')._joint_ids
        proprio=torch.cat((data.root_ang_vel_b.torch,data.projected_gravity_b.torch,
            data.joint_pos.torch[:,joint_ids],data.joint_vel.torch[:,joint_ids]),1)
        self.proprio_history[ids]=torch.cat((self.proprio_history[ids,1:],proprio[ids,None]),1)
        self._metric_tick[ids]=self.episode_length_buf[ids]

    def _onboard_sense(self):
        """One onboard sensing step (2026-10-23): the goal drift walks; every ONBOARD_PERIOD steps, and at once after a reset, the four depth
        cameras sense the scan points (om.sense_points: field of view, range, line of sight) and the measurements are fused into the map.
        2026-10-26: per-point sensing replaced the dense ray sweep (om.cast), which cost 3.8 s and 1.5 GB per sweep at 8192 worlds."""
        self.goal_drift=om.goal_drift_step(self.goal_drift,self.step_dt);self.onboard_step+=1
        due=self.onboard_fresh.clone()
        if self.onboard_step%task.ONBOARD_PERIOD==0:due[:]=True
        ids=due.nonzero().flatten()
        if not len(ids):return
        data=self.scene['robot'].data;yaw=math_utils.yaw_quat(data.root_link_quat_w.torch)
        cos,sin=(1-2*yaw[:,2].square())[:,None],(2*yaw[:,2]*yaw[:,3])[:,None]
        o=self.onboard_points
        for lo in range(0,len(ids),2048):
            chunk=ids[lo:lo+2048];pos=data.root_link_pos_w.torch[chunk];c,s=cos[chunk],sin[chunk]
            xy=torch.stack((pos[:,0:1]+c*o[:,0]-s*o[:,1],pos[:,1:2]+s*o[:,0]+c*o[:,1]),-1)
            points,valid,sigma=om.sense_points(self.height_grid,pos,(c,s),xy)
            self.onboard_map.update(points,valid,sigma,env_ids=chunk)
        self.onboard_fresh[ids]=False

    def _plan_step(self):
        """Planned stepping, once per control step after sensing (2026-10-28): tally the touchdowns on planned footholds, freeze the
        foothold of every foot that lifts off, mark the trail every TRAIL_STEP_M walked, and replan the due worlds (a fresh episode at once,
        the others every task.PLAN_PERIOD steps, in task.PLAN_CHUNK chunks)."""
        data=self.scene['robot'].data;feet=data.body_link_pos_w.torch[:,self.foot_body_ids];contacts=foot_contacts(self)
        landed=contacts&~self.plan_contacts&self.swing_feasible&(self.swing_steps>=round(task.MIN_SWING_S/self.step_dt))
        error=torch.linalg.vector_norm(feet[...,:2]-self.swing_targets[...,:2],dim=-1)
        self.touchdowns+=landed.sum(-1);self.touchdowns_close+=(landed&(error<.05)).sum(-1);self.touchdown_error_sum+=(error*landed).sum(-1)
        self.plan_step_errors=torch.where(landed,error,torch.full_like(error,float('nan')))
        real=landed_feet(self);bad=touchdown_badness(self,feet[...,:2])
        self.landings+=real.sum(-1);self.landing_bad_sum+=(bad*real).sum(-1);self.landing_bad+=(real&(bad>.5)).sum(-1)
        self.stumble_steps+=stumbling_feet(self).sum(-1);self.step_badness=torch.where(real,bad,torch.full_like(bad,float('nan')))
        # a foot that lifts off freezes the current foothold, unless it only scuffed (back down within MIN_SWING_S): then it keeps the
        # foothold of the swing it is in, and a scuff never counts as a touchdown
        lift=self.plan_contacts&~contacts&(self.swing_steps==0)
        self.swing_targets=torch.where(lift[...,None],self.plan_targets,self.swing_targets);self.swing_feasible=torch.where(lift,self.plan_feasible,self.swing_feasible)
        self.swing_start=torch.where(lift[...,None],feet,self.swing_start)
        long_swing=self.swing_steps>=round(task.MIN_SWING_S/self.step_dt)
        self.swing_steps=torch.where(~contacts,self.swing_steps+1,torch.where(long_swing,torch.zeros_like(self.swing_steps),self.swing_steps))
        self.plan_contacts=contacts
        base=data.root_link_pos_w.torch
        moved=~(torch.linalg.vector_norm(base[:,:2]-self.trail_xy,dim=-1)<TRAIL_STEP_M)  # nan (fresh) counts as moved
        if bool(moved.any()):
            ids=moved.nonzero().flatten();self.trail.mark(base[ids,:2],ids);self.trail_xy[ids]=base[ids,:2]
        due=self.plan_fresh|((torch.arange(self.num_envs,device=self.device)%task.PLAN_PERIOD)==(self.plan_tick%task.PLAN_PERIOD))
        self.plan_tick+=1;ids=due.nonzero().flatten()
        if not len(ids):return
        speed=torch.linalg.vector_norm(data.root_lin_vel_w.torch[:,:2],dim=-1);goal=observed_goal(self)[:,:2];grid=self.geodesic_grid
        q=math_utils.yaw_quat(data.root_link_quat_w.torch);body_yaw=2*torch.atan2(q[:,2],q[:,3])  # xyzw (as height_scan)
        for lo in range(0,len(ids),task.PLAN_CHUNK):
            chunk=ids[lo:lo+task.PLAN_CHUNK]
            fence_lo=grid.origins[chunk%len(grid.distances)] if grid is not None else None  # the operating area: the 8 x 8 m tile
            out=rf.plan(self.onboard_map,base[chunk,:2],feet[chunk],goal[chunk],env_ids=chunk,fence_lo=fence_lo,fence_hi=None if fence_lo is None else fence_lo+8.,
                        trail=self.trail,ahead=task.stride_ahead(speed[chunk]),mark_trail=False,yaw=body_yaw[chunk])
            self.plan_waypoints[chunk]=out['waypoints'];self.plan_targets[chunk]=out['footholds']
            self.plan_feasible[chunk]=out['feasible'];self.plan_blocked[chunk]=out['blocked_ahead'];self.plan_heading[chunk]=out['heading']
        self.plan_fresh[ids]=False
        if PLAN_DEBUG and self.plan_tick%25==1:
            yaw=math_utils.yaw_quat(data.root_link_quat_w.torch[:1]);yaw=float(2*torch.atan2(yaw[0,2],yaw[0,3]))
            print(json.dumps({'plan_debug':{'tick':self.plan_tick,'base':base[0,:2].tolist(),'yaw':yaw,'goal':goal[0].tolist(),'heading':float(self.plan_heading[0]),
                              'waypoints':self.plan_waypoints[0].tolist(),'targets':self.plan_targets[0,:,:2].tolist(),'feet':feet[0,:,:2].tolist(),
                              'feasible':self.plan_feasible[0].tolist(),'blocked':bool(self.plan_blocked[0]),'known':float(self.onboard_map.key[0].ge(0).float().mean()),
                              'fence_lo':(grid.origins[0].tolist() if grid is not None else None)}}),flush=True)

    def _load_start_bank(self):
        """Dock skill: the saved real stop poses (stop-states.pt) reordered to this articulation's joint order."""
        from loadshift_q.training_tree import ROOT
        path=ROOT/task.DOCK_SKILL_BANK
        if not path.exists():raise FileNotFoundError(f'Docking-skill training needs the stop poses {path}')
        saved=torch.load(path,map_location=self.device,weights_only=False);names=list(self.scene['robot'].joint_names)
        order=[saved['joint_names'].index(name) for name in names]
        return saved['joint_pos'][:,order].to(self.device)

    def _place_dock_starts(self,ids):
        """Dock skill: put the worlds `ids` (0 m starts) in a docking start pose standing on their goal ground; returns the reference start
        and the reference time already elapsed."""
        from loadshift_q import dock_skill
        robot=self.scene['robot'];data=robot.data;default=data.default_joint_pos.torch[ids]
        mask=torch.zeros_like(default,dtype=torch.bool);mask[:,self.fold_ids]=True
        joints,start,elapsed=dock_skill.sample_starts(len(ids),default,self.dock_start_bank,mask,task.dock_reference,task.DOCK_SKILL_MIX)
        pose=data.root_link_pose_w.torch[ids].clone()
        pose[:,2]=self.goal_ground[ids]+dock_skill.stand_height(joints,list(robot.joint_names))+task.DOCK_SKILL_LIFT
        robot.write_root_pose_to_sim_index(root_pose=pose,env_ids=ids)
        robot.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids),6,device=self.device),env_ids=ids)
        robot.write_joint_state_to_sim_index(position=joints,velocity=torch.zeros_like(joints),env_ids=ids)
        return start,elapsed

    def _randomize_payload(self,ids):
        import warp as wp
        from isaaclab_newton.physics import NewtonManager as SimulationManager
        from newton import ModelFlags
        cargo=self.scene['cargo'];data=self.scene['robot'].data;n=len(ids)
        mass=torch.empty(n,1,device=self.device).uniform_(*task.CARGO_MASS_RANGE);cargo.set_masses_index(masses=mass,env_ids=ids)
        inertia=self.cargo_default_inertia[ids]*mass[:,:,None]/self.cfg.cargo_mass
        cargo.set_inertias_index(inertias=inertia,env_ids=ids)
        binding=cargo._root_view.get_attribute('shape_material_mu',SimulationManager.get_model())[:,0]
        friction=wp.to_torch(binding);mu=torch.empty(n,1,device=self.device).uniform_(.05,.30)
        friction[ids]=mu;SimulationManager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        wp.to_torch(SimulationManager.get_model().shape_material_mu)[self.tray_shape_ids[ids]]=mu
        self.payload_mass[ids]=mass[:,0];self.payload_friction[ids]=mu[:,0]
        shift=torch.empty(n,1,3,device=self.device).uniform_(-.05,.05)
        self.scene['robot'].set_coms_index(coms=self.base_default_com[ids]+shift,body_ids=self.base_body_ids,env_ids=ids)
        self.base_com_offset[ids]=shift[:,0]
        state=cargo.data.root_state_w.torch[ids].clone();offset=torch.zeros(n,3,device=self.device)
        offset[:,0].uniform_(-.10,.10);offset[:,1].uniform_(-.06,.06);offset[:,2]=.34
        state[:,:3]=data.root_link_pos_w.torch[ids]+math_utils.quat_apply(data.root_link_quat_w.torch[ids],offset)
        angle=torch.rand(n,device=self.device)*2*math.pi;speed=torch.rand(n,device=self.device)*.3
        state[:,7:]=0;state[:,7]=speed*angle.cos();state[:,8]=speed*angle.sin()
        cargo.write_root_state_to_sim(state,env_ids=ids);self.next_impulse[ids]=torch.empty(n,device=self.device).uniform_(3.,6.)

    def set_height_grid(self,grid):
        """DeliveryEnv.set_height_grid plus, under stepping-v3, the touchdown badness of the same ground truth (uint8 on the env device:
        a quarter of the height grid; computed on the CPU, about one map rebuild per 50-80 updates)."""
        super().set_height_grid(grid);self.touch_badness=None
        if grid is None or not task.STEPPING_V3:return
        values=torch.from_numpy(tq.badness_u8(grid.heights.detach().cpu().numpy(),grid.resolution)).to(self.device)
        self.touch_badness=(values,(float(grid.origin[0]),float(grid.origin[1])),float(grid.resolution))

    def _reset_idx(self,ids):
        super()._reset_idx(ids)
        if not hasattr(self,'reach_arrived') or (self.cfg.evaluation and bool((self.episode_length_buf[ids]>0).any())):return
        ids=ids[self.episode_length_buf[ids]==0]
        self.stop_stance_offset[ids]=float('nan');self.settle_stance_offset[ids]=float('nan');self.settle.reset(ids);self.scripted_step[ids]=False;self.reach_arrived[ids]=False;self.reach_time[ids]=float('nan');self._reach_tick[ids]=-1;self._metric_tick[ids]=-1;self.circle_time[ids]=float('nan');self.velocity_avg[ids]=0
        self.fall_time[ids]=float('nan');self.cargo_lost_time[ids]=float('nan')
        self.arrival_steps[ids]=0;self.proprio_history[ids]=0;self.path_length[ids]=0;self.contact_steps[ids]=0
        if hasattr(self,'onboard_map'):self.onboard_map.reset(ids);self.goal_drift[ids]=0.;self.onboard_fresh[ids]=True  # a new episode starts blind
        if hasattr(self,'trail'):
            self.trail.reset(ids);self.trail_xy[ids]=float('nan');self.plan_fresh[ids]=True;self.plan_contacts[ids]=True
            self.swing_feasible[ids]=False;self.plan_feasible[ids]=False;self.plan_blocked[ids]=False;self.swing_steps[ids]=0;self.swing_start[ids]=float('nan')
            self.touchdowns[ids]=0;self.touchdowns_close[ids]=0;self.touchdown_error_sum[ids]=0
            self.landings[ids]=0;self.landing_bad_sum[ids]=0;self.landing_bad[ids]=0;self.stumble_steps[ids]=0
        self.low_contact_steps[ids]=0;self.metric_steps[ids]=0;self.off_tile_steps[ids]=0;self.off_tile_max[ids]=0;self.last_contacts[ids]=False;self.swing_apex[ids]=0;self.swing_count[ids]=0;self.swing_peaks[ids]=0
        self.last_xy[ids]=self.scene['robot'].data.root_link_pos_w.torch[ids,:2]
        dock_starts=None
        if not self.cfg.evaluation and task.DOCK_SKILL:
            skill=ids[self.episode_sample_kind[ids]==0]
            if len(skill):
                dock_starts=(skill,*self._place_dock_starts(skill))
                angle=torch.rand(len(skill),device=self.device)*2*math.pi;radius=torch.rand(len(skill),device=self.device)*task.DOCK_SKILL_OFFSET_M
                self.goal[skill,0]+=radius*angle.cos();self.goal[skill,1]+=radius*angle.sin()  # real stops qualify off the goal centre
        if not self.cfg.evaluation:self._randomize_payload(ids)
        self._command();self.geo_start[ids]=self.geo_distance[ids];self.previous_geo[ids]=self.geo_distance[ids]
        if hasattr(self,'stuck_best'):self.stuck_best[ids]=self.geo_distance[ids];self.stuck_since[ids]=0.
        if hasattr(self,'near_since'):self.near_since[ids]=float('nan');self.near_hit[ids]=False
        if not self.cfg.evaluation and task.LEARNED_DOCKING and task.DOCK_PRACTICE_PHASE:
            # v12f: a 0 m practice start begins in the docking phase, stop qualified at t=0 (no stop bonus: _reach_tick 0 never matches a stepped buffer)
            zero=ids[self.episode_sample_kind[ids]==0]
            if len(zero):
                self.dock.phase[zero]=2;self.reach_arrived[zero]=True;self.reach_time[zero]=0.;self._reach_tick[zero]=0
                self.dock_ref_start[zero]=self.scene['robot'].data.joint_pos.torch[zero]
            if dock_starts is not None:
                skill,start,elapsed=dock_starts;self.dock_ref_start[skill]=start;self.reach_time[skill]=-elapsed  # RSI: the reference resumes at `elapsed`

    def step(self,action):
        self._command();self.previous_geo=self.geo_distance.clone();self.previous_distance=self.distance.clone()
        self._telemetry_policy_command=self.command_manager.get_term('base_velocity').vel_command_b.clone()
        self._telemetry_previous_distance=self.distance.clone();self._telemetry_previous_phase=self.dock.phase.clone();self._telemetry_command_valid.fill_(True)
        if self.cfg.evaluation:
            self.scripted_step=self.settle.started.clone()  # the row of this step says whether the scripted lowering drove it
            if task.LEARNED_DOCKING:self.scripted_step=torch.zeros_like(self.scripted_step)  # v12: the policy docks itself
            elif bool(self.scripted_step.any()):action=torch.where(self.scripted_step[:,None],self._lowering_action(),action)
        else:
            ids=((self.episode_length_buf*self.step_dt>=self.next_impulse)&~self.rough_waiting).nonzero().flatten()
            if len(ids):
                velocity=self.scene['cargo'].data.root_vel_w.torch[ids].clone();angle=torch.rand(len(ids),device=self.device)*2*math.pi
                delta=torch.rand(len(ids),device=self.device)*.3
                velocity[:,0]+=delta*angle.cos();velocity[:,1]+=delta*angle.sin()
                self.scene['cargo'].write_root_velocity_to_sim_index(root_velocity=velocity,env_ids=ids)
                self.next_impulse[ids]=self.episode_length_buf[ids]*self.step_dt+torch.empty(len(ids),device=self.device).uniform_(3.,6.)
        if task.LEARNED_DOCKING:  # v12: as the legacy learned docking (DeliveryEnv.step): the potential before the step, folding at most 1.5 rad/s
            from loadshift_q.isaac.delivery import dock_potential,limit_lower_folding
            self.previous_dock_potential=dock_potential(self);self.previous_dock_phi=dock_phi(self)
            if task.DOCK_FOLD_LIMIT:action=limit_lower_folding(action,self.action_manager.action,self.dock.phase,self.lower_fold_direction,self.cfg.actions.joint_pos.scale,self.step_dt)
        result=ManagerBasedRLEnv.step(self,action)
        if hasattr(self,'onboard_map'):self._onboard_sense()
        if hasattr(self,'trail'):
            self._plan_step();errors=self.plan_step_errors[torch.isfinite(self.plan_step_errors)]
            yaw=math_utils.yaw_quat(self.scene['robot'].data.root_link_quat_w.torch);yaw=2*torch.atan2(yaw[:,2],yaw[:,3])  # xyzw (as height_scan)
            off=torch.remainder(self.plan_heading-yaw+math.pi,2*math.pi)-math.pi
            velocity=self.scene['robot'].data.root_lin_vel_w.torch[:,:2];walking=route_heading_active(self)&(torch.linalg.vector_norm(velocity,dim=-1)>.3)
            travel=torch.remainder(torch.atan2(velocity[:,1],velocity[:,0])-self.plan_heading+math.pi,2*math.pi)-math.pi
            result[4].setdefault('log',{}).update({**({'Plan/travel_route_error_rad':float(travel[walking].abs().mean())} if bool(walking.any()) else {}),'Plan/feasible_share':float(self.plan_feasible.float().mean()),'Plan/blocked_share':float(self.plan_blocked.float().mean()),
                                                   'Plan/heading_error_rad':float(off.abs().mean()),'Plan/touchdowns_per_s':float(torch.isfinite(self.plan_step_errors).sum()/self.num_envs/self.step_dt),
                                                   **({'Plan/touchdown_error_m':float(errors.mean()),'Plan/touchdown_within_5cm':float((errors<.05).float().mean())} if len(errors) else {})})
            if getattr(self,'touch_badness',None) is not None:  # stepping-v3: the outcome of this step's touchdowns on the real ground
                bad=self.step_badness[torch.isfinite(self.step_badness)];contact=foot_contacts(self)
                result[4]['log'].update({'Step/stumble_share':float(stumbling_feet(self)[contact].float().mean()) if bool(contact.any()) else 0.,
                                         **({'Step/touchdown_badness':float(bad.mean()),'Step/bad_touchdown_share':float((bad>.5).float().mean())} if len(bad) else {})})
        self._command();self.obs_buf=self.observation_manager.compute()
        if self.cfg.gui_training:self._camera()
        result[4].setdefault('log',{}).update({'GoalReach/alpha':command_alpha(self),'Curriculum/settle_offset':self.settle_offset})
        return (self.obs_buf,*result[1:])

    def _settle_snapshot(self,index):
        """Settle-phase fields of one world's row (goal-reach-v5): the stance offset now, the hold, whether it settled and when (seconds after
        the supported stop), the offset when the phase ended, and scripted_action (the step that made this row applied the scripted lowering).
        goal-reach-v6 adds the settle target this env judged (settle_target_m), the supported-stop radius it used (stop_radius_m) and the same
        result at the 0.12 m reference (settled_ref, settle_ref_time_s, settle_ref_target_m)."""
        s=self.settle;dt=self.step_dt
        stance,hold,settled,over,scripted,settled_tick,start_tick,reach_tick,tick,end_offset,ref_settled,ref_tick=torch.stack(
            [x[index].float() for x in (self.stance_now,s.hold,s.settled,s.over,self.scripted_step,s.settled_tick,s.start_tick,self._reach_tick,
                                        self.episode_length_buf,self.settle_stance_offset,s.ref_settled,s.ref_tick)]).tolist()
        number=lambda v:round(v,6) if math.isfinite(v) else None
        since=lambda t:number((t-reach_tick)*dt) if reach_tick>=0 and t>=0 else None
        return dict(stance_offset_m=number(stance),settle_hold_s=number(hold*dt),settled=bool(settled),settle_over=bool(over),scripted_action=bool(scripted),
                    settle_s=since(tick),settle_time_s=since(settled_tick) if settled else None,settle_stance_offset_m=number(end_offset),
                    docking_start_time_s=number(start_tick*dt) if start_tick>=0 else None,
                    settle_target_m=number(self.settle_offset),stop_radius_m=number(self.stop_radius),
                    settled_ref=bool(ref_settled),settle_ref_time_s=since(ref_tick) if ref_settled else None,settle_ref_target_m=task.SETTLE_OFFSET_REF)

    def _reach_snapshot(self,row,index):
        t=float(self.reach_time[index]);limit=float(self.reach_limit[index]);counts=self.swing_count[index].cpu().tolist()
        peaks=self.swing_peaks[index].cpu();values=torch.cat([peaks[f,:min(c,512)] for f,c in enumerate(counts)])
        offset=float(self.stop_stance_offset[index])
        row.update(stop_stance_offset_m=offset if math.isfinite(offset) else None)  # mean foot distance from the nominal stance at the stop (diagnostic)
        row.update(self._settle_snapshot(index))
        row.update(task=task.TASK,schema=task.SCHEMA,observation_layout=task.LAYOUT,docking_contract=task.CONTRACT,arrived=bool(self.reach_arrived[index]),docked=bool((self.dock.phase[index]==4)&~self.dock.failed[index]),speed_verified=math.isfinite(t) and t<=limit,
                   approach_time_s=t if math.isfinite(t) else None,approach_deadline_s=limit,time_limit_s=limit,arrival_time_s=t if math.isfinite(t) else None,
                   remaining_time_s=max(0.,limit-float(self.episode_length_buf[index])*self.step_dt),geodesic_distance_m=float(self.geo_distance[index]),
                   geodesic_start_m=float(self.geo_start[index]),geodesic_end_m=float(self.geo_distance[index]),alpha=command_alpha(self),
                   path_length_over_straight=float(self.path_length[index]/self.episode_distance[index].clamp_min(.01)),
                   steps_per_foot_per_s=(self.contact_steps[index]/(self.metric_steps[index]*self.step_dt).clamp_min(self.step_dt)).tolist(),
                   one_or_no_contact_share=float(self.low_contact_steps[index]/self.metric_steps[index].clamp_min(1)),
                   off_tile_share=float(self.off_tile_steps[index]/self.metric_steps[index].clamp_min(1)),off_tile_max_m=float(self.off_tile_max[index]),
                   approach_contact=bool(self.dock.approach_contact[index]),off_area_limit_m=float(getattr(self.cfg,'off_area_m',task.OFF_AREA_M)),
                   left_work_area=bool(off_area_end(self)[index]) if self.geodesic_grid is not None else False,  # trainlog 131: recovered bumps, the geofence end
                   **({'planned_touchdowns':int(self.touchdowns[index]),'touchdown_within_5cm_share':float(self.touchdowns_close[index]/self.touchdowns[index].clamp_min(1)),
                       'touchdown_error_mean_m':float(self.touchdown_error_sum[index]/self.touchdowns[index].clamp_min(1)),'plan_blocked':bool(self.plan_blocked[index]),
                       'plan_footholds':self.plan_targets[index].tolist(),'plan_feasible':self.plan_feasible[index].tolist(),'plan_waypoints':self.plan_waypoints[index].tolist(),
                       'plan_swing_footholds':torch.where(~self.plan_contacts[index,:,None],self.swing_targets[index],self.plan_targets[index]).tolist(),
                       'feet_xyz':self.scene['robot'].data.body_link_pos_w.torch[index,self.foot_body_ids].tolist(),
                       # stepping-v3 (touchdown_quality): every real touchdown of the mission so far, judged on the real ground
                       'landings':int(self.landings[index]),'landing_badness_mean':float(self.landing_bad_sum[index]/self.landings[index].clamp_min(1)),
                       'bad_landing_share':float(self.landing_bad[index]/self.landings[index].clamp_min(1)),'stumble_foot_s':float(self.stumble_steps[index]*self.step_dt),
                       'touchdown_quality':TQ_VERSION if getattr(self,'touch_badness',None) is not None else None} if hasattr(self,'trail') else {}),
                   median_swing_apex_m=float(values.quantile(.5)) if len(values) and max(counts)<=512 else None,swing_metric_overflow=max(counts)>512,
                   cargo_mass=float(self.payload_mass[index]),cargo_friction=float(self.payload_friction[index]),
                   docking_diagnostic={'belly_clearance_m':row.get('belly_clearance_m'),'roll_deg':row['roll_deg'],'pitch_deg':row['pitch_deg'],'cargo_lost':row['cargo_lost']})
        return row

    def snapshot(self,index=0):return self._reach_snapshot(super().snapshot(index),index)

    def snapshots(self,ids):
        rows=super().snapshots(ids)
        return [self._reach_snapshot(row,row['env_index']) for row in rows]

    def _ui(self,_imgui=None):
        super()._ui(_imgui)
        if hasattr(self,'reach_arrived'):
            from imgui_bundle import imgui
            i=self.gui_env_index
            imgui.text(f"Goal reach | remaining {max(0.,float(self.reach_limit[i])-float(self.episode_length_buf[i])*self.step_dt):.2f}s")
            imgui.text(f"Geodesic {float(self.geo_distance[i]):.2f}m | alpha {command_alpha(self):.3f}")
            phase='scripted lowering' if bool(self.scripted_step[i]) else ('settled' if bool(self.settle.settled[i]) else ('settling' if bool(self.reach_arrived[i]) else 'approach'))
            imgui.text(f"Settle: {phase} | stance offset {float(self.stance_now[i]):.2f}m (target {self.settle_offset:.2f}m, stop radius {self.stop_radius:.2f}m)")
            imgui.text('Scripted docking: diagnostic only')
