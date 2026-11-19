"""Destination delivery with a compound box and separate passive six-DOF cargo."""
from pathlib import Path
import functools
import math
import torch
from isaaclab.utils import configclass, math as math_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import RewardTermCfg, TerminationTermCfg, SceneEntityCfg, ObservationTermCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.envs import mdp
from loadshift_q.docking import BatchedDockingState,BRAKE_RADIUS,BELLY_CLEARANCE_MAX,BELLY_CLEARANCE_TARGET,DOCKING_CONTRACT,HFE_MIN,KFE_MIN,TILT_DEG,USER_TILT_DEG,batched_foot_goal_measurement
from loadshift_q.goals import goal_offsets,DOCK_PRACTICE_DISTANCE
from loadshift_q.telemetry import navigation_telemetry,TELEMETRY_SCHEMA
from loadshift_q.mission_speed import APPROACH_TIME_COST_PER_S,ApproachClock,approach_deadline,speed_for_level,goal_velocity
from loadshift_q.height_map import sample_heights
import isaaclab.sim as sim_utils
from isaaclab_tasks.contrib.velocity.config.anymal_c.flat_env_cfg import AnymalCFlatEnvCfg


CONTACT_KEYS=("cargo_contact_force_n","cargo_contact_normal_n","cargo_contact_friction_n")
NO_CONTACT_SENSOR="UNVERIFIED: no sensor"
COMPACT_KEYS=("cargo_relative_velocity","system_com_shift","cargo_relative_speed","base_contact_force_n")  # keeps terminal-history JSON small
# Belly pad bottom below the base origin [m] (USD: pad centre -.105, half thickness .01). The height potential peaks here, so it peaks
# when a level pad just touches the ground. physics_audit measures the imported pad and refuses a mismatch.
PAD_BOTTOM=.115
# Lowered tilt costs this much per USER_TILT_DEG of tilt in lower and hold, on top of the hinge above TILT_DEG (2026-10-10, stage 5, 1000).
# With the hinge alone the tilt below 12.5 deg cost nothing: the deterministic lowered roll on flat goal pads crept from 7-9 deg (stage 4,
# 1000) to 11-13 deg (stage 4, 4000) and 13.5-15.1 deg (stage 5, 1000), where 7 of 10 formal missions arrived on time and failed the hold
# on tilt and one tipped onto two feet. The pass limit stays 12.5 deg; this only gives the level posture a gradient.
LEVEL_POSTURE=.5
# What the robot is doing in each dock phase (approach, brake, lower, hold, done), in plain words for the panel.
INTENT=("walking to the circle","stopping on three or more feet","folding legs to lower the belly","belly down, holding still","done")
# Perceptive observation layout (perceptive-300-v1, 2026-10-09): the 49 legacy inputs keep columns 0..48 (the 7 stock terms, then dock_phase), then
# goal_relative (columns 49..52) and height_scan (53..299). Scan points lie in the base yaw frame, x forward and y left; point k is 13*ix+iy.
GOAL_RELATIVE_DIM=4
SCAN_X=tuple(round(-.5+.1*i,1) for i in range(19))  # forward [m]: -0.5 .. 1.3
SCAN_Y=tuple(round(-.6+.1*i,1) for i in range(13))  # left [m]: -0.6 .. +0.6
HEIGHT_SCAN_DIM=len(SCAN_X)*len(SCAN_Y)  # 247
SCAN_NOISE=.04  # per point and per observation, U(-.04,.04) m
MAP_DRIFT=.03  # per world, redrawn when the world resets, U(-.03,.03) m: the elevation map's vertical drift
SCAN_CHUNK=2048  # worlds per lookup chunk: keeps the transient VRAM of the 12288 x 247 point lookup small
PERCEPTION_SEED=0x7E2C4A1  # xor-ed into cfg.seed: the height-scan noise has a stream of its own


def limit_lower_folding(action,previous,phase,fold_direction,scale,dt):
    """Limit anatomical folding to1.5rad/s; preserve extension, HAA and approach exactly."""
    limit=1.5*dt/scale
    excess=(phase[:,None]>=2)&(fold_direction*(action-previous)>limit)
    return torch.where(excess,previous+fold_direction*limit,action)


def goal_progress(env):
    """Approach progress [m/s] before the lower phase, credited only up to the stage's commanded speed; moving away is charged in full.

    2026-10-09 (stage 4, updates 2715-3000): 56 % of the formal goal_progress reward was paid for speed above the commanded speed (.44 m/s at
    stage 4; the policy ran 2-3x of it), and 60 % of the falls (4.5 % of the episodes) were downhill at a median 1.03 m/s. The cap removes the
    payment for speed beyond the command; speed up to it, the approach time cost and every other reward are unchanged."""
    env.distance=torch.linalg.vector_norm((env.goal-env.scene["robot"].data.root_link_pos_w.torch)[:,:2],dim=-1)
    progress=(env.previous_distance-env.distance)/env.step_dt
    # Reward real approach progress; lowering must not be encouraged to crawl around the circle.
    return progress.clamp(max=speed_for_level(env.cfg.level))*(env.dock.phase<2)


def arrived(env):
    env._command()
    return env.arrival_steps >= 50


def cargo_lost(env):
    return (env.cargo_relative[:,0].abs()>.31) | (env.cargo_relative[:,1].abs()>.23) | (env.cargo_relative[:,2]<.20) | (env.cargo_relative[:,2]>.55)


def cargo_motion(env):
    # Speed relative to the robot point under the cargo: the base rotating (omega x offset) is not cargo motion.
    return env.cargo_relative_velocity.square().sum(-1)


def relative_velocity(robot_quat,robot_com_pos,robot_com_vel,robot_ang_vel,cargo_com_pos,cargo_com_vel):
    """Cargo velocity [m/s] in the robot frame, minus the speed of the robot point under the cargo (v + w x r)."""
    carried=robot_com_vel+torch.cross(robot_ang_vel,cargo_com_pos-robot_com_pos,dim=-1)
    return math_utils.quat_apply_inverse(robot_quat,cargo_com_vel-carried)


def physics_audit(model,world=0):
    """What Newton actually imported for one world: friction, masses, joints. One host copy per env build."""
    import re
    from newton import BodyFlags,JointType
    starts={name:getattr(model,f"{name}_world_start").numpy() for name in ("shape","body","joint")}
    span={name:slice(int(a[world]),int(a[world+1])) for name,a in starts.items()}
    if span["shape"].start==span["shape"].stop:
        # A model imported outside the scene cloner has no per-world entities; its global ones come first.
        span={name:slice(0,int(a[0])) for name,a in starts.items()}
    labels=list(model.shape_label[span["shape"]]);body_labels=list(model.body_label[span["body"]])
    mu=model.shape_material_mu.numpy()[span["shape"]]
    mass,flags=model.body_mass.numpy(),model.body_flags.numpy()
    child,parent,kind,dims=(getattr(model,f"joint_{k}").numpy() for k in ("child","parent","type","dof_dim"))
    qd_start,ke,kd=model.joint_qd_start.numpy(),model.joint_target_ke.numpy(),model.joint_target_kd.numpy()
    find=lambda pattern:[i for i,l in enumerate(labels) if re.search(pattern,l)]
    audit=dict(gravity=model.gravity.numpy()[0].tolist(),unverified=[])
    cargo,pad=(find(r"/Cargo/geometry/mesh$") or [None])[0],(find(r"/Robot/base/belly_pad$") or [None])[0]
    audit["cargo_mu"]=None if cargo is None else float(mu[cargo])
    audit["tray_mu"]={n:float(mu[i]) for n in ("floor","front","rear","left","right") for i in find(rf"/Robot/box/{n}$")}
    audit["belly_pad_mu"]=None if pad is None else float(mu[pad])
    if pad is not None:
        shape=span["shape"].start+pad  # lowest extent of the pad box in the base frame: centre z minus the z reach of its half extents
        px,py,pz,qx,qy,qz,qw=model.shape_transform[shape:shape+1].numpy()[0];hx,hy,hz=model.shape_scale[shape:shape+1].numpy()[0]
        reach=abs(2*(qx*qz-qw*qy))*hx+abs(2*(qy*qz+qw*qx))*hy+abs(1-2*(qx*qx+qy*qy))*hz
        audit["belly_pad_bottom_m"]=float(reach-pz)
    audit["foot_mu"]=[float(mu[i]) for i in find(r"_FOOT/collisions/")]
    # MJWarp mixes two geoms with max(mu) at equal priority, so the stickier of the pair decides.
    audit["cargo_tray_contact_mu"]={} if cargo is None else {n:max(m,audit["cargo_mu"]) for n,m in audit["tray_mu"].items()}
    for key,expression in (("cargo",r"/Cargo$"),("box",r"/Robot/box$")):
        local=next((i for i,l in enumerate(body_labels) if re.search(expression,l)),None)
        if local is None:
            audit["unverified"].append(f"{key} body not found");continue
        body=local+span["body"].start
        attached=[j for j in range(span["joint"].start,span["joint"].stop) if body in (child[j],parent[j])]
        owned=[j for j in attached if child[j]==body]
        audit[key]=dict(mass_kg=float(mass[body]),kinematic=bool(flags[body]&int(BodyFlags.KINEMATIC)),
            joint=[JointType(int(kind[j])).name for j in owned],dofs=[int(dims[j].sum()) for j in owned],joint_count=len(attached),
            # Stiffness or damping on the cargo joint would be a hidden spring.
            joint_stiffness_damping=[float(abs(ke[qd_start[j]:qd_start[j+1]]).sum()+abs(kd[qd_start[j]:qd_start[j+1]]).sum()) for j in owned])
    return audit


def audit_problems(audit,cargo_mass):
    """Positively detected incoherence; a shape the audit could not find is reported, not guessed."""
    problems=[]
    tolerance=1.e-6
    sticky={name:tray for name,tray in audit["tray_mu"].items() if audit["cargo_mu"] is not None and abs(tray-audit["cargo_mu"])>tolerance}
    if sticky:
        problems.append(f"tray mu {sticky} != cargo mu {audit['cargo_mu']}: rebuild the stale asset (python scripts/build_asset.py --box --source <anymal_c.usd>) "
            "or make build_asset.TRAY_FRICTION equal the cargo's RigidBodyMaterialCfg")
    cargo=audit.get("cargo")
    if cargo:
        if cargo["joint"]!=["FREE"] or cargo["dofs"]!=[6] or cargo["joint_count"]!=1:problems.append(f"cargo is not one independent six-DOF free body: {cargo}")
        if cargo["kinematic"]:problems.append("cargo is kinematic")
        if any(cargo["joint_stiffness_damping"]):problems.append("cargo joint carries stiffness/damping")
        if abs(cargo["mass_kg"]-cargo_mass)>1.e-4:problems.append(f"cargo mass {cargo['mass_kg']} != requested {cargo_mass}")
    if audit.get("box") and abs(audit["box"]["mass_kg"]-1.)>1.e-4:problems.append(f"box mass {audit['box']['mass_kg']} != 1 kg")
    if not audit["gravity"][2]<0:problems.append(f"gravity disabled or inverted: {audit['gravity']}")
    bottom=audit.get("belly_pad_bottom_m")
    if bottom is not None and abs(bottom-PAD_BOTTOM)>1.e-4:problems.append(f"belly pad bottom {bottom:.4f} m != PAD_BOTTOM {PAD_BOTTOM}: the height potential would peak away from level-pad contact")
    return problems

def delivery_failure(env):
    contact=env.termination_manager.get_term("base_contact")
    return contact | cargo_lost(env) if env.cfg.cargo_enabled else contact

def dock_phase(env):
    if not hasattr(env,"dock"):return torch.zeros(env.num_envs,1,device=env.device)
    return (env.dock.phase>=2).float()[:,None]


@functools.lru_cache(maxsize=8)
def scan_offsets(device):
    """The 247 scan points (x forward, y left) in the base yaw frame as two [247] tensors, ix-major: point k is (SCAN_X[k//13], SCAN_Y[k%13])."""
    x,y=torch.meshgrid(torch.tensor(SCAN_X),torch.tensor(SCAN_Y),indexing="ij")
    return x.reshape(-1).to(device),y.reshape(-1).to(device)


class HeightNoise:
    """Sensor-like noise of the height scan, drawn from a generator of its own: an evaluation seed reproduces it and no other random stream moves.

    points(): per-point U(-SCAN_NOISE,SCAN_NOISE) m, drawn at every observation. offset: one U(-MAP_DRIFT,MAP_DRIFT) m per world, redrawn
    when that world resets (the elevation map's vertical drift)."""
    def __init__(self,num_envs,seed,device):
        self.generator=torch.Generator(device=device).manual_seed(int(seed))
        self.offset=torch.zeros(num_envs,device=device)
        self.redraw(torch.arange(num_envs,device=device))

    def uniform(self,*shape,scale):
        return (torch.rand(*shape,generator=self.generator,device=self.offset.device)*2-1)*scale

    def redraw(self,env_ids):
        ids=torch.as_tensor(env_ids,dtype=torch.long,device=self.offset.device)
        self.offset[ids]=self.uniform(len(ids),scale=MAP_DRIFT)

    def points(self,count):
        return self.uniform(count,HEIGHT_SCAN_DIM,scale=SCAN_NOISE)


def goal_relative(env):
    """The destination relative to the base, 4 inputs, no noise: x and y in the base yaw frame (as _command) over 8 m, the horizontal
    distance over 8 m, and the ground rise from under the base to under the destination over 2 m; each clipped to its range."""
    if not hasattr(env,"goal"):return torch.zeros(env.num_envs,GOAL_RELATIVE_DIM,device=env.device)
    data=env.scene["robot"].data
    position=data.root_link_pos_w.torch
    delta=env.goal-position
    local=math_utils.quat_apply_inverse(math_utils.yaw_quat(data.root_link_quat_w.torch),delta)
    distance=torch.linalg.vector_norm(delta[:,:2],dim=-1)
    rise=env.goal_ground-sample_heights(getattr(env,"height_grid",None),position[:,:2])
    return torch.stack(((local[:,0]/8.).clamp(-1.,1.),(local[:,1]/8.).clamp(-1.,1.),(distance/8.).clamp(0.,1.),(rise/2.).clamp(-1.,1.)),-1)


def height_scan(env):
    """The ground around the base, 247 inputs: clip(base_z - ground - .5, -1, 1) at the 19 x 13 points of SCAN_X x SCAN_Y (Isaac Lab's height_scan
    convention: positive where the ground is lower than .5 m under the base; point order at scan_offsets). The ground is the env's elevation
    grid (z = 0 on a flat plane) plus HeightNoise: map drift and per-point noise in every mode, none before the env has its noise stream."""
    data=env.scene["robot"].data
    position=data.root_link_pos_w.torch
    count=position.shape[0]
    grid,noise=getattr(env,"height_grid",None),getattr(env,"height_noise",None)
    ox,oy=scan_offsets(position.device)
    yaw=math_utils.yaw_quat(data.root_link_quat_w.torch)
    cos,sin=1.-2.*yaw[:,2].square(),2.*yaw[:,2]*yaw[:,3]
    jitter=None if noise is None else noise.points(count)
    scan=torch.empty(count,HEIGHT_SCAN_DIM,dtype=position.dtype,device=position.device)
    for start in range(0,count,SCAN_CHUNK):
        rows=slice(start,start+SCAN_CHUNK)
        x=position[rows,0:1]+cos[rows,None]*ox-sin[rows,None]*oy
        y=position[rows,1:2]+sin[rows,None]*ox+cos[rows,None]*oy
        ground=sample_heights(grid,torch.stack((x,y),-1))
        if noise is not None:ground=ground+noise.offset[rows,None]+jitter[rows]
        scan[rows]=position[rows,2:3]-ground-.5
    return scan.clamp(-1.,1.)


def unsafe_contact(env):
    env._command()
    if not env.cfg.docking_required:return mdp.illegal_contact(env,1.,env.base_sensor_cfg)
    return env.dock.failed


def height_potential(base_height,ground_height):
    """Peak inside the accepted clearance band; lowering onto the ground is not required."""
    return torch.exp(-25.*(base_height-ground_height-PAD_BOTTOM-BELLY_CLEARANCE_TARGET).square())


def dock_potential(env):
    data=env.scene["robot"].data
    target=data.default_joint_pos.torch[:,env.fold_ids]*3.6
    error=(data.joint_pos.torch[:,env.fold_ids]-target).square().mean(-1)
    # Real ground under the destination, never the floating marker (env.goal[:,2]).
    return torch.exp(-2.*error)+height_potential(data.root_link_pos_w.torch[:,2],env.goal_ground)


def docking_progress(env):
    # A stable near-ground hold is rewarded only inside the measured clearance band.
    active=(env.dock.phase>=2)&~env.dock.failed
    s=env.dock_sample
    # Mean pose/height potential can settle with one under-folded leg or excess tilt; charge those measured deficits until ready.
    deficit=(1.-s['min_hfe_abs']/HFE_MIN).clamp_min(0)+(1.-s['min_kfe_abs']/KFE_MIN).clamp_min(0)+(s['tilt']/TILT_DEG-1.).clamp_min(0)
    deficit+=LEVEL_POSTURE*s['tilt']/USER_TILT_DEG  # a level posture is preferred all the way down, not only past the limit
    # Noncontact descent must not win by dropping onto the feet faster than supported lowering.
    deficit+=((s['linear_speed']-.30)/.03).clamp(0,30)*(env.dock.phase==2)
    deficit+=.5*(3.-s['feet_supported']).clamp_min(0)*(env.dock.phase==2)
    return ((dock_potential(env)-env.previous_dock_potential)/env.step_dt-.25-deficit+2.*(env.dock.phase==3))*active


def supported_stop(env):
    d=env.scene["robot"].data
    return -(d.root_lin_vel_w.torch.square().sum(-1)+.1*d.root_ang_vel_w.torch.square().sum(-1))*(env.dock.phase>=1)


def gait_anchor(env):
    if not hasattr(env,"teacher_actions"):return torch.zeros(env.num_envs,device=env.device)
    return -(env.action_manager.action-env.teacher_actions).square().mean(-1)*(env.dock.phase<2)


def goal_stance_alignment(env):
    """Charge excessive pre-stop folding without rewarding a straight joint in normal stance."""
    s=env.dock_sample
    premature=((s['min_hfe_abs']-.6)/.25).clamp_min(0)+((s['min_kfe_abs']-1.)/.7).clamp_min(0)
    return premature*(env.dock.phase<2)*(env.distance<.3)


def approach_time_cost(env):
    """Seconds spent approaching or braking (phase below lower) that make no progress; RewardManager multiplies by dt.

    2026-10-09 (stage 4, 2713): walking at the commanded speed toward the goal no longer pays it. Before, standing still and walking
    paid the same -8/s, so with gamma .99 at 20 ms (about a 2 s horizon) walking only gained goal_progress (+8 in 2 s at .4 m/s)
    against a fall (-200 and the remaining time, about -440). The policy stood still wherever a fall within 2 s looked more likely
    than about 2 %: stage-4 falls .067 -> .053 while timeouts rose .174 -> .233 (1713-2000 -> 2000-2500). A world still in the
    approach phase now pays (1 - progress/commanded speed), clamped to 0..1; pure turns, stop commands and the brake phase pay the
    full cost as before, and a fall still costs more than standing still (failure_time is unchanged)."""
    approaching=env.dock.phase<2
    command=env.command_manager.get_command("base_velocity")
    commanded=command[:,:2].norm(dim=-1)
    distance=torch.linalg.vector_norm((env.goal-env.scene["robot"].data.root_link_pos_w.torch)[:,:2],dim=-1)
    progress=(env.previous_distance-distance)/env.step_dt
    walking=(env.dock.phase==0)&(commanded>.05)
    paid=1.-torch.where(walking,(progress/commanded.clamp_min(.05)).clamp(0.,1.),torch.zeros_like(progress))
    return approaching.float()*paid

def approach_crouch(env):
    """Charge whole-body crouching only away from the goal, preserving learned docking."""
    if not env.dock_sample:return torch.zeros(env.num_envs,device=env.device)
    sample=env.dock_sample
    deficit=((sample['min_hfe_abs']-.6)/.25).clamp_min(0)+((sample['min_kfe_abs']-1.)/.7).clamp_min(0)
    return deficit*(env.dock.phase<2)*(env.distance>.3)


def turn_error(env):
    command=env.command_manager.get_command("base_velocity")
    turning=(command[:,:2].norm(dim=-1)<1.e-6)&(command[:,2].abs()>.1)&(env.dock.phase<2)
    # Exponential yaw tracking is almost flat at a1.2rad/s error; keep a turning-only error signal.
    return (command[:,2]-env.scene["robot"].data.root_ang_vel_b.torch[:,2]).square()*turning


def arrival_reward(env):
    # RewardManager multiplies every term by dt; terminal bonuses must be per event, and a world waiting for the rough batch already paid it.
    return (arrived(env) & ~delivery_failure(env) & ~env.rough_waiting).float()/env.step_dt

def failure_reward(env):
    return (delivery_failure(env) & ~env.rough_waiting).float()/env.step_dt

def failure_time_cost(env):
    """A failure during the approach also pays the approach time it would still have paid up to the horizon.

    Without it a hard start was cheaper to end in a fall (-200 once) than to walk on at -8/s until the time-out: stage 2, 2500,
    big-turn batches fell within 4 s in 78-80 % of worlds. Counted in steps; RewardManager multiplies by dt."""
    remaining=(env.max_episode_length-env.episode_length_buf).clamp_min(0).float()
    return (delivery_failure(env) & ~env.rough_waiting & (env.dock.phase<2)).float()*remaining


@configclass
class DeliveryCfg(AnymalCFlatEnvCfg):
    gui_training: bool = False
    cargo_mass: float = 8.0
    level: int = 0
    mission_distance: float = 2.0
    goal_heading: float | None = None  # baseline: new angle; composite scenes: matches the generated landing patch
    tile_routes: list | None = None  # training batch: one corner route per tile (goals.ROUTE_SAMPLING); world i is on tile i mod tiles
    route_sampling: str | None = None
    cargo_enabled: bool = True
    evaluation: bool = False
    bridge_practice: bool = False  # training-only strategy; historical checkpoints default to their original sampler
    transition_distances: tuple[float, ...] | None = None
    docking_required: bool = True
    # Rough batches hold finished worlds in place until every world has finished, then rebuild all maps at once (the workflow
    # sets rough_waiting). False: every reset is native, as on flat ground and in exams.
    defer_rough_reset: bool = False
    # With defer_rough_reset: a finished world restarts natively on its own tile instead of waiting; the workflow still rebuilds all
    # maps once every world has ended its first episode. Worlds the workflow marks waiting (numerical failures) stay held.
    restart_finished_worlds: bool = False
    # Actor and critic input layout: True is the 300 inputs (the 49 below, then goal_relative and a noisy height_scan); False is exactly the old 49,
    # for replaying and evaluating legacy checkpoints. The terms follow the flag when the env is built (sync_perception), so it may be set after construction.
    perception: bool = True

    def sync_perception(self):
        """Make observations.policy match `perception`; idempotent.

        height_scan is a stock slot that AnymalCFlatEnvCfg set to None, and a reassigned slot keeps its place in the group, before dock_phase, which
        would move dock_phase off column 48. Both new terms are dropped and added again so they always come last, in this order."""
        policy=self.observations.policy
        for name in ("goal_relative","height_scan"):policy.__dict__.pop(name,None)
        if not self.perception:
            policy.height_scan=None
            return
        if policy.dock_phase is None:raise ValueError("The perceptive layout extends the 49-input layout: dock_phase is required")
        policy.goal_relative=ObservationTermCfg(func=goal_relative)
        policy.height_scan=ObservationTermCfg(func=height_scan)

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.robot.spawn.usd_path = str(Path(__file__).resolve().parents[3]/"assets/generated/anymal_c_box.usda")
        self.scene.cargo = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Cargo",
            spawn=sim_utils.CuboidCfg(size=(.12,.12,.12), rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=self.cargo_mass),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.12,dynamic_friction=.08),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.,.55,.08))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0,0,.95)),
        )
        self.sim.use_newton_actuators = False
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 300
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 1000
        self.episode_length_s = 24.
        self.is_finite_horizon = True
        for name in ("add_base_mass","base_com","physics_material","push_robot","base_external_force_torque"):
            setattr(self.events,name,None)
        self.events.reset_base.params.update(pose_range={},velocity_range={})
        self.events.reset_robot_joints.params.update(position_range=(1.,1.),velocity_range=(0.,0.))
        self.observations.policy.enable_corruption = False
        self.observations.policy.dock_phase=ObservationTermCfg(func=dock_phase)
        self.sync_perception()  # after dock_phase: goal_relative and height_scan are the last two terms
        self.scene.belly_contact=ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/base",
            sensor_shape_prim_expr=["{ENV_REGEX_NS}/Robot/base/belly_pad"],
            filter_shape_prim_expr=["/World/ground/.*"],track_contact_points=True,history_length=3)
        # The official PhysX policy used breadth-first HAA/HFE/KFE ordering; Newton enumerates depth-first.
        legacy_order=[f"{leg}_{joint}" for joint in ("HAA","HFE","KFE") for leg in ("LF","LH","RF","RH")]
        self.actions.joint_pos.joint_names=legacy_order
        self.actions.joint_pos.preserve_order=True
        for term in (self.observations.policy.joint_pos,self.observations.policy.joint_vel):
            term.params["asset_cfg"]=SceneEntityCfg("robot",joint_names=legacy_order,preserve_order=True)
        cmd=self.commands.base_velocity
        cmd.marker_pos_offset=(0.,0.,.75)
        cmd.goal_vel_visualizer_cfg.markers["arrow"].scale=(.22,.22,.22)
        cmd.current_vel_visualizer_cfg.markers["arrow"].scale=(.22,.22,.22)
        cmd.heading_command=False
        cmd.rel_standing_envs=0.
        cmd.resampling_time_range=(100.,100.)
        cmd.ranges.lin_vel_x=cmd.ranges.lin_vel_y=cmd.ranges.ang_vel_z=(0.,0.)
        self.rewards.goal_progress=RewardTermCfg(func=goal_progress,weight=10.)
        self.rewards.arrived=RewardTermCfg(func=arrival_reward,weight=200.)
        self.rewards.delivery_failure=RewardTermCfg(func=failure_reward,weight=-200.)
        self.rewards.failure_time=RewardTermCfg(func=failure_time_cost,weight=-APPROACH_TIME_COST_PER_S)
        self.rewards.cargo_motion=RewardTermCfg(func=cargo_motion,weight=-.05)
        self.rewards.docking_progress=RewardTermCfg(func=docking_progress,weight=8.)
        self.rewards.supported_stop=RewardTermCfg(func=supported_stop,weight=5.)
        self.rewards.gait_anchor=RewardTermCfg(func=gait_anchor,weight=2.)
        self.rewards.approach_time=RewardTermCfg(func=approach_time_cost,weight=-APPROACH_TIME_COST_PER_S)
        self.rewards.approach_crouch=RewardTermCfg(func=approach_crouch,weight=-4.)
        self.rewards.turn_error=RewardTermCfg(func=turn_error,weight=-4.)
        self.rewards.flat_orientation_l2.weight=-20.  # Preserve level posture during turning and lowering; no pose writes.
        self.terminations.base_contact=TerminationTermCfg(func=unsafe_contact)
        self.terminations.arrived=TerminationTermCfg(func=arrived)
        self.terminations.cargo_lost=TerminationTermCfg(func=cargo_lost)


class DeliveryEnv(ManagerBasedRLEnv):
    def __init__(self,cfg,**kwargs):
        cfg.sync_perception()  # the observation terms follow cfg.perception as it is now
        if cfg.evaluation and cfg.cargo_enabled:
            # Exam worlds only: a third contact sensor costs solver-contact passes that the 8192 training worlds do not need.
            cfg.scene.cargo_contact=ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Cargo",filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/box"],
                track_friction_forces=True,history_length=1)
        super().__init__(cfg,**kwargs)
        self.physics_audit=None
        if self.cfg.cargo_enabled:
            from isaaclab_newton.physics.newton_manager import NewtonManager
            self.physics_audit=physics_audit(NewtonManager.get_model())
            problems=audit_problems(self.physics_audit,self.cfg.cargo_mass)
            if problems:raise RuntimeError("Delivery physics audit failed: "+"; ".join(problems))
        # Per-world route of its tile, or None when every world shares cfg.goal_heading/cfg.mission_distance (exams, legacy).
        self.route_heading=self.route_distance=self.route_start_xy=self.route_corner=None
        if self.cfg.tile_routes:
            routes=self.cfg.tile_routes
            tile=torch.arange(self.num_envs,device=self.device)%len(routes)  # the workflow's rough_tile_index
            self.route_heading=torch.tensor([float(r["heading"]) for r in routes],device=self.device)[tile]
            self.route_distance=torch.tensor([float(r["distance"]) for r in routes],device=self.device)[tile]
            self.route_start_xy=torch.tensor([[float(v) for v in r["start_xy"]] for r in routes],device=self.device)[tile]
            self.route_corner=torch.tensor([int(r["corner"]) for r in routes],device=self.device)[tile]
        self.goal_ground=torch.zeros(self.num_envs,device=self.device)  # real ground height under each destination [m]
        self.height_grid=None  # elevation grid of this env's terrain mesh (set_height_grid); None: flat plane. It dies with the env.
        self.height_noise=HeightNoise(self.num_envs,int(self.cfg.seed or 0)^PERCEPTION_SEED,self.device) if self.cfg.perception else None
        self.rough_waiting=torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)  # set by the workflow after each step
        self.restart_ground=None  # (full-mission, practice) ground under each world's goals on its tile; set by the workflow per batch
        self.restart_transition_ground=None
        self._initial_reset_done=False
        self.gui_env_index=0  # the one world the camera and the panel show
        self.goal=torch.zeros(self.num_envs,3,device=self.device)
        self.episode_distance=torch.zeros(self.num_envs,device=self.device)
        self.episode_sample_kind=torch.ones(self.num_envs,dtype=torch.long,device=self.device)
        self.episode_transition_index=torch.full_like(self.episode_sample_kind,-1)
        from loadshift_q.learning_strategy import TRANSITION_DISTANCES, transition_offsets
        self.transition_distances=self.cfg.transition_distances or TRANSITION_DISTANCES
        self.transition_goal_offsets=transition_offsets(self.num_envs,self.cfg.seed,self.device,self.transition_distances) if self.cfg.bridge_practice else None
        self.distance=torch.zeros(self.num_envs,device=self.device)
        self.previous_distance=self.distance.clone()
        self.arrival_steps=torch.zeros(self.num_envs,device=self.device,dtype=torch.long)
        self._arrival_tick=torch.zeros(self.num_envs,device=self.device,dtype=torch.long)
        self.camera_mode="overview"
        self.stop_requested=False
        self.completed_updates=0
        self.last_episode=None
        self.path=[]
        # goal-reach training and validation recover too since the stage-8 400 review (train_recover_contacts, trainlog 131)
        self.dock=BatchedDockingState(self.num_envs,self.device,recover_approach_contacts=bool(getattr(self.cfg,'recover_approach_contacts',False) and (getattr(self.cfg,'evaluation',False) or getattr(self.cfg,'train_recover_contacts',False))))
        # Evidence only: the command in the policy observation that drove the last action.
        self._telemetry_policy_command=torch.full((self.num_envs,3),float("nan"),device=self.device)
        self._telemetry_previous_distance=torch.full_like(self.distance,float("nan"))
        self._telemetry_previous_phase=self.dock.phase.clone()
        self._telemetry_command_valid=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.approach=ApproachClock(self.num_envs,self.device)  # first supported stop of each world, NaN until it happens
        self.previous_linear_speed=torch.zeros(self.num_envs,device=self.device)
        self.dock_sample=None
        self.last_belly_point=torch.full((self.num_envs,3),float("nan"),device=self.device)
        self.belly_bottom_offset=torch.tensor((0.,0.,-PAD_BOTTOM),device=self.device).expand(self.num_envs,3)
        self.last_episodes=[]
        self.base_sensor_cfg=SceneEntityCfg("contact_forces",body_names="base")
        self.base_sensor_cfg.resolve(self.scene)
        self.fold_ids=self.scene["robot"].find_joints(".*(HFE|KFE)")[0]
        self.hfe_ids=self.scene["robot"].find_joints(".*HFE")[0]
        self.kfe_ids=self.scene["robot"].find_joints(".*KFE")[0]
        joint_action=self.action_manager.get_term("joint_pos")
        assert self.action_manager.active_terms==["joint_pos"] and joint_action.cfg.scale==.5 and joint_action.cfg.clip is None
        # Same12-action order as the native term. ActionManager clears this existing history on every reset.
        self.lower_fold_direction=self.scene["robot"].data.default_joint_pos.torch[:,joint_action._joint_ids].sign()
        self.lower_fold_direction*=torch.tensor([name.endswith(("HFE","KFE")) for name in joint_action._joint_names],device=self.device)
        self.previous_dock_potential=torch.zeros(self.num_envs,device=self.device)
        self.foot_body_ids,foot_names=self.scene['robot'].find_bodies('.*FOOT')
        self.foot_sensor_ids,sensor_names=self.scene['contact_forces'].find_bodies(foot_names,preserve_order=True)
        assert len(foot_names)==4 and sensor_names==foot_names, 'Foot velocity/contact names disagree'
        for viz in self.sim.visualizers:
            if getattr(viz,"_viewer",None) is not None:
                viz._viewer.register_ui_callback(self._ui,position="side")

    @property
    def goal_marker_lift(self):
        """Render-only goal ring height above the real ground; no reward reads it."""
        return .08

    def set_height_grid(self,grid):
        """The elevation grid (height_map.build_height_grid) of this env's terrain mesh, None for a flat plane. The grid belongs to the env: a rebuilt
        batch is a new env that gets its own, and close() releases this one, so a closed batch's grid never survives."""
        self.height_grid=grid

    def close(self):
        self.height_grid=None;self.height_noise=None
        super().close()

    def _show_goal(self):
        # One selected-world ring; every caller uses this path instead of overwriting it with goal points.
        # It is unlit yellow, screen-width4px, render-only; the real docking radius stays .25m.
        viewers=[viz._viewer for viz in self.sim.visualizers if getattr(viz,'_viewer',None) is not None]
        if not viewers:return
        import warp as wp
        angle=torch.arange(72,device=self.device)*(2*math.pi/72)
        ring=self.goal[self.gui_env_index].expand(72,3).clone()
        ring[:,0]+=.25*angle.cos();ring[:,1]+=.25*angle.sin()
        starts=wp.from_torch(ring.contiguous(),dtype=wp.vec3)
        ends=wp.from_torch(ring.roll(-1,0).contiguous(),dtype=wp.vec3)
        for viewer in viewers:
            viewer.renderer.line_width=4.
            viewer.log_lines('loadshift/destination-ring',starts,ends,(1.,1.,0.))

    def set_restart_ground(self,full,practice,transition=None):
        """Ground [m] under each world's full-mission goal and practice goal on its current tile, for worlds that restart there."""
        self.restart_ground=tuple(torch.as_tensor(h,dtype=self.goal_ground.dtype,device=self.device) for h in (full,practice))
        self.restart_transition_ground=None if transition is None else torch.as_tensor(transition,dtype=self.goal_ground.dtype,device=self.device)

    def set_goal_ground_height(self,indices,height):
        """Real ground height [m] under the destinations of `indices` (None: every world), scalar or one value per world.

        The height potential measures against this; the marker floats goal_marker_lift above it.
        """
        where=slice(None) if indices is None else torch.as_tensor(indices,dtype=torch.long,device=self.device)
        self.goal_ground[where]=torch.as_tensor(height,dtype=self.goal_ground.dtype,device=self.device)
        self.goal[where,2]=self.goal_ground[where]+self.goal_marker_lift
        self._show_goal()

    @property
    def cargo_relative(self):
        robot=self.scene["robot"].data
        return math_utils.quat_apply_inverse(robot.root_link_quat_w.torch,
            self.scene["cargo"].data.root_pos_w.torch-robot.root_link_pos_w.torch)

    @property
    def cargo_relative_velocity(self):
        robot,cargo=self.scene["robot"].data,self.scene["cargo"].data
        return relative_velocity(robot.root_link_quat_w.torch,robot.root_com_pos_w.torch,robot.root_com_lin_vel_w.torch,
            robot.root_ang_vel_w.torch,cargo.root_com_pos_w.torch,cargo.root_com_lin_vel_w.torch)

    @property
    def system_com_shift(self):
        """Whole-system COM minus robot-articulation COM [m], robot frame: model masses and measured body positions."""
        robot,cargo=self.scene["robot"].data,self.scene["cargo"].data
        mass,point=robot.body_mass.torch,robot.body_com_pos_w.torch
        robot_com=(mass[...,None]*point).sum(1)/mass.sum(1)[:,None]
        carried=cargo.body_mass.torch.reshape(self.num_envs,-1)[:,0]
        return math_utils.quat_apply_inverse(robot.root_link_quat_w.torch,
            carried[:,None]/(mass.sum(1)+carried)[:,None]*(cargo.root_com_pos_w.torch-robot_com))

    def base_contact_force(self):
        """Measured net contact force [N] on the base body (pad, trunk and anything else), to compare with the pad-only belly force."""
        history=self.scene["contact_forces"].data.net_forces_w.torch[:,self.base_sensor_cfg.body_ids]
        return torch.linalg.vector_norm(history,dim=-1).amax(-1)

    def contact_point_goal_distance(self):
        """Horizontal distance [m] from the current belly contact point to the destination; NaN without belly contact."""
        if not self.dock_sample:return torch.full((self.num_envs,),float("nan"),device=self.device)
        return torch.linalg.vector_norm(self.dock_sample["point"][:,:2]-self.goal[:,:2],dim=-1)

    def cargo_contact(self):
        """Measured box-on-cargo contact force [N] as (total, normal, friction) per world, or None without the sensor."""
        if "cargo_contact" not in self.scene.sensors:return None
        data=self.scene["cargo_contact"].data
        total,friction=data.force_matrix_w.torch[:,0,0],data.friction_force_matrix_w.torch[:,0,0]
        return tuple(torch.linalg.vector_norm(v,dim=-1) for v in (total,total-friction,friction))

    def _command(self):
        if not hasattr(self,"goal"):return
        data=self.scene["robot"].data
        delta=self.goal-data.root_link_pos_w.torch
        self.distance=torch.linalg.vector_norm(delta[:,:2],dim=-1)
        # Destination direction is horizontal. Ground height must not turn robot roll/pitch into steering commands.
        local=math_utils.quat_apply_inverse(math_utils.yaw_quat(data.root_link_quat_w.torch),delta)
        cmd=self.command_manager.get_term("base_velocity")
        cmd.vel_command_b[:]=goal_velocity(local[:,:2],self.distance,self.cfg.level)
        speed=torch.linalg.vector_norm(data.root_lin_vel_w.torch[:,:2],dim=-1)
        if self.cfg.docking_required and hasattr(self,"dock"):
            active=self.episode_length_buf!=self._arrival_tick
            self.dock_sample=self._measure_dock()
            done=self.dock.update(self.dock_sample,self.step_dt,active)
            self.approach.update(self.dock.phase,self.episode_length_buf*self.step_dt)
            # Arrival needs the belly hold AND an on-time approach. A late world plays on to the time-out; nothing aborts it.
            self.arrival_steps=(done&self.approach.verified(self.cfg.level,getattr(self,'episode_distance',self.cfg.mission_distance))).long()*50
            self.previous_linear_speed=torch.where(active,self.dock_sample["linear_speed"],self.previous_linear_speed)
            # Keep the destination visible in the existing velocity observation while crouching. Erasing it made drift
            # outside the circle unobservable to the 49-input policy. Only a tiny translation correction is allowed.
            lower=self.dock.phase>=2
            correction=local[:,:2]
            correction=correction*(.04/torch.linalg.vector_norm(correction,dim=-1).clamp_min(.04))[:,None]
            cmd.vel_command_b[:,:2]=torch.where(lower[:,None],correction,cmd.vel_command_b[:,:2])
            cmd.vel_command_b[lower,2]=0.
            cmd.vel_command_b[lower&(self.distance<BRAKE_RADIUS)]=0.  # Preserve the existing lowering correction radius.
        else:
            next_count=torch.where((self.distance<.25)&(speed<.05),self.arrival_steps+1,0)
            self.arrival_steps=torch.where(self.episode_length_buf!=self._arrival_tick,next_count,self.arrival_steps)
        self._arrival_tick=self.episode_length_buf.clone()

    def _measure_dock(self):
        d=self.scene["robot"].data
        g=d.projected_gravity_b.torch
        sensor=self.scene["belly_contact"].data
        forces=sensor.normal_force_matrix_w.torch[:,0]
        magnitudes=torch.linalg.vector_norm(forces,dim=-1)
        index=magnitudes.argmax(-1)
        point=sensor.contact_pos_w.torch[torch.arange(self.num_envs,device=self.device),0,index]
        current=torch.isfinite(point).all(-1)&(magnitudes.sum(-1)>1.)
        recent=(torch.linalg.vector_norm(sensor.normal_force_matrix_w_history.torch,dim=-1)>1.).flatten(1).any(-1)
        self.last_belly_point=torch.where(current[:,None],point,self.last_belly_point)
        self.last_belly_point=torch.where(recent[:,None],self.last_belly_point,float("nan"))
        roll=torch.atan2(-g[:,1],-g[:,2])*180/math.pi
        pitch=torch.atan2(g[:,0],torch.linalg.vector_norm(g[:,1:],dim=-1))*180/math.pi
        bottom=d.root_link_pos_w.torch+math_utils.quat_apply(d.root_link_quat_w.torch,self.belly_bottom_offset)
        feet=d.body_link_pos_w.torch[:,self.foot_body_ids]
        contacts=torch.linalg.vector_norm(self.scene['contact_forces'].data.net_normal_forces_w.torch[:,self.foot_sensor_ids],dim=-1)>1.
        foot_speeds=torch.linalg.vector_norm(d.body_link_lin_vel_w.torch[:,self.foot_body_ids],dim=-1)
        foot_metrics=batched_foot_goal_measurement(feet,self.goal,contacts,foot_speeds)
        return dict(foot_positions_w=feet,foot_contacts=contacts,foot_speeds_mps=foot_speeds,**foot_metrics,
            distance=self.distance,goal=self.goal,speed=torch.linalg.vector_norm(d.root_lin_vel_w.torch[:,:2],dim=-1),
            belly_bottom_position=bottom,belly_clearance_m=bottom[:,2]-self.goal_ground,
            linear_speed=torch.linalg.vector_norm(d.root_lin_vel_w.torch,dim=-1),previous_linear_speed=self.previous_linear_speed,
            angular_speed=torch.linalg.vector_norm(d.root_ang_vel_w.torch,dim=-1),tilt=torch.maximum(roll.abs(),pitch.abs()),
            body_contact=mdp.illegal_contact(self,1.,self.base_sensor_cfg),belly_force_n=magnitudes.sum(-1),point=point,
            recent=recent,recent_point=self.last_belly_point,
            feet_supported=contacts.sum(-1),
            min_hfe_abs=d.joint_pos.torch[:,self.hfe_ids].abs().amin(-1),min_kfe_abs=d.joint_pos.torch[:,self.kfe_ids].abs().amin(-1),cargo_lost=cargo_lost(self))

    def _reset_idx(self,env_ids):
        # The initial reset is always native; afterwards a deferred rough batch keeps finished worlds where they ended, or restarts
        # them natively on their own tile (restart_finished_worlds). A world the workflow marks waiting is always held.
        deferred=self.cfg.defer_rough_reset and getattr(self,"_initial_reset_done",False)
        # Capture terminal evidence BEFORE the native reset overwrites robot/cargo state.
        if hasattr(self,"goal"):
            # Worlds already waiting were counted when they first finished; they must not be recorded again every step.
            fresh=env_ids[~self.rough_waiting[env_ids]] if deferred else env_ids
            self.last_episodes=self.snapshots(fresh[self.episode_length_buf[fresh]>0])
            self.last_episode=self.last_episodes[0] if self.last_episodes else None
            if deferred and self.cfg.restart_finished_worlds:
                env_ids=fresh
                if not len(env_ids):return
            elif deferred or (self.cfg.evaluation and bool((self.episode_length_buf[env_ids]>0).any())):
                return
        super()._reset_idx(env_ids)
        if getattr(self,"height_noise",None) is not None:self.height_noise.redraw(env_ids)  # a restarted world gets a new elevation-map drift
        if not hasattr(self,"goal"):
            return
        data=self.scene["robot"].data
        self.rough_waiting[env_ids]=False  # a natively reset world runs its episode again
        self.goal[env_ids]=data.root_link_pos_w.torch[env_ids].clone()
        from loadshift_q.learning_strategy import sample_distances
        shown=self.gui_env_index if self.cfg.mission_distance>=5. and self.sim.visualizers else None
        full=self.route_distance[env_ids] if self.route_distance is not None else self.cfg.mission_distance
        distance,kind,near_index=sample_distances(env_ids,full,evaluation=self.cfg.evaluation or getattr(self.cfg,'full_missions_only',False),zero_fraction=getattr(self.cfg,'zero_fraction',None),
            gui_env=shown,enabled=getattr(self.cfg,'bridge_practice',False),transition_distances=self.transition_distances)
        self.episode_distance[env_ids]=distance
        self.episode_sample_kind[env_ids]=kind
        self.episode_transition_index[env_ids]=near_index
        offsets=goal_offsets(distance,self.route_heading[env_ids] if self.route_heading is not None else self.cfg.goal_heading)
        if getattr(self.cfg,'bridge_practice',False):
            offsets=torch.where((kind==2)[:,None],self.transition_goal_offsets[near_index.clamp_min(0),env_ids],offsets)
        self.goal[env_ids,:2]+=offsets
        ground=self.scene.env_origins[env_ids,2]  # the workflow refines rough worlds with set_goal_ground_height
        if deferred and self.restart_ground is not None:
            # A world restarting on its tile redraws a practice or a full mission: the ground the workflow measured under that goal.
            full,practice=self.restart_ground
            from loadshift_q.learning_strategy import select_ground
            ground=select_ground(env_ids,kind,near_index,full,practice,self.restart_transition_ground)
        self.goal_ground[env_ids]=ground
        self.goal[env_ids,2]=self.goal_ground[env_ids]+self.goal_marker_lift
        state=self.scene["cargo"].data.default_root_state.torch[env_ids].clone()
        offset=torch.zeros(len(env_ids),3,device=self.device)
        offset[:,0]=torch.rand(len(env_ids),device=self.device)*.08-.04
        offset[:,1]=torch.rand(len(env_ids),device=self.device)*.04-.02
        offset[:,2]=.34
        state[:,:3]=data.root_link_pos_w.torch[env_ids]+math_utils.quat_apply(data.root_link_quat_w.torch[env_ids],offset)
        if not self.cfg.cargo_enabled:state[:,:3]+=50.
        state[:,3:7]=data.root_link_quat_w.torch[env_ids]
        state[:,7:]=0.
        self.scene["cargo"].write_root_state_to_sim(state,env_ids=env_ids)
        self.arrival_steps[env_ids]=0
        self.dock.reset(env_ids);self.approach.reset(env_ids);self.previous_linear_speed[env_ids]=0.;self.last_belly_point[env_ids]=float("nan")
        self.previous_dock_potential[env_ids]=dock_potential(self)[env_ids]
        self._arrival_tick[env_ids]=0
        self.path=[]
        self._command()
        self.previous_distance=self.distance.clone()
        self._telemetry_policy_command[env_ids]=float("nan")
        self._telemetry_previous_distance[env_ids]=float("nan")
        self._telemetry_previous_phase[env_ids]=self.dock.phase[env_ids]
        self._telemetry_command_valid[env_ids]=False
        self._show_goal()
        self._initial_reset_done=True

    def step(self,action):
        # Capture before _command: action was computed from the preceding policy observation.
        self._telemetry_policy_command=self.command_manager.get_term("base_velocity").vel_command_b.clone()
        self._telemetry_previous_distance=self.distance.clone()
        self._telemetry_previous_phase=self.dock.phase.clone()
        self._telemetry_command_valid.fill_(True)
        self.previous_distance=self.distance.clone()
        self.previous_dock_potential=dock_potential(self)
        self._command()
        action=limit_lower_folding(action,self.action_manager.action,self.dock.phase,self.lower_fold_direction,self.cfg.actions.joint_pos.scale,self.step_dt)
        result=super().step(action)
        self._command()
        # Native observations were computed before our destination command update.
        self.obs_buf=self.observation_manager.compute()
        result=(self.obs_buf,*result[1:])
        if self.cfg.evaluation:self.path.append(self.snapshot())
        if self.cfg.gui_training:
            self._camera()
        return result

    def _navigation_telemetry(self):
        """Read physics and saved input command without updating commands, observations or reward state."""
        d=self.scene["robot"].data
        fields=navigation_telemetry(root_position_w=d.root_link_pos_w.torch,root_quaternion_xyzw=d.root_link_quat_w.torch,
            goal_position_w=self.goal,linear_velocity_w=d.root_lin_vel_w.torch,angular_velocity_w=d.root_ang_vel_w.torch,
            policy_command_b=self._telemetry_policy_command,previous_distance_m=self._telemetry_previous_distance,
            phase=self.dock.phase,previous_phase=self._telemetry_previous_phase,dt=self.step_dt)
        fields["policy_command_valid"]=self._telemetry_command_valid.clone()
        return fields

    def snapshots(self,ids):
        if not len(ids):return []
        d=self.scene["robot"].data;g=d.projected_gravity_b.torch
        public_kind=torch.where(self.episode_sample_kind==1,0,torch.where(self.episode_sample_kind==0,1,self.episode_transition_index+2))
        fields=dict(time_s=self.episode_length_buf*self.step_dt,mission_distance=self.episode_distance,training_sample_kind=self.episode_sample_kind,episode_kind=public_kind,
            position=d.root_link_pos_w.torch,goal=self.goal,
            distance=self.distance,speed=torch.linalg.vector_norm(d.root_lin_vel_w.torch[:,:2],dim=-1),
            roll_deg=torch.atan2(-g[:,1],-g[:,2])*180/math.pi,
            pitch_deg=torch.atan2(g[:,0],torch.linalg.vector_norm(g[:,1:],dim=-1))*180/math.pi,
            body_contact=mdp.illegal_contact(self,1.,self.base_sensor_cfg),unsafe_body_contact=self.dock.failed,
            cargo_relative=self.cargo_relative,arrived=self.arrival_steps>=50,cargo_lost=cargo_lost(self),
            phase=self.dock.phase,hold_s=self.dock.held_s,docking_verified=(self.dock.phase==4)&~self.dock.failed,
            touchdown_speed=self.dock.touchdown_speed,cargo_relative_velocity=self.cargo_relative_velocity,system_com_shift=self.system_com_shift)
        if self.dock_sample:
            for key in ("belly_force_n","belly_clearance_m","min_hfe_abs","min_kfe_abs","feet_supported","linear_speed","angular_speed"):fields[key]=self.dock_sample[key]
            for key in ('foot_contacts','foot_speeds_mps','foot_goal_distances_m','feet_in_goal','supported_feet_in_goal','settled_feet_in_goal','settled_feet_supported','foot_measurement_valid'):fields[key]=self.dock_sample[key]
            fields['qualified_stop_s']=self.dock.qualified_stop_s
            fields["belly_bottom_position"]=self.dock_sample["belly_bottom_position"]
            fields["belly_contact_position"]=self.dock_sample["point"]
        contact=self.cargo_contact()
        if contact:fields.update(zip(CONTACT_KEYS,contact))
        fields.update(dock_allowed=self.dock.allowed,dock_holding=self.dock.holding,base_contact_force_n=self.base_contact_force(),
            contact_point_goal_distance_m=self.contact_point_goal_distance(),approach_time_s=self.approach.time_s,
            approach_deadline_s=(8.+1.5*self.cfg.level)*(self.episode_distance/2.).clamp_min(1.),speed_verified=self.approach.verified(self.cfg.level,self.episode_distance))
        fields.update(self._navigation_telemetry())
        if self.route_heading is not None:
            fields.update(route_heading=self.route_heading,route_distance=self.route_distance,route_corner=self.route_corner,route_start_xy=self.route_start_xy)
        if hasattr(self,'foot_body_ids'):
            feet=d.body_link_pos_w.torch[:,self.foot_body_ids]
            fields['foot_positions_w_flat']=feet.reshape(self.num_envs,12)
            if self.route_start_xy is not None or getattr(self.cfg,'mission_layout',None):
                start=self.route_start_xy if self.route_start_xy is not None else torch.tensor(self.cfg.mission_layout['start_xy'],device=self.device)
                lower=self.scene.env_origins[:,:2]-start
                fields['min_foot_tile_edge_distance_m']=torch.minimum(feet[:,:,:2]-lower[:,None,:],lower[:,None,:]+8.-feet[:,:,:2]).amin((1,2))
        widths=[v.shape[1] if v.ndim==2 else 1 for v in fields.values()]
        rows=torch.cat([v.reshape(self.num_envs,-1).float() for v in fields.values()],-1)[ids].cpu().tolist()
        output=[]
        for index,row in zip(ids.tolist(),rows):
            sample={};offset=0
            for key,width in zip(fields,widths):
                value=row[offset:offset+width] if width>1 else row[offset];offset+=width
                if key in ("body_contact","unsafe_body_contact","arrived","cargo_lost","docking_verified","dock_allowed","dock_holding","speed_verified","phase_changed","policy_command_valid","goal_heading_valid"):value=bool(value)
                if key in ("phase_from","phase_to","episode_kind"):value=int(value)
                if key in ("goal_heading_world_rad","goal_heading_error_rad","goal_bearing_body_rad","goal_distance_progress_m","goal_distance_progress_m_per_s") and not math.isfinite(value):value=None
                if key=="policy_command_b" and not sample.get("policy_command_valid",bool(self._telemetry_command_valid[index])):value=None
                if key=="belly_contact_position" and not all(math.isfinite(v) for v in value):value=None
                if key in ("contact_point_goal_distance_m","approach_time_s") and not math.isfinite(value):value=None
                sample[key]=value
            sample["telemetry_schema"]=TELEMETRY_SCHEMA
            from loadshift_q.learning_strategy import KIND_NAMES
            sample["training_sample_kind"]=KIND_NAMES[int(sample["training_sample_kind"])]
            sample["dock_phase"]=("approach","brake","lower","hold","done")[int(sample.pop("phase"))]
            if 'foot_positions_w_flat' in sample:
                flat=sample.pop('foot_positions_w_flat');sample['foot_positions_w']=[flat[j:j+3] for j in range(0,12,3)]
                sample['belly_clearance_goal_ref_m']=sample.get('belly_clearance_m')
            sample.update(env_index=index,docking_required=self.cfg.docking_required,docking_contract=DOCKING_CONTRACT,cargo_relative_speed=math.hypot(*sample["cargo_relative_velocity"]),
                cargo_contact_source="newton-contact-sensor" if contact else NO_CONTACT_SENSOR)
            if not contact:sample.update(dict.fromkeys(CONTACT_KEYS))
            for key in COMPACT_KEYS:sample[key]=[round(v,6) for v in sample[key]] if isinstance(sample[key],list) else round(sample[key],6)
            output.append(sample)
        return output

    def snapshot(self,index=0):
        from loadshift_q.learning_strategy import KIND_NAMES
        d=self.scene["robot"].data
        g=d.projected_gravity_b.torch[index].tolist()
        sample=dict(time_s=float(self.episode_length_buf[index])*self.step_dt,mission_distance=float(self.episode_distance[index]),
            training_sample_kind=KIND_NAMES[int(self.episode_sample_kind[index])],
            episode_kind=0 if int(self.episode_sample_kind[index])==1 else (1 if int(self.episode_sample_kind[index])==0 else int(self.episode_transition_index[index])+2),
            position=d.root_link_pos_w.torch[index].tolist(),goal=self.goal[index].tolist(),
            distance=float(self.distance[index]),speed=float(torch.linalg.vector_norm(d.root_lin_vel_w.torch[index,:2])),
            roll_deg=math.degrees(math.atan2(-g[1],-g[2])),
            pitch_deg=math.degrees(math.atan2(g[0],math.hypot(g[1],g[2]))),
            body_contact=bool(mdp.illegal_contact(self,1.,self.base_sensor_cfg)[index]),
            # stage-5 2800 review: a formal mission ends FALL_RECORD_S after the first unsafe contact (goal_reach._recorded_end), so the
            # termination term turned on 5 s late and the evaluation missed a contact the robot recovered from. The flag is now set from
            # the first trigger (fall_time), as in training, where the episode ends at the trigger.
            unsafe_body_contact=bool(self.termination_manager.get_term("base_contact")[index]) or (getattr(self,'fall_time',None) is not None and math.isfinite(float(self.fall_time[index]))),
            cargo_relative=self.cargo_relative[index].tolist(),arrived=bool(self.arrival_steps[index]>=50),
            cargo_lost=bool(cargo_lost(self)[index]))
        sample.update(docking_required=self.cfg.docking_required,docking_contract=DOCKING_CONTRACT,dock_phase=("approach","brake","lower","hold","done")[int(self.dock.phase[index])],
            hold_s=float(self.dock.held_s[index]),docking_verified=bool((self.dock.phase[index]==4)&~self.dock.failed[index]),
            touchdown_speed=float(self.dock.touchdown_speed[index]))
        sample['qualified_stop_s']=float(self.dock.qualified_stop_s[index])
        if self.dock_sample:
            for key in ('foot_contacts','foot_speeds_mps','foot_goal_distances_m','feet_in_goal','supported_feet_in_goal','settled_feet_in_goal','settled_feet_supported','foot_measurement_valid'):
                sample[key]=self.dock_sample[key][index].tolist()
        approach,deadline=float(self.approach.time_s[index]),approach_deadline(self.cfg.level,float(self.episode_distance[index]))
        sample.update(approach_time_s=approach if math.isfinite(approach) else None,approach_deadline_s=deadline,speed_verified=approach<=deadline)  # NaN: not stopped, not verified
        if self.dock_sample:
            sample.update({key:float(self.dock_sample[key][index]) for key in ("belly_force_n","belly_clearance_m","min_hfe_abs","min_kfe_abs","feet_supported","linear_speed","angular_speed")})
            sample["belly_bottom_position"]=self.dock_sample["belly_bottom_position"][index].tolist()
            point=self.dock_sample["point"][index]
            sample["belly_contact_position"]=point.tolist() if bool(torch.isfinite(point).all()) else None
        velocity=self.cargo_relative_velocity[index].tolist();contact=self.cargo_contact()
        sample.update(cargo_relative_velocity=velocity,cargo_relative_speed=math.hypot(*velocity),system_com_shift=self.system_com_shift[index].tolist(),
            cargo_contact_source="newton-contact-sensor" if contact else NO_CONTACT_SENSOR)
        sample.update(zip(CONTACT_KEYS,(float(v[index]) for v in contact) if contact else (None,)*len(CONTACT_KEYS)))
        distance=float(self.contact_point_goal_distance()[index])
        sample.update(dock_allowed=bool(self.dock.allowed[index]),dock_holding=bool(self.dock.holding[index]),
            base_contact_force_n=float(self.base_contact_force()[index]),contact_point_goal_distance_m=distance if math.isfinite(distance) else None)
        sample["env_index"]=index
        for key,tensor in self._navigation_telemetry().items():
            value=tensor[index].tolist()
            sample[key]=None if isinstance(value,float) and not math.isfinite(value) else value
        if not sample["policy_command_valid"]:sample["policy_command_b"]=None
        sample["telemetry_schema"]=TELEMETRY_SCHEMA
        if hasattr(self,'foot_body_ids'):
            feet=d.body_link_pos_w.torch[index,self.foot_body_ids].tolist()
            sample['foot_positions_w']=feet
            if self.route_start_xy is not None or getattr(self.cfg,'mission_layout',None):
                origin=self.scene.env_origins[index,:2].tolist()
                start=self.route_start_xy[index].tolist() if self.route_start_xy is not None else self.cfg.mission_layout['start_xy']
                lower=[origin[j]-start[j] for j in (0,1)]
                sample['min_foot_tile_edge_distance_m']=min(min(foot[j]-lower[j],lower[j]+8.-foot[j]) for foot in feet for j in (0,1))
            sample['belly_clearance_goal_ref_m']=sample.get('belly_clearance_m')
        return sample

    def _camera(self):
        if self.camera_mode=="free": return
        p=self.scene["robot"].data.root_link_pos_w.torch[self.gui_env_index].tolist()
        if self.camera_mode=="follow": eye=(p[0]+2.5,p[1]-3.1,p[2]+2.); target=(p[0],p[1],p[2]-.1)
        elif self.camera_mode=="cargo": eye=(p[0]+.8,p[1]-.9,p[2]+.9);target=(p[0],p[1],p[2]+.34)
        else:
            goal=self.goal[self.gui_env_index].tolist(); target=((p[0]+goal[0])/2,(p[1]+goal[1])/2,p[2])
            span=max(5.,float(self.episode_distance[self.gui_env_index]))
            target=(target[0],target[1],(p[2]+goal[2])/2)
            eye=(target[0]+span*.7,target[1]-span,target[2]+span*.75)
        self.sim.set_camera_view(eye=eye,target=target)

    def _ui(self, _imgui=None):
        from imgui_bundle import imgui
        if imgui.collapsing_header("LoadShift-Q Delivery",imgui.TreeNodeFlags_.default_open):
            if hasattr(self,"preview_policy_updates") or hasattr(self,"learner_updates"):
                # A CPU preview of a saved policy beside the live learner: two update counts, never one merged number.
                count=lambda name:"-" if getattr(self,name,None) is None else getattr(self,name)
                imgui.text(f"CPU preview, real time | Policy update {count('preview_policy_updates')} | Learner update {count('learner_updates')} | Stage {self.cfg.level+1}")
            else:
                imgui.text(f"Completed PPO updates: {self.completed_updates} | Stage {self.cfg.level+1} | Worlds {self.num_envs}")
            shown=self.gui_env_index
            imgui.text(f"Actual GPU env {shown} / {self.num_envs} | Stage {getattr(self,'training_stage',self.cfg.level+1)} | PPO completed {self.completed_updates}")
            imgui.text(f"State: {getattr(self,'training_phase','rollout')} | Rollout step {getattr(self,'rollout_step',0)}/32")
            if getattr(self,'runtime_mode','normal')=='quiet':imgui.text(f"Quiet mode: {getattr(self,'runtime_duty_cycle',1.)*100:.0f}% work budget, cooling pauses")
            distance=float(self.episode_distance[shown])
            imgui.text("Lowering practice at goal (0m), not a full mission" if distance<.01 else f"Mission initial distance: {distance:.2f} m")
            index=int(self.dock.phase[shown])
            phase=("approach","brake","lower","hold","done")[index]
            imgui.text(f"Destination: {self.distance[shown]:.2f} m | {phase} | hold {float(self.dock.held_s[shown]):.2f}s")
            stopped,deadline=float(self.approach.time_s[shown]),approach_deadline(self.cfg.level,self.cfg.mission_distance if self.route_distance is None else float(self.route_distance[shown]))
            elapsed=stopped if math.isfinite(stopped) else float(self.episode_length_buf[shown])*self.step_dt
            command=self.command_manager.get_term("base_velocity").vel_command_b[shown]
            intent=INTENT[index] if index else f"command {float(command[:2].norm()):.2f} m/s, turn {float(command[2]):.2f} rad/s"
            imgui.text(f"Approach {elapsed:.1f} s of {deadline:g} s{' (late)' if elapsed>deadline else ''} | {intent}")
            imgui.text_wrapped(f"Walk to circle, stop, fold legs, hold belly within {BELLY_CLEARANCE_MAX*100:g}cm of ground for 1s; contact optional")
            if self.dock_sample:imgui.text(f"Belly clearance: {float(self.dock_sample['belly_clearance_m'][shown])*100:.1f} cm")
            if self.dock_sample:imgui.text(f"Stop qualified {float(self.dock.qualified_stop_s[shown]):.2f}/0.50s | diagnostic still feet {int(self.dock_sample['settled_feet_supported'][shown])}/4")
            imgui.text_wrapped("Green arrow: commanded velocity | Blue: actual velocity")
            imgui.text_wrapped("Cyan glass panels + dark fixed mounts | Orange: free cargo")
            for mode in ("overview","follow","cargo","free"):
                if imgui.button(mode): self.camera_mode=mode
                imgui.same_line()
            imgui.new_line()
            if imgui.button("Save and stop after current PPO update"):
                self.stop_requested=True
