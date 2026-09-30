"""Destination delivery with a compound box and separate passive six-DOF cargo."""
from pathlib import Path
import math
import torch
from isaaclab.utils import configclass, math as math_utils
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import RewardTermCfg, TerminationTermCfg, SceneEntityCfg, ObservationTermCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.envs import mdp
from loadshift_q.docking import BatchedDockingState
import isaaclab.sim as sim_utils
from isaaclab_tasks.contrib.velocity.config.anymal_c.flat_env_cfg import AnymalCFlatEnvCfg


def goal_progress(env):
    env.distance=torch.linalg.vector_norm((env.goal-env.scene["robot"].data.root_link_pos_w.torch)[:,:2],dim=-1)
    return (env.previous_distance-env.distance)/env.step_dt


def arrived(env):
    env._command()
    return env.arrival_steps >= 50


def cargo_lost(env):
    return (env.cargo_relative[:,0].abs()>.31) | (env.cargo_relative[:,1].abs()>.23) | (env.cargo_relative[:,2]<.20) | (env.cargo_relative[:,2]>.55)


def cargo_motion(env):
    return (env.scene["cargo"].data.root_lin_vel_w.torch-env.scene["robot"].data.root_lin_vel_w.torch).square().sum(-1)

def delivery_failure(env):
    contact=env.termination_manager.get_term("base_contact")
    return contact | cargo_lost(env) if env.cfg.cargo_enabled else contact

def dock_phase(env):
    if not hasattr(env,"dock"):return torch.zeros(env.num_envs,1,device=env.device)
    return (env.dock.phase>=2).float()[:,None]


def unsafe_contact(env):
    env._command()
    if not env.cfg.docking_required:return mdp.illegal_contact(env,1.,env.base_sensor_cfg)
    return env.dock.failed


def dock_potential(env):
    data=env.scene["robot"].data
    target=data.default_joint_pos.torch[:,env.fold_ids]*3.6
    error=(data.joint_pos.torch[:,env.fold_ids]-target).square().mean(-1)
    height=data.root_link_pos_w.torch[:,2]-env.goal[:,2]
    return torch.exp(-2.*error)+torch.exp(-25.*(height-.115).square())


def docking_progress(env):
    # Potential differences do not pay forever for hovering in a crouch above the floor.
    active=(env.dock.phase>=2)&~env.dock.failed
    return ((dock_potential(env)-env.previous_dock_potential)/env.step_dt-.25+2.*(env.dock.phase==3))*active


def supported_stop(env):
    d=env.scene["robot"].data
    return -(d.root_lin_vel_w.torch.square().sum(-1)+.1*d.root_ang_vel_w.torch.square().sum(-1))*(env.dock.phase>=1)


def gait_anchor(env):
    if not hasattr(env,"teacher_actions"):return torch.zeros(env.num_envs,device=env.device)
    return -(env.action_manager.action-env.teacher_actions).square().mean(-1)*(env.dock.phase<2)


def arrival_reward(env):
    # RewardManager multiplies every term by dt; terminal bonuses must be per event.
    return (arrived(env) & ~delivery_failure(env)).float()/env.step_dt

def failure_reward(env):
    return delivery_failure(env).float()/env.step_dt


@configclass
class DeliveryCfg(AnymalCFlatEnvCfg):
    gui_training: bool = False
    cargo_mass: float = 8.0
    level: int = 0
    mission_distance: float = 2.0
    cargo_enabled: bool = True
    evaluation: bool = False
    docking_required: bool = True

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
        self.rewards.goal_progress=RewardTermCfg(func=goal_progress,weight=.2)
        self.rewards.arrived=RewardTermCfg(func=arrival_reward,weight=200.)
        self.rewards.delivery_failure=RewardTermCfg(func=failure_reward,weight=-200.)
        self.rewards.cargo_motion=RewardTermCfg(func=cargo_motion,weight=-.05)
        self.rewards.docking_progress=RewardTermCfg(func=docking_progress,weight=8.)
        self.rewards.supported_stop=RewardTermCfg(func=supported_stop,weight=5.)
        self.rewards.gait_anchor=RewardTermCfg(func=gait_anchor,weight=.5)
        self.terminations.base_contact=TerminationTermCfg(func=unsafe_contact)
        self.terminations.arrived=TerminationTermCfg(func=arrived)
        self.terminations.cargo_lost=TerminationTermCfg(func=cargo_lost)


class DeliveryEnv(ManagerBasedRLEnv):
    def __init__(self,cfg,**kwargs):
        super().__init__(cfg,**kwargs)
        self.goal=torch.zeros(self.num_envs,3,device=self.device)
        self.distance=torch.zeros(self.num_envs,device=self.device)
        self.previous_distance=self.distance.clone()
        self.arrival_steps=torch.zeros(self.num_envs,device=self.device,dtype=torch.long)
        self._arrival_tick=torch.zeros(self.num_envs,device=self.device,dtype=torch.long)
        self.camera_mode="overview"
        self.stop_requested=False
        self.completed_updates=0
        self.last_episode=None
        self.path=[]
        self.dock=BatchedDockingState(self.num_envs,self.device)
        self.previous_linear_speed=torch.zeros(self.num_envs,device=self.device)
        self.dock_sample=None
        self.last_belly_point=torch.full((self.num_envs,3),float("nan"),device=self.device)
        self.last_episodes=[]
        self.base_sensor_cfg=SceneEntityCfg("contact_forces",body_names="base")
        self.base_sensor_cfg.resolve(self.scene)
        self.fold_ids=self.scene["robot"].find_joints(".*(HFE|KFE)")[0]
        self.hfe_ids=self.scene["robot"].find_joints(".*HFE")[0]
        self.kfe_ids=self.scene["robot"].find_joints(".*KFE")[0]
        self.previous_dock_potential=torch.zeros(self.num_envs,device=self.device)
        self.foot_sensor_ids=self.scene["contact_forces"].find_bodies(".*FOOT")[0]
        from isaaclab.markers import VisualizationMarkers,VisualizationMarkersCfg
        self.goal_marker=VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/DeliveryGoal",
            markers={"goal":sim_utils.CylinderCfg(radius=.25,height=.025,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.,.9,.05)))}))
        for viz in self.sim.visualizers:
            if getattr(viz,"_viewer",None) is not None:
                viz._viewer.register_ui_callback(self._ui,position="side")

    @property
    def cargo_relative(self):
        robot=self.scene["robot"].data
        return math_utils.quat_apply_inverse(robot.root_link_quat_w.torch,
            self.scene["cargo"].data.root_pos_w.torch-robot.root_link_pos_w.torch)

    def _command(self):
        if not hasattr(self,"goal"):return
        data=self.scene["robot"].data
        delta=self.goal-data.root_link_pos_w.torch
        self.distance=torch.linalg.vector_norm(delta[:,:2],dim=-1)
        # Destination direction is horizontal. Ground height must not turn robot roll/pitch into steering commands.
        local=math_utils.quat_apply_inverse(math_utils.yaw_quat(data.root_link_quat_w.torch),delta)
        cmd=self.command_manager.get_term("base_velocity")
        cmd.vel_command_b[:,:2]=local[:,:2]/self.distance.clamp_min(.01)[:,None]*.35
        angle=torch.atan2(local[:,1],local[:,0])
        cmd.vel_command_b[:,2]=(angle*1.5).clamp(-.6,.6)
        # Stop inside an inner margin so small gait drift cannot repeatedly leave the arrival circle.
        cmd.vel_command_b[self.distance<.15]=0.
        speed=torch.linalg.vector_norm(data.root_lin_vel_w.torch[:,:2],dim=-1)
        if self.cfg.docking_required and hasattr(self,"dock"):
            active=self.episode_length_buf!=self._arrival_tick
            self.dock_sample=self._measure_dock()
            done=self.dock.update(self.dock_sample,self.step_dt,active)
            self.arrival_steps=done.long()*50
            self.previous_linear_speed=torch.where(active,self.dock_sample["linear_speed"],self.previous_linear_speed)
            cmd.vel_command_b[self.dock.phase>=2]=0.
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
        return dict(distance=self.distance,goal=self.goal,speed=torch.linalg.vector_norm(d.root_lin_vel_w.torch[:,:2],dim=-1),
            linear_speed=torch.linalg.vector_norm(d.root_lin_vel_w.torch,dim=-1),previous_linear_speed=self.previous_linear_speed,
            angular_speed=torch.linalg.vector_norm(d.root_ang_vel_w.torch,dim=-1),tilt=torch.maximum(roll.abs(),pitch.abs()),
            body_contact=mdp.illegal_contact(self,1.,self.base_sensor_cfg),belly_force_n=magnitudes.sum(-1),point=point,
            recent=recent,recent_point=self.last_belly_point,
            feet_supported=(torch.linalg.vector_norm(self.scene["contact_forces"].data.net_normal_forces_w.torch[:,self.foot_sensor_ids],dim=-1)>1.).sum(-1),
            min_hfe_abs=d.joint_pos.torch[:,self.hfe_ids].abs().amin(-1),min_kfe_abs=d.joint_pos.torch[:,self.kfe_ids].abs().amin(-1),cargo_lost=cargo_lost(self))

    def _reset_idx(self,env_ids):
        # Capture terminal evidence BEFORE the native reset overwrites robot/cargo state.
        if hasattr(self,"goal"):
            self.last_episodes=self.snapshots(env_ids[self.episode_length_buf[env_ids]>0])
            self.last_episode=self.last_episodes[0] if self.last_episodes else None
            if self.cfg.evaluation and bool((self.episode_length_buf[env_ids]>0).any()):
                return
        super()._reset_idx(env_ids)
        if not hasattr(self,"goal"):
            return
        data=self.scene["robot"].data
        self.goal[env_ids]=data.root_link_pos_w.torch[env_ids].clone()
        distance=torch.full((len(env_ids),),self.cfg.mission_distance,device=self.device)
        if not self.cfg.evaluation and self.cfg.level==0:
            # Training-only near-goal samples teach lowering; every exam still walks the full mission.
            distance=torch.where(torch.rand(len(env_ids),device=self.device)<.25,.1,distance)
        self.goal[env_ids,0]+=distance
        self.goal[env_ids,2]=self.scene.env_origins[env_ids,2]+.02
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
        self.dock.reset(env_ids);self.previous_linear_speed[env_ids]=0.;self.last_belly_point[env_ids]=float("nan")
        self.previous_dock_potential[env_ids]=dock_potential(self)[env_ids]
        self._arrival_tick[env_ids]=0
        self.path=[]
        self._command()
        self.previous_distance=self.distance.clone()
        self.goal_marker.visualize(self.goal)

    def step(self,action):
        self.previous_distance=self.distance.clone()
        self.previous_dock_potential=dock_potential(self)
        self._command()
        result=super().step(action)
        self._command()
        # Native observations were computed before our destination command update.
        self.obs_buf=self.observation_manager.compute()
        result=(self.obs_buf,*result[1:])
        if self.cfg.evaluation:self.path.append(self.snapshot())
        if self.cfg.gui_training:
            self._camera()
        return result

    def snapshots(self,ids):
        if not len(ids):return []
        d=self.scene["robot"].data;g=d.projected_gravity_b.torch
        fields=dict(time_s=self.episode_length_buf*self.step_dt,position=d.root_link_pos_w.torch,goal=self.goal,
            distance=self.distance,speed=torch.linalg.vector_norm(d.root_lin_vel_w.torch[:,:2],dim=-1),
            roll_deg=torch.atan2(-g[:,1],-g[:,2])*180/math.pi,
            pitch_deg=torch.atan2(g[:,0],torch.linalg.vector_norm(g[:,1:],dim=-1))*180/math.pi,
            body_contact=mdp.illegal_contact(self,1.,self.base_sensor_cfg),unsafe_body_contact=self.dock.failed,
            cargo_relative=self.cargo_relative,arrived=self.arrival_steps>=50,cargo_lost=cargo_lost(self),
            phase=self.dock.phase,hold_s=self.dock.held_s,docking_verified=(self.dock.phase==4)&~self.dock.failed,
            touchdown_speed=self.dock.touchdown_speed)
        if self.dock_sample:
            for key in ("belly_force_n","min_hfe_abs","min_kfe_abs","feet_supported","linear_speed","angular_speed"):fields[key]=self.dock_sample[key]
            fields["belly_contact_position"]=self.dock_sample["point"]
        widths=[v.shape[1] if v.ndim==2 else 1 for v in fields.values()]
        rows=torch.cat([v.reshape(self.num_envs,-1).float() for v in fields.values()],-1)[ids].cpu().tolist()
        output=[]
        for index,row in zip(ids.tolist(),rows):
            sample={};offset=0
            for key,width in zip(fields,widths):
                value=row[offset:offset+width] if width>1 else row[offset];offset+=width
                if key in ("body_contact","unsafe_body_contact","arrived","cargo_lost","docking_verified"):value=bool(value)
                if key=="belly_contact_position" and not all(math.isfinite(v) for v in value):value=None
                sample[key]=value
            sample["dock_phase"]=("approach","brake","lower","hold","done")[int(sample.pop("phase"))]
            sample.update(env_index=index,docking_required=self.cfg.docking_required)
            output.append(sample)
        return output

    def snapshot(self,index=0):
        d=self.scene["robot"].data
        g=d.projected_gravity_b.torch[index].tolist()
        sample=dict(time_s=float(self.episode_length_buf[index])*self.step_dt,
            position=d.root_link_pos_w.torch[index].tolist(),goal=self.goal[index].tolist(),
            distance=float(self.distance[index]),speed=float(torch.linalg.vector_norm(d.root_lin_vel_w.torch[index,:2])),
            roll_deg=math.degrees(math.atan2(-g[1],-g[2])),
            pitch_deg=math.degrees(math.atan2(g[0],math.hypot(g[1],g[2]))),
            body_contact=bool(mdp.illegal_contact(self,1.,self.base_sensor_cfg)[index]),
            unsafe_body_contact=bool(self.termination_manager.get_term("base_contact")[index]),
            cargo_relative=self.cargo_relative[index].tolist(),arrived=bool(self.arrival_steps[index]>=50),
            cargo_lost=bool(cargo_lost(self)[index]))
        sample.update(docking_required=self.cfg.docking_required,dock_phase=("approach","brake","lower","hold","done")[int(self.dock.phase[index])],
            hold_s=float(self.dock.held_s[index]),docking_verified=bool((self.dock.phase[index]==4)&~self.dock.failed[index]),
            touchdown_speed=float(self.dock.touchdown_speed[index]))
        if self.dock_sample:
            sample.update({key:float(self.dock_sample[key][index]) for key in ("belly_force_n","min_hfe_abs","min_kfe_abs","feet_supported","linear_speed","angular_speed")})
            point=self.dock_sample["point"][index]
            sample["belly_contact_position"]=point.tolist() if bool(torch.isfinite(point).all()) else None
        sample["env_index"]=index
        return sample

    def _camera(self):
        if self.camera_mode=="free": return
        p=self.scene["robot"].data.root_link_pos_w.torch[0].tolist()
        if self.camera_mode=="follow": eye=(p[0]+2.,p[1]-2.5,p[2]+1.3); target=p
        elif self.camera_mode=="cargo": eye=(p[0]+.8,p[1]-.9,p[2]+.9);target=(p[0],p[1],p[2]+.34)
        else:
            goal=self.goal[0].tolist(); target=((p[0]+goal[0])/2,(p[1]+goal[1])/2,p[2])
            eye=(target[0]+2.5,target[1]-4.,target[2]+3.)
        self.sim.set_camera_view(eye=eye,target=target)

    def _ui(self, _imgui=None):
        from imgui_bundle import imgui
        if imgui.collapsing_header("LoadShift-Q Delivery",imgui.TreeNodeFlags_.default_open):
            imgui.text(f"Completed PPO updates: {self.completed_updates} | Stage {self.cfg.level+1} | Worlds {self.num_envs}")
            phase=("approach","brake","lower","hold","done")[int(self.dock.phase[0])]
            imgui.text(f"Destination: {self.distance[0]:.2f} m | {phase} | hold {float(self.dock.held_s[0]):.2f}s")
            imgui.text_wrapped("Walk to circle, stop, fold legs, gently touch belly to ground for 1s")
            imgui.text_wrapped("Green arrow: commanded velocity | Blue: actual velocity")
            imgui.text_wrapped("Cyan rims: clear collision walls | Orange: free cargo")
            for mode in ("overview","follow","cargo","free"):
                if imgui.button(mode): self.camera_mode=mode
                imgui.same_line()
            imgui.new_line()
            if imgui.button("Save and stop after current PPO update"):
                self.stop_requested=True
