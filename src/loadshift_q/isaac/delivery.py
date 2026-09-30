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
from loadshift_q.docking import DockingState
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
    phase=getattr(getattr(env,"dock",None),"phase","approach")
    return torch.full((env.num_envs,1),float(phase in ("lower","hold","done")),device=env.device)

def unsafe_contact(env):
    env._command()
    if not env.cfg.docking_required:
        return mdp.illegal_contact(env,1.,env.base_sensor_cfg)
    return torch.full((env.num_envs,),env.dock.failed,device=env.device,dtype=torch.bool)

def docking_progress(env):
    if not env.cfg.docking_required or env.dock.phase not in ("lower","hold","done"):
        return torch.zeros(env.num_envs,device=env.device)
    data=env.scene["robot"].data
    # Reward folded legs; PPO still generates every joint action.
    target=data.default_joint_pos.torch[:,env.fold_ids]*3.6
    error=(data.joint_pos.torch[:,env.fold_ids]-target).square().mean(-1)
    return torch.exp(-2.*error)*(not env.dock.failed)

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
        self.dock=DockingState()
        self.previous_linear_speed=0.
        self.dock_sample=None
        self.last_belly_point=None
        self.base_sensor_cfg=SceneEntityCfg("contact_forces",body_names="base")
        self.base_sensor_cfg.resolve(self.scene)
        self.fold_ids=self.scene["robot"].find_joints(".*(HFE|KFE)")[0]
        self.hfe_ids=self.scene["robot"].find_joints(".*HFE")[0]
        self.kfe_ids=self.scene["robot"].find_joints(".*KFE")[0]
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
            if bool((self.episode_length_buf!=self._arrival_tick).any()):
                self.dock_sample=self._measure_dock()
                done=self.dock.update(self.dock_sample,self.step_dt)
                self.arrival_steps[:]=50 if done else 0
                self.previous_linear_speed=self.dock_sample["linear_speed"]
            if self.dock.phase in ("lower","hold","done"):cmd.vel_command_b[:]=0.
        else:
            next_count=torch.where((self.distance<.25)&(speed<.05),self.arrival_steps+1,0)
            self.arrival_steps=torch.where(self.episode_length_buf!=self._arrival_tick,next_count,self.arrival_steps)
        self._arrival_tick=self.episode_length_buf.clone()

    def _measure_dock(self):
        d=self.scene["robot"].data
        g=d.projected_gravity_b.torch[0].tolist()
        sensor=self.scene["belly_contact"].data
        forces=sensor.normal_force_matrix_w.torch[0,0]
        magnitudes=torch.linalg.vector_norm(forces,dim=-1)
        index=int(magnitudes.argmax())
        point=sensor.contact_pos_w.torch[0,0,index]
        if bool(torch.isfinite(point).all()) and float(magnitudes.sum())>1.:
            self.last_belly_point=point.tolist()
        recent=bool((torch.linalg.vector_norm(sensor.normal_force_matrix_w_history.torch[0],dim=-1)>1.).any())
        if not recent:self.last_belly_point=None
        return dict(distance=float(self.distance[0]),goal=self.goal[0].tolist(),
            speed=float(torch.linalg.vector_norm(d.root_lin_vel_w.torch[0,:2])),
            linear_speed=float(torch.linalg.vector_norm(d.root_lin_vel_w.torch[0])),
            previous_linear_speed=self.previous_linear_speed,
            angular_speed=float(torch.linalg.vector_norm(d.root_ang_vel_w.torch[0])),
            roll_deg=math.degrees(math.atan2(-g[1],-g[2])),
            pitch_deg=math.degrees(math.atan2(g[0],math.hypot(g[1],g[2]))),
            body_contact=bool(mdp.illegal_contact(self,1.,self.base_sensor_cfg)[0]),
            belly_force_n=float(magnitudes.sum()),
            belly_contact_position=point.tolist() if bool(torch.isfinite(point).all()) else None,
            belly_contact_recent=recent,recent_belly_contact_position=self.last_belly_point,
            feet_supported=int((torch.linalg.vector_norm(self.scene["contact_forces"].data.net_normal_forces_w.torch[0,self.foot_sensor_ids],dim=-1)>1.).sum()),
            min_hfe_abs=float(d.joint_pos.torch[0,self.hfe_ids].abs().min()),
            min_kfe_abs=float(d.joint_pos.torch[0,self.kfe_ids].abs().min()),cargo_lost=bool(cargo_lost(self)[0]))

    def _reset_idx(self,env_ids):
        # Capture terminal evidence BEFORE the native reset overwrites robot/cargo state.
        if hasattr(self,"goal"):
            self.last_episode=self.snapshot()
            if self.cfg.evaluation and bool((self.episode_length_buf[env_ids]>0).any()):
                return
        super()._reset_idx(env_ids)
        if not hasattr(self,"goal"):
            return
        data=self.scene["robot"].data
        self.goal[env_ids]=data.root_link_pos_w.torch[env_ids].clone()
        self.goal[env_ids,0]+=self.cfg.mission_distance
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
        self.dock=DockingState();self.previous_linear_speed=0.;self.dock_sample=None;self.last_belly_point=None
        self._arrival_tick[env_ids]=0
        self.path=[]
        self._command()
        self.previous_distance=self.distance.clone()
        self.goal_marker.visualize(self.goal)

    def step(self,action):
        self.previous_distance=self.distance.clone()
        self._command()
        result=super().step(action)
        self._command()
        # Native observations were computed before our destination command update.
        self.obs_buf=self.observation_manager.compute()
        result=(self.obs_buf,*result[1:])
        self.path.append(self.snapshot())
        if self.cfg.gui_training:
            self._camera()
        return result

    def snapshot(self):
        d=self.scene["robot"].data
        g=d.projected_gravity_b.torch[0].tolist()
        sample=dict(time_s=float(self.episode_length_buf[0])*self.step_dt,
            position=d.root_link_pos_w.torch[0].tolist(),goal=self.goal[0].tolist(),
            distance=float(self.distance[0]),speed=float(torch.linalg.vector_norm(d.root_lin_vel_w.torch[0,:2])),
            roll_deg=math.degrees(math.atan2(-g[1],-g[2])),
            pitch_deg=math.degrees(math.atan2(g[0],math.hypot(g[1],g[2]))),
            body_contact=bool(mdp.illegal_contact(self,1.,self.base_sensor_cfg)[0]),
            unsafe_body_contact=bool(self.termination_manager.get_term("base_contact")[0]),
            cargo_relative=self.cargo_relative[0].tolist(),arrived=bool(self.arrival_steps[0]>=50),
            cargo_lost=bool(cargo_lost(self)[0]))
        sample.update(docking_required=self.cfg.docking_required,dock_phase=self.dock.phase,
            hold_s=self.dock.held_s,docking_verified=self.dock.phase=="done" and not self.dock.failed,
            touchdown_speed=self.dock.touchdown_speed)
        if self.dock_sample:
            sample.update({key:self.dock_sample[key] for key in ("belly_force_n","belly_contact_position","min_hfe_abs","min_kfe_abs","feet_supported","linear_speed","angular_speed")})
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
            imgui.text(f"Completed PPO updates: {self.completed_updates} | Stage {self.cfg.level+1}")
            imgui.text(f"Destination: {self.distance[0]:.2f} m | {self.dock.phase} | hold {self.dock.held_s:.2f}s")
            imgui.text_wrapped("Walk to circle, stop, fold legs, gently touch belly to ground for 1s")
            imgui.text_wrapped("Green arrow: commanded velocity | Blue: actual velocity")
            imgui.text_wrapped("Cyan rims: clear collision walls | Orange: free cargo")
            for mode in ("overview","follow","cargo","free"):
                if imgui.button(mode): self.camera_mode=mode
                imgui.same_line()
            imgui.new_line()
            if imgui.button("Save and stop after current PPO update"):
                self.stop_requested=True
