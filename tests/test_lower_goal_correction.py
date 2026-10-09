"""Production lower-position feedback regression on CPU tensor mocks.

This file has no machine paths, snapshot dependencies, environment changes,
simulator construction, or GPU tensors. The installed project/IsaacLab runtime
provides the real command function and observation manager.
"""
import math
from types import SimpleNamespace as NS

import pytest
import torch
from isaaclab.managers import ObservationManager
from isaaclab.utils import math as math_utils
from loadshift_q.docking import BRAKE_RADIUS
from loadshift_q.isaac.delivery import DeliveryCfg, DeliveryEnv
from loadshift_q.mission_speed import goal_velocity


DISTANCES = [0., .049, .050, .051, .074, .075, .076, .299, .300, .301, 2.]
BEARINGS = [-math.pi, -math.pi/2, -.601, -.600, -.599, 0., .599, .600, .601, math.pi/2, math.pi]


def _quaternion_xyzw(roll, pitch, yaw, count, dtype):
    """Independent XYZW quaternion for Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll/2), math.sin(roll/2)
    cp, sp = math.cos(pitch/2), math.sin(pitch/2)
    cy, sy = math.cos(yaw/2), math.sin(yaw/2)
    return torch.tensor([sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
        cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy],dtype=dtype).expand(count,4).clone()


def _env(distance, bearing, *, phase=2, level=0, yaw=0., roll=0., pitch=0., dtype=torch.float64):
    distance = torch.as_tensor(distance,dtype=dtype).reshape(-1)
    bearing = torch.as_tensor(bearing,dtype=dtype).reshape(-1)
    assert distance.shape == bearing.shape
    count = distance.numel()
    world_heading = bearing+yaw
    goal = torch.stack((distance*world_heading.cos(),distance*world_heading.sin(),
        torch.full_like(distance,.02)),-1)
    position = torch.zeros(count,3,dtype=dtype)
    position[:,2] = .537
    names = [f"{leg}_{joint}" for leg in ("LF","LH","RF","RH") for joint in ("HAA","HFE","KFE")]
    default = torch.full((count,12),.3,dtype=dtype)
    proxy = lambda tensor:NS(torch=tensor)
    data = NS(root_link_pos_w=proxy(position),
        root_link_quat_w=proxy(_quaternion_xyzw(roll,pitch,yaw,count,dtype)),
        root_lin_vel_w=proxy(torch.zeros(count,3,dtype=dtype)),
        root_lin_vel_b=proxy(torch.tensor([[.1,.2,.3]]*count,dtype=dtype)),
        root_ang_vel_b=proxy(torch.tensor([[.4,.5,.6]]*count,dtype=dtype)),
        projected_gravity_b=proxy(torch.tensor([[.11,.12,-.99]]*count,dtype=dtype)),
        joint_pos=proxy(default+torch.arange(12,dtype=dtype).expand(count,12)/10),
        default_joint_pos=proxy(default),joint_vel=proxy(torch.zeros_like(default)),
        default_joint_vel=proxy(torch.zeros_like(default)))
    robot = NS(data=data,joint_names=names,num_joints=12)
    robot.find_joints = lambda requested,preserve_order=False:([names.index(name) for name in requested],list(requested))
    command = NS(vel_command_b=torch.zeros(count,3,dtype=dtype))
    dock = NS(phase=torch.full((count,),phase,dtype=torch.long),
        update=lambda *_:torch.zeros(count,dtype=torch.bool))
    env = NS(cfg=NS(level=level,docking_required=True,mission_distance=8.),scene={"robot":robot},num_envs=count,device="cpu",
        sim=NS(is_playing=lambda:True),goal=goal,dock=dock,
        command_manager=NS(get_term=lambda _:command,get_command=lambda _:command.vel_command_b),
        action_manager=NS(action=torch.zeros(count,12,dtype=dtype)),
        distance=torch.zeros_like(distance),episode_length_buf=torch.ones(count,dtype=torch.long),
        _arrival_tick=torch.zeros(count,dtype=torch.long),arrival_steps=torch.zeros(count,dtype=torch.long),
        step_dt=.02,previous_linear_speed=torch.zeros_like(distance),
        approach=NS(update=lambda *_:None,verified=lambda *_:torch.zeros(count,dtype=torch.bool)),
        _measure_dock=lambda:{"linear_speed":torch.zeros_like(distance)})
    return env,command


def _geometry(env):
    """Derive expected yaw-body goal from the actual input pose, without vendor rotation helpers."""
    data = env.scene["robot"].data
    x,y,z,w = data.root_link_quat_w.torch.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    delta = env.goal-data.root_link_pos_w.torch
    planar = delta[:,:2]
    local = torch.stack((planar[:,0]*yaw.cos()+planar[:,1]*yaw.sin(),
        -planar[:,0]*yaw.sin()+planar[:,1]*yaw.cos()),-1)
    return local,torch.linalg.vector_norm(planar,dim=-1)


def _run(distance,bearing,**kwargs):
    env,command = _env(distance,bearing,**kwargs)
    DeliveryEnv._command(env)
    return env,command.vel_command_b.clone()


def _grid():
    return [d for d in DISTANCES for _ in BEARINGS],BEARINGS*len(DISTANCES)


@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("level",range(9))
@pytest.mark.parametrize("phase",[0,1])
def test_approach_and_brake_preserve_existing_goal_velocity(dtype,level,phase):
    distance,bearing = _grid()
    env,command = _env(distance,bearing,phase=phase,level=level,dtype=dtype,yaw=math.pi/2,roll=.4,pitch=-.3)
    data = env.scene["robot"].data
    delta = env.goal-data.root_link_pos_w.torch
    local = math_utils.quat_apply_inverse(math_utils.yaw_quat(data.root_link_quat_w.torch),delta)
    expected = goal_velocity(local[:,:2],torch.linalg.vector_norm(delta[:,:2],dim=-1),level)
    DeliveryEnv._command(env)
    assert torch.equal(command.vel_command_b,expected)


@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("level",range(9))
@pytest.mark.parametrize("phase",[2,3,4])
def test_lower_hold_done_retain_goal_direction_deadband_speed_cap_and_zero_yaw(dtype,level,phase):
    distance,bearing = _grid()
    env,actual = _run(distance,bearing,phase=phase,level=level,dtype=dtype)
    local,distance = _geometry(env)
    assert BRAKE_RADIUS == .075
    inside = distance < .075
    outside = ~inside
    assert torch.isfinite(actual).all()
    assert torch.equal(actual[:,2],torch.zeros_like(actual[:,2]))
    assert torch.equal(actual[inside],torch.zeros_like(actual[inside]))
    norm = torch.linalg.vector_norm(actual[:,:2],dim=-1)
    assert torch.all(norm <= .04+1.e-8)
    assert torch.all(norm[outside] > 0.)
    expected_direction = local[outside]/torch.linalg.vector_norm(local[outside],dim=-1)[:,None]
    assert torch.allclose(actual[outside,:2],.04*expected_direction,atol=1.e-8,rtol=0.)


@pytest.mark.parametrize("phase",[2,3,4])
def test_correction_axis_signs_and_left_right_symmetry(phase):
    _,actual = _run([.301]*4+[0.],[0.,math.pi/2,-math.pi/2,math.pi,0.],phase=phase)
    expected = torch.tensor([[.04,0.,0.],[0.,.04,0.],[0.,-.04,0.],[-.04,0.,0.],[0.,0.,0.]],dtype=actual.dtype)
    assert torch.allclose(actual,expected,atol=1.e-14,rtol=0.)
    _,pair = _run([.301,.301],[.601,-.601],phase=phase)
    assert torch.allclose(pair[0],pair[1]*torch.tensor([1.,-1.,1.],dtype=pair.dtype),atol=1.e-14,rtol=0.)


@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("yaw",[0.,math.pi/2,-math.pi/2,math.pi])
def test_yaw_rotation_and_body_tilt_preserve_relative_goal_correction(dtype,yaw):
    distances,bearings = [.301,.301,.301],[.601,-.601,math.pi]
    _,reference = _run(distances,bearings,dtype=dtype)
    env,rotated = _run(distances,bearings,dtype=dtype,yaw=yaw,roll=.4,pitch=-.3)
    local,distance = _geometry(env)
    geometric_expected = .04*local/torch.linalg.vector_norm(local,dim=-1)[:,None]
    assert torch.allclose(rotated[:,:2],geometric_expected,atol=2.e-8,rtol=0.)
    assert torch.allclose(rotated,reference,atol=2.e-8,rtol=0.)


def test_actual_49_policy_observations_distinguish_far_lower_goal_from_on_target():
    env,command = _env([.301,.049],[.601,0.])
    env.cfg = DeliveryCfg(perception=False)  # the legacy layout: exactly 49 inputs (tests/test_perception_observations.py covers the 300)
    DeliveryEnv._command(env)
    manager = ObservationManager(env.cfg.observations,env)
    policy = manager.compute()["policy"]
    assert policy.shape == (2,49)
    assert torch.equal(policy[:,9:12],command.vel_command_b)
    assert torch.linalg.vector_norm(policy[0,9:11]) > 0.
    assert torch.equal(policy[1,9:12],torch.zeros(3,dtype=policy.dtype))
    assert torch.equal(policy[0,:9],policy[1,:9])
    assert torch.equal(policy[0,12:],policy[1,12:])
    assert torch.equal(policy[:,48],torch.ones(2,dtype=policy.dtype))
    assert (policy[0]-policy[1]).abs().max() > 0.


def test_command_preserves_input_goal_pose_and_sensor_tensors():
    env,_ = _env([.301,.049],[.601,0.],yaw=math.pi/2,roll=.4,pitch=-.3)
    data = env.scene["robot"].data
    original = [env.goal,data.root_link_pos_w.torch,data.root_link_quat_w.torch,data.root_lin_vel_w.torch,
        data.joint_pos.torch,data.joint_vel.torch,data.projected_gravity_b.torch,env.action_manager.action]
    snapshots = [tensor.clone() for tensor in original]
    DeliveryEnv._command(env)
    assert all(torch.equal(tensor,snapshot) for tensor,snapshot in zip(original,snapshots))
