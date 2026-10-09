"""Exercise the real destination command path, without a physics process."""
from types import SimpleNamespace as NS
import torch
from loadshift_q.isaac.delivery import DeliveryEnv


def test_deceleration_turn_first_and_lowering_position_feedback():
    n=3;cmd=NS(vel_command_b=torch.zeros(n,3));zero=torch.zeros(n)
    d=NS(root_link_pos_w=NS(torch=torch.tensor([[0.,0.,.537]]*n)),root_link_quat_w=NS(torch=torch.tensor([[1.,0.,0.,0.]]*n)),root_lin_vel_w=NS(torch=torch.zeros(n,3)))
    dock=NS(phase=torch.tensor([0,0,2]),update=lambda *_:torch.zeros(n,dtype=torch.bool))
    env=NS(goal=torch.tensor([[.076,0.,.02],[-2.,0.,.02],[.3,0.,.02]]),scene={'robot':NS(data=d)},cfg=NS(level=0,docking_required=True,mission_distance=2.),
           command_manager=NS(get_term=lambda _:cmd),episode_length_buf=torch.ones(n,dtype=torch.long),_arrival_tick=torch.zeros(n,dtype=torch.long),
           arrival_steps=torch.zeros(n,dtype=torch.long),dock=dock,step_dt=.02,previous_linear_speed=zero,
           approach=NS(update=lambda *_:None,verified=lambda *_:torch.zeros(n,dtype=torch.bool)),_measure_dock=lambda:{'linear_speed':zero})
    DeliveryEnv._command(env)
    assert abs(float(cmd.vel_command_b[0,0])-.20)<1e-6, 'keep walking up to the unchanged brake radius'
    assert cmd.vel_command_b[1,:2].norm()==0 and .6<float(cmd.vel_command_b[1,2])<=1.200001, 'behind goal: turn before walking'
    assert 0<float(cmd.vel_command_b[2,:2].norm())<=.040001 and cmd.vel_command_b[2,2]==0, 'lowering retains bounded position feedback'


def test_approach_command_does_not_stall_before_brake():
    from loadshift_q.mission_speed import goal_velocity, speed_for_level
    distance=torch.tensor([.049,.074,.076,.138,.155,.25,2.])
    local=torch.stack((distance,torch.zeros_like(distance)),dim=1)
    for level in range(9):
        command=goal_velocity(local,distance,level)
        assert command[0].norm()==0, 'stop at5cm, inside the unchanged7.5cm supported-stop radius'
        assert abs(float(command[1,0])-.04)<1e-6, 'inside brake has a distinct supported-stop command'
        assert torch.all(command[2:5,0]>=.20-1e-6), 'retain walking outside7.5cm'
        assert torch.all(command[:,0]<=speed_for_level(level)+1e-6)
        assert command[5,0]<command[6,0], 'retain deceleration from the full approach'


def test_joint_design_keeps_the_existing_near_command_contract():
    from loadshift_q.mission_speed import goal_velocity
    distance=torch.tensor([.075749464,.049])
    angle=torch.full_like(distance,1.97715)
    local=torch.stack((distance*angle.cos(),distance*angle.sin()),1)
    command=goal_velocity(local,distance,1)
    assert torch.allclose(command[0],torch.tensor([-.079052,.183714,.002996]),atol=2.e-5), 'learn the existing command instead of changing its meaning'
    assert command[1].norm()==0, 'unchanged5cm stop inside7.5cm brake'




def test_brake_margin_uses_shared_command_and_preserves_lowering_stop():
    n=2;cmd=NS(vel_command_b=torch.zeros(n,3));zero=torch.zeros(n)
    d=NS(root_link_pos_w=NS(torch=torch.zeros(n,3)),root_link_quat_w=NS(torch=torch.tensor([[1.,0.,0.,0.]]*n)),root_lin_vel_w=NS(torch=torch.zeros(n,3)))
    dock=NS(phase=torch.tensor([0,2]),update=lambda *_:torch.zeros(n,dtype=torch.bool))
    env=NS(goal=torch.tensor([[.074,0.,.02],[.06,0.,.02]]),scene={'robot':NS(data=d)},cfg=NS(level=0,docking_required=True,mission_distance=2.),
           command_manager=NS(get_term=lambda _:cmd),episode_length_buf=torch.ones(n,dtype=torch.long),_arrival_tick=torch.zeros(n,dtype=torch.long),
           arrival_steps=torch.zeros(n,dtype=torch.long),dock=dock,step_dt=.02,previous_linear_speed=zero,
           approach=NS(update=lambda *_:None,verified=lambda *_:torch.zeros(n,dtype=torch.bool)),_measure_dock=lambda:{'linear_speed':zero})
    DeliveryEnv._command(env)
    assert abs(float(cmd.vel_command_b[0,0])-.04)<1e-6, 'shared supported-stop command inside7.5cm'
    assert cmd.vel_command_b[1].norm()==0, 'lowering keeps the original7.5cm stop'


def test_braking_command_distinguishes_both_sides_without_relaxing_radii():
    import math
    from loadshift_q.mission_speed import goal_velocity,STOP_COMMAND_RADIUS
    from loadshift_q.docking import BRAKE_RADIUS,RADIUS
    distances=torch.tensor([.049,.05,.0749,.075,.0751,.12])
    for level in range(9):
        for angle in (0.,.85,-.85,math.pi,-math.pi):
            xy=torch.stack((distances*math.cos(angle),distances*math.sin(angle)),1)
            commands=goal_velocity(xy,distances,level)
            assert commands[0].norm()==0
            assert torch.allclose(commands[1:3,:2].norm(dim=-1),torch.full((2,),.04),atol=1e-6)
            assert torch.equal(commands[1:3,2],torch.zeros(2))
            assert torch.allclose(commands[3:,:2].norm(dim=-1),torch.full((3,),.20),atol=1e-6)
    assert STOP_COMMAND_RADIUS==.05 and BRAKE_RADIUS==.075 and RADIUS==.25


def test_near_practice_does_not_hide_full_mission_stagnation():
    from loadshift_q.training_gate import needs_correction
    full=[dict(mission_distance=2.,distance=1.9,arrived=False) for _ in range(10)]
    practice=[dict(mission_distance=.1,distance=.02,arrived=True) for _ in range(10)]
    assert needs_correction(full+practice)=='No meaningful goal progress in 8 of the last 10 full missions'
    assert needs_correction(practice) is None


def test_turn_error_rewards_rotation_without_changing_walk_or_lower_rewards():
    from loadshift_q.isaac.delivery import DeliveryCfg,turn_error
    command=torch.tensor([[0.,0.,-1.2],[0.,0.,-1.2],[.55,0.,.3],[0.,0.,-1.2],[0.,0.,0.]])
    angular=torch.tensor([[0.,0.,0.],[0.,0.,-1.2],[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]])
    env=NS(command_manager=NS(get_command=lambda _:command),dock=NS(phase=torch.tensor([0,0,0,2,0])),
           goal=torch.tensor([[0.,-2.,0.],[0.,-2.,0.],[2.,0.,0.],[0.,-2.,0.],[0.,0.,0.]]),distance=torch.full((5,),2.),
           scene={'robot':NS(data=NS(root_ang_vel_b=NS(torch=angular),root_link_pos_w=NS(torch=torch.zeros(5,3)),
               root_link_quat_w=NS(torch=torch.tensor([[1.,0.,0.,0.]]*5))))})
    assert torch.allclose(turn_error(env),torch.tensor([1.44,0.,0.,0.,0.]))
    cfg=DeliveryCfg();assert cfg.rewards.turn_error.func is turn_error and cfg.rewards.turn_error.weight==-4.
    assert torch.allclose(turn_error(env)*cfg.rewards.turn_error.weight,torch.tensor([-5.76,0.,0.,0.,0.]))


def test_safety_rollback_restores_pure_turn_cost_and_spares_translation_lower_hold():
    from isaaclab.utils import math as math_utils
    from loadshift_q.isaac.delivery import turn_error
    from loadshift_q.mission_speed import goal_velocity
    angle=torch.tensor([.599,.6,.601,.75,.885,.899,.9,.901,2.49,-2.49])
    n=len(angle);yaw=torch.full((n,),1.1);zero=torch.zeros(n)
    quaternion=math_utils.quat_from_euler_xyz(torch.full((n,),.35),torch.full((n,),-.2),yaw)
    data=NS(root_link_quat_w=NS(torch=quaternion),root_link_pos_w=NS(torch=torch.zeros(n,3)),root_ang_vel_b=NS(torch=torch.zeros(n,3)))
    for distance,phase in ((2.,0),(2.,1),(.3,0),(.2,0),(2.,2),(2.,3)):
        local=torch.stack((distance*angle.cos(),distance*angle.sin()),1)
        command=goal_velocity(local,torch.full((n,),distance),1)
        goal=torch.stack((distance*(angle+yaw).cos(),distance*(angle+yaw).sin(),torch.full((n,),3.)),1)
        env=NS(goal=goal,distance=torch.full((n,),distance),dock=NS(phase=torch.full((n,),phase)),scene={'robot':NS(data=data)},command_manager=NS(get_command=lambda _:command))
        actual=turn_error(env)
        if distance>.3 and phase<2:
            pure=command[:,:2].norm(dim=-1)<1.e-6
            expected=command[:,2].square()*pure*(command[:,2].abs()>.1)
            assert torch.equal(actual,expected)
            assert torch.equal(actual[~pure],zero[~pure]), 'rollback removes the newly added taper cost'
        else:assert torch.equal(actual,zero), 'near stop and learned lower/hold remain unchanged'


def test_orientation_cost_uses_existing_measured_gravity_in_all_phases():
    import math
    from isaaclab.envs import mdp
    from loadshift_q.isaac.delivery import DeliveryCfg
    from loadshift_q.docking import TILT_DEG
    angles=torch.tensor([0.,10.6119266505,47.6134376526])*math.pi/180
    gravity=torch.stack((angles.sin(),torch.zeros(3),-angles.cos()),dim=1)
    env=NS(scene={'robot':NS(data=NS(projected_gravity_b=NS(torch=gravity)))},dock=NS(phase=torch.tensor([0,2,0])))
    term=DeliveryCfg().rewards.flat_orientation_l2
    assert term.func is mdp.flat_orientation_l2 and term.weight==-20.
    assert torch.allclose(term.func(env),angles.sin().square())
    assert torch.allclose(term.func(env)*term.weight,-20.*angles.sin().square())
    assert TILT_DEG==12.5, 'only a measured criterion change (contract v7) moves the success posture'


def time_cost_env(phase,command,previous,distance):
    """Worlds on a line toward a goal at the origin: `distance` now, `previous` one 20 ms step ago."""
    n=len(phase)
    return NS(dock=NS(phase=torch.tensor(phase)),command_manager=NS(get_command=lambda _:torch.tensor(command,dtype=torch.float)),
              goal=torch.zeros(n,3),scene={'robot':NS(data=NS(root_link_pos_w=NS(torch=torch.tensor([[d,0.,.5] for d in distance]))))},
              previous_distance=torch.tensor(previous),step_dt=.02)


def test_approach_time_cost_preserves_lowering_and_hold_rewards():
    from loadshift_q.isaac.delivery import DeliveryCfg, approach_time_cost
    from loadshift_q.mission_speed import approach_deadline, speed_for_level
    env=time_cost_env([0,1,2,3,4],[[0.,0.,0.]]*5,[2.]*5,[2.]*5)  # still worlds: the old flat cost in every phase
    term=DeliveryCfg().rewards.approach_time
    assert term.func is approach_time_cost
    assert torch.equal(term.func(env)*term.weight,torch.tensor([-8.,-8.,0.,0.,0.]))
    assert approach_deadline(0)==8. and speed_for_level(0)==.55


def test_distant_turn_uses_the_same_yaw_at_every_level():
    # The 1030 stage-3 .6 cap was withdrawn: a rear goal must keep the 1.2 turn-in-place command that the gait executes.
    from loadshift_q.mission_speed import goal_velocity
    distance=torch.tensor([7.,7.,7.,.3,.075,.049])
    angle=torch.tensor([2.8,-2.8,.677,2.8,2.8,2.8])
    local=torch.stack((distance*angle.cos(),distance*angle.sin()),1)
    for level in range(9):
        command=goal_velocity(local,distance,level)
        assert torch.allclose(command[:3,2],torch.tensor([1.2,-1.2,1.0155]))
        assert command[:3,:2].norm()==0  # .677 rad: a pure turn since the F6 taper was removed (2026-10-09)
        assert torch.equal(command[3:,2],goal_velocity(local,distance,1)[3:,2])


def test_no_mixed_command_between_turning_and_walking():
    """The policy froze on the F6 mixed command (0.6-0.9 rad: translation plus yaw 0.9-1.2 rad/s). Every distant command is now
    either a full walk (bearing < 0.6 rad) or a pure turn that turn_error covers; the yaw formula is unchanged."""
    import math
    from loadshift_q.mission_speed import goal_velocity,speed_for_level,TURN_IN_PLACE_RAD
    from loadshift_q.docking import BRAKE_RADIUS
    angle=torch.linspace(-3.1,3.1,721)  # away from the +-pi atan2 sign flip
    for distance in (7.,2.,.31):
        d=torch.full_like(angle,distance);local=torch.stack((d*angle.cos(),d*angle.sin()),1)
        for level in range(9):
            command=goal_velocity(local,d,level);speed=command[:,:2].norm(dim=-1)
            walk=min(speed_for_level(level),max(.2,1.5*(distance-BRAKE_RADIUS)))
            turning=angle.abs()>=TURN_IN_PLACE_RAD
            assert torch.all(speed[turning]==0) and torch.allclose(speed[~turning],torch.full_like(speed[~turning],walk),atol=1e-5)
            yaw=(angle*1.5).clamp(-1.2,1.2)*min(1.,(distance-BRAKE_RADIUS)/.3)
            assert torch.allclose(command[:,2],yaw,atol=1e-6)
            assert torch.all(command[turning,2].abs()>.1)  # inside turn_error's pure-turn mask


def test_walking_at_the_commanded_speed_pays_no_approach_time():
    """2026-10-09: standing still and walking paid the same -8/s, so a 2 s horizon saw only +8 for walking against about -440 for a
    fall and the policy stood still in hard states. An approaching world now pays the share of its commanded walk it does not make."""
    from loadshift_q.isaac.delivery import approach_time_cost
    v=.4;step=v*.02
    env=time_cost_env([0,0,0,0,0,1,2],
        [[v,0.,.3],[v,0.,.3],[v,0.,.3],[v,0.,.3],[0.,0.,1.2],[.04,0.,0.],[0.,0.,0.]],
        [3.]*7,
        [3.-step,3.-step/2,3.,3.+step,3.,3.-step,3.-step])
    cost=approach_time_cost(env)
    # full progress, half progress, still, walking away, pure turn, brake phase, lowering
    assert torch.allclose(cost,torch.tensor([0.,.5,1.,1.,1.,1.,0.]),atol=1e-4)  # float32 positions
    fast=time_cost_env([0],[[v,0.,0.]],[3.],[3.-2*step])  # running past the command earns nothing extra
    assert torch.allclose(approach_time_cost(fast),torch.zeros(1),atol=1e-6)
