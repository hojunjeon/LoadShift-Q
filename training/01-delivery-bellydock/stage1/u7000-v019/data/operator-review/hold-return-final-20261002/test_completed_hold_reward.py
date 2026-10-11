"""Completed valid holds keep their existing reward without relaxing arrival or posture."""
from types import SimpleNamespace as NS
import pytest
import torch
from loadshift_q.isaac.delivery import DeliveryCfg, dock_potential, docking_progress
from loadshift_q.docking import BatchedDockingState
from loadshift_q.mission_speed import ApproachClock


def _env(phases, **changes):
    n = len(phases)
    dock = BatchedDockingState(n, 'cpu'); dock.phase = torch.tensor(phases)
    s = dict(distance=torch.full((n,), .03), speed=torch.zeros(n), linear_speed=torch.zeros(n),
             previous_linear_speed=torch.zeros(n), angular_speed=torch.zeros(n), tilt=torch.zeros(n),
             feet_supported=torch.full((n,), 4), belly_force_n=torch.zeros(n),
             body_contact=torch.zeros(n,dtype=torch.bool), min_hfe_abs=torch.ones(n),
             min_kfe_abs=torch.full((n,),2.), cargo_lost=torch.zeros(n,dtype=torch.bool),
             goal=torch.zeros(n,3), point=torch.full((n,3),float('nan')),
             recent_point=torch.full((n,3),float('nan')), recent=torch.zeros(n,dtype=torch.bool),
             belly_clearance_m=torch.full((n,),.08), belly_bottom_position=torch.tensor([[.03,0.,.08]]*n))
    for key, value in changes.items():
        s[key] = torch.full_like(s[key],value) if isinstance(value,(int,float,bool)) else value
    data=NS(default_joint_pos=NS(torch=torch.tensor([[1./3.6,2./3.6]]*n)),
            joint_pos=NS(torch=torch.tensor([[1.,2.]]*n)), root_link_pos_w=NS(torch=torch.tensor([[.03,0.,.195]]*n)))
    env=NS(scene={'robot':NS(data=data)}, fold_ids=[0,1], goal_ground=torch.zeros(n),dock=dock,dock_sample=s,step_dt=.02)
    env.previous_dock_potential=dock_potential(env).clone()
    return env


@pytest.mark.parametrize('stop_time,on_time',[(7.5,True),(8.,True),(8.00001,False),(11.5,False)])
def test_stationary_completed_hold_has_no_reward_cliff_or_late_success(stop_time,on_time):
    env=_env([0,1,2,3,4]);cfg=DeliveryCfg();clock=ApproachClock(5,'cpu');clock.time_s[:]=stop_time
    assert cfg.rewards.docking_progress.weight==8.
    assert torch.equal(docking_progress(env)*cfg.rewards.docking_progress.weight,torch.tensor([0.,0.,-2.,14.,14.]))
    assert ((env.dock.phase==4)&~env.dock.failed&clock.verified(0)).tolist()==[False,False,False,False,on_time]


def test_actual_one_second_hold_transition_keeps_reward_and_late_episode_running():
    env=_env([2,2]);clock=ApproachClock(2,'cpu');clock.time_s[:]=torch.tensor([7.5,11.5])
    for i in range(450):
        done=env.dock.update(env.dock_sample,.02,torch.ones(2,dtype=torch.bool))
        assert torch.equal(docking_progress(env),torch.full((2,),1.75))
        if i<49:assert not bool(done.any())
        else:assert (done&clock.verified(0)).tolist()==[True,False]


@pytest.mark.parametrize('changes',[
    {'distance':.25},{'speed':.05},{'linear_speed':.05},{'angular_speed':.2},
    {'tilt':10.001},{'feet_supported':2},{'min_hfe_abs':.8499},{'min_kfe_abs':1.6999},
    {'belly_clearance_m':.1001},{'belly_clearance_m':-.0051},{'belly_clearance_m':float('nan')},
    {'belly_bottom_position':torch.tensor([[.25,0.,.08]])},
    {'belly_bottom_position':torch.tensor([[float('nan'),0.,.08]])},
    {'cargo_lost':True},{'body_contact':True},{'belly_force_n':1801.},{'tilt':45.001}])
def test_bad_completed_pose_cannot_keep_completion_bonus(changes):
    env=_env([4],**changes);env.dock.held_s[:]=1.
    for _ in range(60):
        done=env.dock.update(env.dock_sample,.02,torch.ones(1,dtype=torch.bool))
        assert not bool(done[0]) and env.dock.phase.item()==2
        assert docking_progress(env).item()<=-.25 or bool(env.dock.failed[0])


def test_reward_does_not_advance_hold_or_mutate_the_state():
    env=_env([2,3,4]);before={k:v.clone() for k,v in vars(env.dock).items()}
    for _ in range(5):docking_progress(env)
    for k,v in before.items():assert torch.equal(v,getattr(env.dock,k))
    env.dock.failed[:]=True
    assert torch.equal(docking_progress(env),torch.zeros(3))
