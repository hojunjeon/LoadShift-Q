from types import SimpleNamespace as NS
import pytest
import torch
from loadshift_q.isaac.delivery import DeliveryCfg,goal_progress
from loadshift_q.mission_speed import speed_for_level


def test_real_approach_progress_pays_more_without_rewarding_belly_crawling():
    cfg=DeliveryCfg();assert cfg.rewards.goal_progress.func is goal_progress and cfg.rewards.goal_progress.weight==10.
    env=NS(goal=torch.zeros(4,3),scene={'robot':NS(data=NS(root_link_pos_w=NS(torch=torch.tensor([[1.,0.,0.]]*4))))},cfg=NS(level=0),
           distance=torch.ones(4),previous_distance=torch.tensor([1.01,1.,.99,1.01]),step_dt=.02,dock=NS(phase=torch.tensor([0,0,0,2])))
    actual=goal_progress(env)*cfg.rewards.goal_progress.weight
    assert torch.allclose(actual,torch.tensor([5.,0.,-5.,0.]),atol=1.e-4)


def progress_env(progress,phase,level,dt=.02):
    """Worlds 1 m from the goal whose distance shrank by progress*dt in the last step."""
    progress,count=torch.tensor(progress),len(progress)
    return NS(goal=torch.zeros(count,3),scene={'robot':NS(data=NS(root_link_pos_w=NS(torch=torch.tensor([[1.,0.,0.]]*count))))},cfg=NS(level=level),
        distance=torch.ones(count),previous_distance=1.+progress*dt,step_dt=dt,dock=NS(phase=torch.tensor(phase)))


@pytest.mark.parametrize("level",[0,3,8])
def test_progress_is_credited_only_up_to_the_commanded_speed_of_the_stage(level):
    # 2026-10-09: the policy ran 2-3x the command and 56 % of goal_progress paid for the excess. Below the cap, at it, above it, standing, moving away.
    cap=speed_for_level(level);speeds=[.5*cap,cap,1.03,2.*cap,0.,-.5,-2.]
    paid=goal_progress(progress_env(speeds,[0]*len(speeds),level))
    assert torch.allclose(paid,torch.tensor([.5*cap,cap,cap,cap,0.,-.5,-2.]),atol=1.e-4)  # moving away keeps its full charge, however fast
    assert abs(speed_for_level(3)-.4435)<1.e-3  # stage 4, the case that was measured


def test_the_cap_follows_the_env_level_and_the_phase_gate_is_unchanged():
    fast=[1.]*5;phases=[0,1,2,3,4]
    assert torch.allclose(goal_progress(progress_env(fast,phases,3)),torch.tensor([speed_for_level(3)]*2+[0.]*3),atol=1.e-6)  # approach and brake count, lowering never
    assert goal_progress(progress_env([1.],[0],0))[0]>goal_progress(progress_env([1.],[0],3))[0]  # a later stage commands a slower walk
    cfg=DeliveryCfg()
    assert cfg.rewards.goal_progress.func is goal_progress and cfg.rewards.goal_progress.weight==10.  # weight, term and every other reward are untouched
    assert (cfg.rewards.approach_time.weight,cfg.rewards.arrived.weight,cfg.rewards.delivery_failure.weight)==(-8.,200.,-200.)
