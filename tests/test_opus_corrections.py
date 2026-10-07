"""Failure elimination without suppressing valid walking or learned docking."""
import math
from types import SimpleNamespace as NS
import torch
from loadshift_q.mission_speed import goal_velocity,speed_for_level
from loadshift_q.isaac.delivery import approach_crouch


def test_turn_transition_is_continuous_and_rear_goals_still_turn():
    angles=torch.tensor([.599,.6,.601,.899,.9,.901,math.pi]);distance=torch.full_like(angles,2.)
    xy=distance[:,None]*torch.stack((angles.cos(),angles.sin()),1)
    for level in range(9):
        commands=goal_velocity(xy,distance,level);speed=commands[:,:2].norm(dim=1)
        assert abs(float(speed[0]-speed[2]))<.005
        assert speed[3]<.005 and speed[4:].max()<1e-6
        assert speed.max()<=speed_for_level(level)+1e-6
        assert abs(float(commands[-1,2].abs())-(.6 if level>=2 else 1.2))<1.e-6


def test_remote_crouch_cost_preserves_near_goal_and_all_lower_hold_phases():
    env=NS(num_envs=6,device='cpu',dock=NS(phase=torch.tensor([0,0,0,2,3,0])),
        distance=torch.tensor([5.,5.,.2,5.,5.,0.]),
        dock_sample=dict(min_hfe_abs=torch.tensor([.4,.9,.9,.9,.9,.9]),min_kfe_abs=torch.tensor([.7,1.4,1.4,1.4,1.4,1.4])))
    cost=approach_crouch(env)
    assert cost[1]>1. and torch.equal(cost[[0,2,3,4,5]],torch.zeros(5))
