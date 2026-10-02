from types import SimpleNamespace as NS
import torch
from loadshift_q.isaac.delivery import DeliveryCfg,goal_progress


def test_real_approach_progress_pays_more_without_rewarding_belly_crawling():
    cfg=DeliveryCfg();assert cfg.rewards.goal_progress.func is goal_progress and cfg.rewards.goal_progress.weight==10.
    env=NS(goal=torch.zeros(4,3),scene={'robot':NS(data=NS(root_link_pos_w=NS(torch=torch.tensor([[1.,0.,0.]]*4))))},
           distance=torch.ones(4),previous_distance=torch.tensor([1.01,1.,.99,1.01]),step_dt=.02,dock=NS(phase=torch.tensor([0,0,0,2])))
    actual=goal_progress(env)*cfg.rewards.goal_progress.weight
    assert torch.allclose(actual,torch.tensor([5.,0.,-5.,0.]),atol=1.e-4)
