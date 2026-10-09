"""Real reward/config path: idle behind a goal or in near practice must not earn the tracking/time subtotal."""
from types import SimpleNamespace as NS
import torch
from loadshift_q.isaac.delivery import DeliveryCfg


def test_idle_approach_tracking_subtotal_is_negative():
    cfg=DeliveryCfg();zero=torch.zeros(2,3)
    # Idle worlds 2 m from the goal: no progress since the last step (the approach time cost reads it since 2026-10-09).
    data=NS(root_lin_vel_b=NS(torch=zero),root_ang_vel_b=NS(torch=zero),root_link_pos_w=NS(torch=torch.tensor([[2.,0.,.5]]*2)))
    env=NS(scene={'robot':NS(data=data)},command_manager=NS(get_command=lambda _:torch.tensor([[0.,0.,1.2],[.04,0.,0.]])),dock=NS(phase=torch.tensor([0,1])),
           goal=torch.zeros(2,3),previous_distance=torch.full((2,),2.),step_dt=.02)
    subtotal=torch.zeros(2)
    for name in ('track_lin_vel_xy_exp','track_ang_vel_z_exp','approach_time'):
        term=getattr(cfg.rewards,name);subtotal+=term.weight*term.func(env,**term.params)
    assert (subtotal<0).all(), f'idle tracking/time reward remains positive: {subtotal.tolist()}'
