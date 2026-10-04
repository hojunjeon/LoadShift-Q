"""Query a known physical slope and map every practice goal to its own height."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch


def test_bridge_goal_heights_come_from_the_mesh_not_the_full_or_zero_goal():
    scripts=Path(__file__).resolve().parents[1]/"scripts"
    sys.path.insert(0,str(scripts))
    spec=importlib.util.spec_from_file_location("bridge_ground_workflow",scripts/"delivery_workflow.py")
    workflow=importlib.util.module_from_spec(spec);spec.loader.exec_module(workflow)
    distance=torch.tensor([0.,6.,.15,.3,.5])
    kind=torch.tensor([0,1,2,2,2]);index=torch.tensor([-1,-1,0,1,2])
    goal=torch.stack((.8+distance,torch.full_like(distance,.8),torch.zeros_like(distance)),1)
    env=NS(cfg=NS(goal_heading=0.,mission_distance=6.,bridge_practice=True),goal=goal,episode_distance=distance,
        episode_sample_kind=kind,episode_transition_index=index,device="cpu",_show_goal=lambda:None)
    env.transition_goal_offsets=torch.tensor([[[.15,0.]]*5,[[.3,0.]]*5,[[.5,0.]]*5])
    def cache(full,zero,transition=None):
        env.restart_ground=tuple(torch.as_tensor(v,dtype=torch.float32) for v in (full,zero))
        env.restart_transition_ground=None if transition is None else torch.as_tensor(transition,dtype=torch.float32)
    env.set_restart_ground=cache
    env.set_goal_ground_height=lambda ids,h:setattr(env,"measured_ground",h)
    owner=NS(env=env,restart_finished=True)
    vertices=np.array([[0.,0.,0.],[8.,0.,.8],[0.,8.,1.6],[8.,8.,2.4]],dtype=np.float32)
    faces=np.array([[0,1,2],[1,3,2]])
    workflow.EpisodeEnv.place_goals(owner,vertices,faces)
    expected=.1*goal[:,0]+.2*goal[:,1]
    assert torch.allclose(env.measured_ground,expected,atol=1.e-6)
    assert env.restart_transition_ground.shape==(3,5)
    assert torch.allclose(env.restart_transition_ground[:,0],torch.tensor([.255,.27,.29]),atol=1.e-6)
