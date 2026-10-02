"""One bounded CPU check: independent resets, exact mission distance and rough landing alignment."""
import math
import runpy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import trimesh
from loadshift_q.goals import goal_offsets


def test_random_goals_and_rough_landing_alignment():
    torch.manual_seed(14)
    distance=torch.full((256,),2.)
    first=goal_offsets(distance);second=goal_offsets(distance)
    assert torch.allclose(first.norm(dim=1),distance,atol=1e-6)
    assert not torch.equal(first,second)
    assert (first[:,0]<0).any() and (first[:,0]>0).any() and (first[:,1]<0).any() and (first[:,1]>0).any()
    untouched=first.clone();ids=torch.tensor([3,70]);first[ids]=goal_offsets(distance[ids])
    assert torch.equal(first[0],untouched[0]) and not torch.equal(first[ids],untouched[ids])
    landing=runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/delivery_workflow.py"))["landing_terrain"]
    route=SimpleNamespace(function=lambda *_:([trimesh.creation.box((8.,8.,.02))],np.zeros(3)))
    for angle in (0.,math.pi/2,math.pi,-math.pi/2):
        meshes,_=landing(.1,SimpleNamespace(route_cfg=route,landing_distance=2.,landing_heading=angle))
        expected=goal_offsets(torch.tensor([2.]),angle)[0].numpy()
        assert np.allclose(meshes[-1].centroid[:2],expected,atol=1e-6)
        assert np.isclose(meshes[-1].vertices[:,2].max(),.01)  # flush with the route's top (box .02 thick around z=0), no extra step
