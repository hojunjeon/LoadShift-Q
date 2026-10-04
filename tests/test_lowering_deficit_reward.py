"""CPU reward check for the measured weakest-leg/posture failure in model4500."""
from types import SimpleNamespace as NS
import torch
from loadshift_q.isaac.delivery import docking_progress


def test_invalid_settled_lowering_costs_more_without_changing_approach_or_valid_hold(monkeypatch):
    monkeypatch.setattr('loadshift_q.isaac.delivery.dock_potential',lambda env:torch.zeros(4))
    env=NS(dock=NS(phase=torch.tensor([2,2,0,3]),failed=torch.zeros(4,dtype=torch.bool)),
           previous_dock_potential=torch.zeros(4),step_dt=.02,
           dock_sample=dict(min_hfe_abs=torch.tensor([.598269,.85,.598269,.85]),
                            min_kfe_abs=torch.tensor([1.525077,1.7,1.525077,1.7]),
                            tilt=torch.tensor([11.119,10.,11.119,10.])))
    reward=docking_progress(env)
    expected=-.25-(1.-.598269/.85)-(1.-1.525077/1.7)-(11.119/10.-1.)
    assert torch.allclose(reward,torch.tensor([expected,-.25,0.,1.75]),atol=1.e-6)
