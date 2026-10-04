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
                            tilt=torch.tensor([11.119,10.,11.119,10.]),
                            belly_clearance_m=torch.tensor([.08,.09,.20,.07])))
    reward=docking_progress(env)
    expected=-.25-(1.-.598269/.85)-(1.-1.525077/1.7)-(11.119/10.-1.)
    assert torch.allclose(reward,torch.tensor([expected,-.25,0.,1.75]),atol=1.e-6)


def test_a_dock_that_settles_above_the_band_is_charged_until_it_lowers(monkeypatch):
    """Stage 2, 4000: stage-1 docks stalled at 10.5 and 14.4 cm on a fold that clears both fold minimums."""
    monkeypatch.setattr('loadshift_q.isaac.delivery.dock_potential',lambda env:torch.zeros(6))
    clearance=torch.tensor([.08,.09,.105,.144,.30,float('nan')])
    env=NS(dock=NS(phase=torch.tensor([3,2,2,2,2,2]),failed=torch.zeros(6,dtype=torch.bool)),
           previous_dock_potential=torch.zeros(6),step_dt=.02,
           dock_sample=dict(min_hfe_abs=torch.full((6,),1.03),min_kfe_abs=torch.full((6,),1.96),tilt=torch.full((6,),2.),
                            belly_clearance_m=clearance))
    reward=docking_progress(env)
    assert torch.allclose(reward,torch.tensor([1.75,-.25,-.25-.5,-1.25,-1.25,-1.25]),atol=1.e-5)  # 8 cm hold free, 10.5 cm half, >= 12 cm full

