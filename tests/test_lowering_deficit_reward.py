"""CPU reward check for the measured weakest-leg/posture failure in model4500."""
from types import SimpleNamespace as NS
import torch
from loadshift_q.isaac.delivery import docking_progress


def stationary_feet(env):
    count=len(env.dock.phase)
    env.scene={'robot':NS(data=NS(body_link_lin_vel_w=NS(torch=torch.zeros(count,4,3)))),
               'contact_forces':NS(data=NS(net_normal_forces_w=NS(torch=torch.zeros(count,4,3))))}
    env.foot_body_ids=env.foot_sensor_ids=[0,1,2,3]


def test_invalid_settled_lowering_costs_more_without_changing_approach_or_valid_hold(monkeypatch):
    monkeypatch.setattr('loadshift_q.isaac.delivery.dock_potential',lambda env:torch.zeros(4))
    env=NS(dock=NS(phase=torch.tensor([2,2,0,3]),failed=torch.zeros(4,dtype=torch.bool)),
           previous_dock_potential=torch.zeros(4),step_dt=.02,
           dock_sample=dict(min_hfe_abs=torch.tensor([.598269,.85,.598269,.85]),
                            min_kfe_abs=torch.tensor([1.525077,1.7,1.525077,1.7]),
                            tilt=torch.tensor([11.119,10.,11.119,10.]),
                            linear_speed=torch.zeros(4),feet_supported=torch.full((4,),4.)))
    stationary_feet(env)
    reward=docking_progress(env)
    expected=-.25-(1.-.598269/.85)-(1.-1.525077/1.7)-(11.119/10.-1.)
    assert torch.allclose(reward,torch.tensor([expected,-.25,0.,1.75]),atol=1.e-6)


def test_unsupported_fast_descent_cost_is_bounded_and_only_in_lower(monkeypatch):
    monkeypatch.setattr('loadshift_q.isaac.delivery.dock_potential',lambda env:torch.zeros(7))
    env=NS(dock=NS(phase=torch.tensor([0,1,2,2,2,3,2]),
                   failed=torch.tensor([False,False,False,False,False,False,True])),
           previous_dock_potential=torch.zeros(7),step_dt=.02,
           dock_sample=dict(min_hfe_abs=torch.full((7,),.85),min_kfe_abs=torch.full((7,),1.7),
                            tilt=torch.full((7,),10.),
                            linear_speed=torch.tensor([2.,2.,.30,.60,20.,2.,2.]),
                            feet_supported=torch.tensor([1.,1.,3.,2.,0.,1.,0.])))
    stationary_feet(env)
    reward=docking_progress(env)
    assert torch.allclose(reward,torch.tensor([0.,0.,-.25,-10.75,-31.75,1.75,0.]),atol=1.e-5)


def test_loaded_slip_cost_preserves_lifted_steps_and_approach_and_bounds_contact_noise(monkeypatch):
    monkeypatch.setattr('loadshift_q.isaac.delivery.dock_potential',lambda env:torch.zeros(5))
    env=NS(dock=NS(phase=torch.tensor([0,1,2,3,2]),failed=torch.tensor([False,False,False,False,True])),
           previous_dock_potential=torch.zeros(5),step_dt=.02,
           dock_sample=dict(min_hfe_abs=torch.full((5,),.85),min_kfe_abs=torch.full((5,),1.7),
                            tilt=torch.zeros(5),linear_speed=torch.zeros(5),feet_supported=torch.full((5,),4.)))
    stationary_feet(env)
    # Runtime aligns body and sensor indices by foot name; these indices intentionally differ.
    env.foot_body_ids=[2,0,3,1];env.foot_sensor_ids=[1,3,0,2]
    velocity=env.scene['robot'].data.body_link_lin_vel_w.torch
    force=env.scene['contact_forces'].data.net_normal_forces_w.torch
    velocity[:,2,0]=.15;force[:,1,2]=2.  # loaded horizontal movement: deficit0.6
    velocity[:,0,0]=100.;force[:,3,2]=1.  # unloaded/threshold foot: no slip cost
    velocity[:,3,2]=100.;force[:,0,2]=2.  # purely vertical movement: no slip cost
    assert torch.allclose(docking_progress(env),torch.tensor([0.,0.,-.85,1.15,0.]),atol=1.e-6)
    velocity[:,2,0]=100.
    assert torch.allclose(docking_progress(env),torch.tensor([0.,0.,-4.25,-2.25,0.]),atol=1.e-6)
    #0.15m of loaded-foot sliding costs4.8 at unchanged weight8 and20ms control.
    velocity[:,2,0]=.15
    assert torch.isclose((-.25-docking_progress(env)[2])*8.*.02*50,torch.tensor(4.8))
