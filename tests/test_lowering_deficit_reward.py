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
                            tilt=torch.tensor([13.9,12.5,13.9,12.5]),  # v7 posture limit 12.5 deg
                            linear_speed=torch.zeros(4),feet_supported=torch.full((4,),4.)))
    stationary_feet(env)
    reward=docking_progress(env)
    expected=-.25-(1.-.598269/.85)-(1.-1.525077/1.7)-(13.9/12.5-1.)-.5*13.9/10.
    assert torch.allclose(reward,torch.tensor([expected,-.25-.5*12.5/10.,0.,1.75-.5*12.5/10.]),atol=1.e-6)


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
    level=.5*10./10.  # the level-posture cost of a 10 deg tilt in lower and hold (2026-10-10)
    assert torch.allclose(reward,torch.tensor([0.,0.,-.25-level,-10.75-level,-31.75-level,1.75-level,0.]),atol=1.e-5)


def test_removed_foot_cost_keeps_lower_and_hold_reward_during_stabilizing_foot_motion(monkeypatch):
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
    velocity[:,2,0]=.15;force[:,1,2]=2.
    velocity[:,0,0]=100.;force[:,3,2]=1.
    velocity[:,3,2]=100.;force[:,0,2]=2.
    expected=torch.tensor([0.,0.,-.25,1.75,0.])
    assert torch.equal(docking_progress(env),expected)
    velocity[:,2,0]=100.
    assert torch.equal(docking_progress(env),expected)


def test_lowered_tilt_costs_continuously_below_the_limit(monkeypatch):
    """2026-10-10: tilt below the 12.5 deg limit cost nothing, so the deterministic lowered roll crept to 13.5-15.1 deg (stage 5, 1000).
    A level posture now pays less in lower and hold; approach, brake and failed worlds are unchanged."""
    monkeypatch.setattr('loadshift_q.isaac.delivery.dock_potential',lambda env:torch.zeros(7))
    env=NS(dock=NS(phase=torch.tensor([2,2,2,3,3,0,2]),failed=torch.tensor([False]*6+[True])),
           previous_dock_potential=torch.zeros(7),step_dt=.02,
           dock_sample=dict(min_hfe_abs=torch.full((7,),.85),min_kfe_abs=torch.full((7,),1.7),
                            tilt=torch.tensor([0.,5.,10.,0.,10.,10.,10.]),linear_speed=torch.zeros(7),feet_supported=torch.full((7,),4.)))
    stationary_feet(env)
    reward=docking_progress(env)
    assert torch.allclose(reward,torch.tensor([-.25,-.5,-.75,1.75,1.25,0.,0.]),atol=1.e-6)
    assert reward[0]>reward[1]>reward[2] and reward[3]>reward[4]  # strictly better level, in lower and in hold
