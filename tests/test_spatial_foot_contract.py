import copy,json
from types import SimpleNamespace as NS
import pytest
import torch
from loadshift_q.docking import DockingState,BatchedDockingState,foot_goal_measurement,verify_spatial_stop_series,DOCKING_CONTRACT

def sample():
    return dict(distance=.03,goal=[0.,0.,0.],speed=0.,linear_speed=0.,previous_linear_speed=0.,angular_speed=0.,roll_deg=0.,pitch_deg=0.,tilt=0.,
        feet_supported=4,foot_positions_w=[[.1,.1,.03],[-.1,.1,.03],[.1,-.1,.03],[-.1,-.1,.03]],foot_contacts=[True]*4,foot_speeds_mps=[0.]*4,
        min_hfe_abs=.4,min_kfe_abs=.8,body_contact=False,belly_force_n=0.,belly_contact_position=None,recent_belly_contact_position=None,
        belly_clearance_m=.4,belly_bottom_position=[0.,0.,.4],cargo_lost=False)

def batch_sample(s):
    out={k:torch.tensor([s[k]]) for k in ('distance','goal','speed','linear_speed','previous_linear_speed','angular_speed','tilt','feet_supported','foot_positions_w','foot_contacts','foot_speeds_mps','min_hfe_abs','min_kfe_abs','body_contact','belly_force_n','belly_clearance_m','belly_bottom_position','cargo_lost')}
    out.update(point=torch.full((1,3),float('nan')),recent_point=torch.full((1,3),float('nan')),recent=torch.tensor([False]));return out

@pytest.mark.parametrize('failure',['no_contact','moving','nan','two_feet','body_descending','body_turning','already_folded'])
def test_body_at_goal_cannot_fake_measured_supported_stop(failure):
    s=sample()
    if failure=='no_contact':s['foot_contacts']=[False]*4
    if failure=='moving':s['foot_speeds_mps']=[.1]*4
    if failure=='nan':s['foot_positions_w'][0][0]=float('nan')
    if failure=='two_feet':s['foot_contacts'][2:]=[False]*2
    if failure=='body_descending':s['linear_speed']=.3
    if failure=='body_turning':s['angular_speed']=.3
    if failure=='already_folded':s['min_hfe_abs']=1.;s['min_kfe_abs']=2.
    scalar=DockingState();batched=BatchedDockingState(1,'cpu');b=batch_sample(s)
    for _ in range(30):scalar.update(s,.02);batched.update(b,.02,torch.tensor([True]))
    assert scalar.phase=='brake' and batched.phase.item()==1
    assert scalar.qualified_stop_s==0 and batched.qualified_stop_s.item()==0

def test_missing_individual_contact_geometry_is_unknown_not_three_supported():
    s=sample();s.pop('foot_contacts');assert not foot_goal_measurement(s)['foot_measurement_valid']
    state=DockingState()
    for _ in range(30):state.update(s,.02)
    assert state.phase=='brake'

def test_three_outside_contacting_stationary_feet_require_continuous_half_second():
    s=sample();s['foot_positions_w']=[[.55,.3,.03]]*4;s['foot_contacts'][3]=False;a=DockingState();b=BatchedDockingState(1,'cpu')
    assert foot_goal_measurement(s)['settled_feet_in_goal']==0 and foot_goal_measurement(s)['settled_feet_supported']==3
    for _ in range(24):a.update(s,.02);b.update(batch_sample(s),.02,torch.tensor([True]))
    assert a.phase=='brake' and b.phase.item()==1
    broken=copy.deepcopy(s);broken['foot_contacts'][0]=False;a.update(broken,.02);b.update(batch_sample(broken),.02,torch.tensor([True]))
    for _ in range(25):a.update(s,.02);b.update(batch_sample(s),.02,torch.tensor([True]))
    assert a.phase=='lower' and b.phase.item()==2 and a.qualified_stop_s>=.5 and b.qualified_stop_s.item()>=.5

def test_numeric_trace_accepts_outside_support_but_rejects_moving_feet():
    rows=[]
    for i in range(25):rows.append(dict(sample(),time_s=(i+1)*.02,dock_phase='lower' if i==24 else 'brake'))
    assert verify_spatial_stop_series(rows)
    bad=copy.deepcopy(rows)
    for r in bad:r['foot_positions_w']=[[.55,.3,.03]]*4;r['qualified_stop_s']=.5;r['arrived']=True
    assert verify_spatial_stop_series(bad)
    for r in bad:r['foot_speeds_mps']=[.1]*4
    assert not verify_spatial_stop_series(bad)
    rows[10]['foot_contacts']=[False]*4;assert not verify_spatial_stop_series(rows)


def test_drop_or_early_full_fold_cannot_be_labeled_supported_stop():
    for values in ({'linear_speed':.3},{'angular_speed':.3},{'min_hfe_abs':1.,'min_kfe_abs':2.}):
        rows=[dict(sample(),**{},time_s=(i+1)*.02,dock_phase='lower' if i==24 else 'brake') for i in range(25)]
        for row in rows:row.update(values)
        assert not verify_spatial_stop_series(rows)

def test_training_signal_preserves_folding_order_without_charging_foot_circle_geometry():
    from loadshift_q.isaac.delivery import goal_stance_alignment,gait_anchor
    env=NS(num_envs=4,device='cpu',distance=torch.tensor([.1,.5,.1,.1]),dock=NS(phase=torch.tensor([1,0,2,3])),
        dock_sample={'stance_deficit':torch.ones(4),'min_hfe_abs':torch.zeros(4),'min_kfe_abs':torch.zeros(4)},teacher_actions=torch.zeros(4,12),action_manager=NS(action=torch.ones(4,12)))
    assert torch.equal(goal_stance_alignment(env),torch.zeros(4))
    env.dock_sample['min_hfe_abs'].fill_(.4);env.dock_sample['min_kfe_abs'].fill_(.8)
    assert torch.equal(goal_stance_alignment(env),torch.zeros(4))
    env.dock_sample['stance_deficit'].fill_(100.)
    assert torch.equal(goal_stance_alignment(env),torch.zeros(4))
    env.dock_sample['min_hfe_abs'].fill_(.85);env.dock_sample['min_kfe_abs'].fill_(1.7)
    assert torch.allclose(goal_stance_alignment(env),torch.tensor([2.,0.,0.,0.]))
    # One straight joint must not erase excessive folding in the other joint family.
    env.dock_sample['min_hfe_abs'].zero_()
    assert torch.allclose(goal_stance_alignment(env),torch.tensor([1.,0.,0.,0.]))
    env.dock_sample['min_hfe_abs'].fill_(.85);env.dock_sample['min_kfe_abs'].zero_()
    assert torch.allclose(goal_stance_alignment(env),torch.tensor([1.,0.,0.,0.]))
    assert torch.equal(gait_anchor(env),torch.tensor([0.,-1.,0.,0.]))

def test_gate_and_video_expose_same_measured_foot_prerequisite(tmp_path):
    import runpy
    from loadshift_q.training_gate import numerical_gate,digest
    rows=[dict(sample(),time_s=(i+1)*.02,dock_phase='lower' if i==24 else 'brake') for i in range(25)]
    series=tmp_path/'series.json';series.write_text(json.dumps(rows));video=tmp_path/'video.mp4';video.write_bytes(b'unit fixture')
    t=dict(video=str(video),video_sha256=digest(video),timeseries=str(series),timeseries_sha256=digest(series),success=True,fall=False,cargo_loss=False,max_tilt_deg=0.,final_distance=.03,duration_s=3.,docking_required=True,docking_verified=True,hold_s=1.,touchdown_speed=0.,docking_contract=DOCKING_CONTRACT,belly_clearance_m=.08,foot_measurement_valid=True,qualified_stop_s=.5)
    assert numerical_gate([t])
    for row in rows:row['foot_positions_w']=[[.55,0.,.03]]*4
    series.write_text(json.dumps(rows));t['timeseries_sha256']=digest(series);assert numerical_gate([t])
    rows[0]['foot_speeds_mps']=[.1]*4;series.write_text(json.dumps(rows));t['timeseries_sha256']=digest(series)
    assert not numerical_gate([t])
    workflow=runpy.run_path(str(__import__('pathlib').Path(__file__).resolve().parents[1]/'scripts/delivery_workflow.py'))
    state=dict(sample(),dock_phase='brake',roll_deg=0.,pitch_deg=0.,cargo_relative=[0.,0.,.3],feet_in_goal=1,supported_feet_in_goal=1,settled_feet_in_goal=1,settled_feet_supported=4,qualified_stop_s=0.,foot_goal_distances_m=[.1,.5,.5,.6])
    text='\n'.join(workflow['hud_lines']('model.pt',1,0,1.,state))
    assert 'FOOT STOP: supported-still 4/3' in text and 'in-circle contact 1/4' in text and 'qualified 0.00/0.50s' in text

def test_body_outside_stop_radius_cannot_qualify_despite_four_still_feet():
    s=sample();s['distance']=.25;a=DockingState();b=BatchedDockingState(1,'cpu')
    for _ in range(30):a.update(s,.02);b.update(batch_sample(s),.02,torch.tensor([True]))
    assert a.phase=='approach' and b.phase.item()==0 and a.qualified_stop_s==0
