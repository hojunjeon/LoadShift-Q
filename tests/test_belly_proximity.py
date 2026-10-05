"""Measured proximity succeeds without contact; hovering/missing data cannot succeed."""
import copy
import torch
from loadshift_q.docking import DockingState,BatchedDockingState


def test_proximity_contract_cpu_and_batch():
    s=dict(distance=.03,speed=0.,linear_speed=0.,previous_linear_speed=.03,angular_speed=0.,roll_deg=0.,pitch_deg=0.,feet_supported=4,
           belly_force_n=0.,belly_contact_position=None,body_contact=False,min_hfe_abs=1.,min_kfe_abs=2.,cargo_lost=False,
           goal=[0.,0.,0.],belly_bottom_position=[.03,0.,.095],belly_clearance_m=.095)
    s.update(foot_positions_w=[[.1,.1,.03],[-.1,.1,.03],[.1,-.1,.03],[-.1,-.1,.03]],foot_contacts=[True]*4,foot_speeds_mps=[0.]*4)
    good=DockingState();high=DockingState();missing=DockingState();outside=DockingState()
    high_s={**s,'belly_clearance_m':.101};missing_s=copy.copy(s);missing_s.pop('belly_clearance_m')
    outside_s={**s,'belly_bottom_position':[.3,0.,.02]}
    batch=BatchedDockingState(3,'cpu')
    b=dict(distance=torch.full((3,),.03),speed=torch.zeros(3),linear_speed=torch.zeros(3),previous_linear_speed=torch.full((3,),.03),
           angular_speed=torch.zeros(3),tilt=torch.zeros(3),feet_supported=torch.full((3,),4),belly_force_n=torch.zeros(3),
           body_contact=torch.zeros(3,dtype=torch.bool),min_hfe_abs=torch.ones(3),min_kfe_abs=torch.full((3,),2.),cargo_lost=torch.zeros(3,dtype=torch.bool),
           goal=torch.zeros(3,3),point=torch.full((3,3),float('nan')),recent_point=torch.full((3,3),float('nan')),recent=torch.zeros(3,dtype=torch.bool),
           belly_clearance_m=torch.tensor([.095,.101,float('nan')]),belly_bottom_position=torch.tensor([[.03,0.,.095]]*3))
    b.update(foot_positions_w=torch.tensor([s['foot_positions_w']]*3),foot_contacts=torch.ones(3,4,dtype=torch.bool),foot_speeds_mps=torch.zeros(3,4))
    for i in range(80):
        if i<25:
            s['min_hfe_abs']=.4;s['min_kfe_abs']=.8;b['min_hfe_abs']=torch.full((3,),.4);b['min_kfe_abs']=torch.full((3,),.8)
        else:
            s['min_hfe_abs']=1.;s['min_kfe_abs']=2.;b['min_hfe_abs']=torch.ones(3);b['min_kfe_abs']=torch.full((3,),2.)
        high_s.update(min_hfe_abs=s['min_hfe_abs'],min_kfe_abs=s['min_kfe_abs']);missing_s.update(min_hfe_abs=s['min_hfe_abs'],min_kfe_abs=s['min_kfe_abs']);outside_s.update(min_hfe_abs=s['min_hfe_abs'],min_kfe_abs=s['min_kfe_abs'])
        good.update(s,.02);high.update(high_s,.02);missing.update(missing_s,.02);outside.update(outside_s,.02)
        done=batch.update(b,.02,torch.ones(3,dtype=torch.bool))
    assert good.phase=='done' and not good.failed and good.touchdown_speed==0.
    assert high.phase!='done' and missing.phase!='done' and outside.phase!='done'
    assert done.tolist()==[True,False,False] and batch.touchdown_speed.tolist()==[0.,0.,0.]


def test_numeric_gate_requires_new_measured_proximity(tmp_path):
    from loadshift_q.training_gate import numerical_gate,digest
    from loadshift_q.docking import DOCKING_CONTRACT
    video=tmp_path/'evidence.mp4';video.write_bytes(b'CPU gate fixture; not a real video')
    t=dict(video=str(video),video_sha256=digest(video),success=True,fall=False,cargo_loss=False,max_tilt_deg=0.,
           docking_required=True,docking_verified=True,hold_s=1.,touchdown_speed=0.,docking_contract=DOCKING_CONTRACT,
           belly_clearance_m=.095,final_distance=.03,duration_s=7.)
    import json
    series=tmp_path/'series.json'
    rows=[dict(time_s=(i+1)*.02,distance=.03,speed=0.,linear_speed=0.,angular_speed=0.,min_hfe_abs=.4,min_kfe_abs=.8,roll_deg=0.,pitch_deg=0.,goal=[0.,0.,0.],foot_positions_w=[[.1,.1,.03],[-.1,.1,.03],[.1,-.1,.03],[-.1,-.1,.03]],foot_contacts=[True]*4,foot_speeds_mps=[0.]*4,dock_phase='lower' if i==24 else 'brake') for i in range(25)]
    series.write_text(json.dumps(rows));t.update(timeseries=str(series),timeseries_sha256=digest(series),qualified_stop_s=.5,foot_measurement_valid=True)
    assert numerical_gate([t])
    assert not numerical_gate([{**t,'belly_clearance_m':.101}])
    assert not numerical_gate([{k:v for k,v in t.items() if k!='docking_contract'}])
    assert not numerical_gate([{**t,'belly_clearance_m':float('nan')}])


def test_manual_exam_does_not_change_normal_promotion_schedule(monkeypatch):
    from loadshift_q import training_gate as gate
    monkeypatch.setattr(gate,'combined_gate',lambda *_:True)  # isolate schedule/sweep checks, not video certification
    trials=[dict(seed=i+1,round=i,scenario={'seed':i+1,'level':0},docking_required=True,docking_verified=True,
                 recording={'complete':True},approach_time_s=6.,approach_deadline_s=8.,speed_verified=True) for i in range(2)]
    r=dict(schema=gate.SCHEMA,baseline=False,smoke=False,evidence_scope=gate.FULL_SWEEP,gate_scope=gate.FULL_SWEEP,
           freeze_sha256='fixture',completed_updates=772,level=0,trials=trials)
    assert not gate.promotion_gate(r,{})
    manual={**r,'manual_promotion_exam':True,'gate_scope':'manual-full-sweep'}
    assert gate.promotion_gate(manual,{})
    assert not gate.promotion_gate({**manual,'manual_promotion_exam':False},{})
    trials[1]['approach_time_s']=9.
    assert not gate.promotion_gate(manual,{})
