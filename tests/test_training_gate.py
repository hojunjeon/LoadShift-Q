"""Fail-closed boundaries and synchronized visual/numerical evidence."""
import hashlib
import json
import pytest
from loadshift_q.training_gate import SCHEMA,next_boundary,combined_gate,digest,scenario_seed,promotion_gate,needs_correction,exam_schedule,convert_legacy_flat
from loadshift_q.docking import DockingState

def test_boundaries_are_absolute():
    assert [next_boundary(i) for i in (0,49,499,500,501,999,1000)]==[500,500,500,1000,1000,1000,1500]
    with pytest.raises(ValueError):next_boundary(-1)
    assert scenario_seed(42,7,"train")==scenario_seed(42,7,"train")
    assert len({scenario_seed(42,i,s) for i in range(100) for s in ("train","evaluation")})==200
    assert needs_correction([dict(distance=2.,arrived=False)]*9) is None
    assert needs_correction([dict(distance=2.,arrived=False)]*10)
    assert needs_correction([dict(distance=.2,arrived=True)]*10) is None
    assert needs_correction([dict(distance=.2,arrived=False,body_contact=True,roll_deg=20)]*10)

def test_video_cannot_override_failure_or_wrong_checkpoint(tmp_path):
    video=tmp_path/"test.mp4";video.write_bytes(b"evidence fixture, not a real simulation")
    report={"checkpoint_sha256":"abc","trials":[dict(video=str(video),video_sha256=digest(video),success=True,fall=False,cargo_loss=False,
        final_distance=.1,max_tilt_deg=5.,duration_s=10.)]}
    def sign():
        report.pop("evaluation_sha256",None)
        report["evaluation_sha256"]=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()
        return dict(checkpoint_sha256="abc",evaluation_sha256=report["evaluation_sha256"],verdict="pass",reviewer="test fixture",evidence=["fixture"])
    review=sign();assert combined_gate(report,review)
    assert not promotion_gate(report,review)
    review["verdict"]="pending";assert not combined_gate(report,review)
    review=sign();review["checkpoint_sha256"]="wrong";assert not combined_gate(report,review)
    report["trials"][0]["fall"]=True;assert not combined_gate(report,sign())
    report["trials"][0]["fall"]=False;review=sign();video.write_bytes(b"changed");assert not combined_gate(report,review)


def test_boundary_exam_requires_both_ordered_sweeps_and_docking(tmp_path):
    video=tmp_path/"fixture.mp4";video.write_bytes(b"fixture only")
    trials=[dict(round=r,seed=i,scenario=dict(level=level,seed=i),video=str(video),video_sha256=digest(video),
        success=True,fall=False,cargo_loss=False,final_distance=.1,max_tilt_deg=5.,duration_s=15.,
        docking_required=True,docking_verified=True,hold_s=1.02,touchdown_speed=.04)
        for i,(r,level) in enumerate(exam_schedule(4))]
    report=dict(schema=SCHEMA,level=4,completed_updates=500,gate_scope="boundary-promotion",checkpoint_sha256="fixture",trials=trials)
    def check():
        report.pop("evaluation_sha256",None)
        report["evaluation_sha256"]=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()
        review=dict(checkpoint_sha256="fixture",evaluation_sha256=report["evaluation_sha256"],verdict="pass",reviewer="fixture",evidence=["fixture only"])
        return promotion_gate(report,review)
    assert [(r,level+1) for r,level in exam_schedule(4)]==[(0,i) for i in range(1,6)]+[(1,i) for i in range(1,6)]
    assert check()
    report["completed_updates"]=501;assert not check()
    report["completed_updates"]=500
    trials[0],trials[1]=trials[1],trials[0];assert not check()
    trials[0],trials[1]=trials[1],trials[0]
    trials[-1]["docking_verified"]=False;assert not check()
    trials[-1]["docking_verified"]=True;trials[-1]["hold_s"]=.8;assert not check()
    trials[-1]["hold_s"]=1.02;trials[-1]["seed"]=trials[0]["seed"];assert not check()


def test_belly_touch_is_success_only_after_supported_stop_and_gentle_fold():
    sample=dict(distance=.1,speed=0.,linear_speed=0.,previous_linear_speed=.03,angular_speed=0.,
        roll_deg=0.,pitch_deg=0.,feet_supported=4,body_contact=False,belly_force_n=0.,
        belly_contact_position=None,goal=[0.,0.,0.],min_hfe_abs=.4,min_kfe_abs=.8,cargo_lost=False)
    state=DockingState()
    for _ in range(26):assert not state.update(sample,.02)
    assert state.phase=="lower"
    sample.update(body_contact=True,belly_force_n=100.,belly_contact_position=[.05,0.,0.],min_hfe_abs=1.4,min_kfe_abs=2.8)
    for _ in range(51):state.update(sample,.02)
    assert state.phase=="done" and not state.failed
    assert not DockingState().update(sample,.02)  # Belly flop has no supported-stop history.
    for override in (dict(belly_contact_position=[1.,0.,0.]),dict(previous_linear_speed=1.),dict(cargo_lost=True),dict(min_kfe_abs=.8)):
        failed=DockingState(phase="lower")
        assert not failed.update({**sample,**override},.02) and failed.failed
    sample.update(body_contact=False,belly_force_n=0.,belly_contact_position=None)
    state.update(sample,.02);assert state.held_s==0.
    bounced={**sample,"body_contact":True,"belly_contact_recent":True,"recent_belly_contact_position":[.05,0.,0.]}
    safe=DockingState(phase="hold",held_s=.5)
    safe.update(bounced,.02);assert not safe.failed and safe.held_s==0.
    bounced["belly_contact_recent"]=False
    assert not safe.update(bounced,.02) and safe.failed


def test_pretrained_columns_survive_new_phase_input():
    import torch
    weights=torch.arange(128*48,dtype=torch.float32).reshape(128,48)
    model={"actor.0.weight":weights,"actor.6.weight":torch.zeros(12,128),"critic.0.weight":weights.clone(),"std":torch.ones(12)}
    converted=convert_legacy_flat({"model_state_dict":model},docking=True)
    for key in ("actor_state_dict","critic_state_dict"):
        expanded=converted[key]["mlp.0.weight"]
        assert expanded.shape==(128,49) and torch.equal(expanded[:,:48],weights) and not expanded[:,48].any()
