"""Fail-closed boundaries and synchronized visual/numerical evidence."""
import hashlib
import json
import pytest
from loadshift_q.training_gate import SCHEMA,next_boundary,combined_gate,digest,scenario_seed,promotion_gate,needs_correction,exam_schedule,convert_legacy_flat,training_signal,recovery_metadata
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

def test_failures_request_repair_without_stopping_and_recovery_has_no_retry_limit():
    failures=[dict(distance=2.,arrived=False,unsafe_body_contact=True)]*100
    assert training_signal(failures)==dict(user_stopped=False,maintenance=False,
        correction_needed="Repeated cargo loss/falls in 8 of the last 10 episodes")
    assert training_signal(failures,"repair")["maintenance"]
    assert not training_signal(failures,"repair")["user_stopped"]
    assert training_signal(failures,"stop")["user_stopped"]
    assert training_signal(failures,user_stop=True)["user_stopped"]
    state=dict(completed_updates=320,level=0,stop_reason="Repeated cargo loss/falls in 8 of the last 10 episodes")
    infos=dict(schema=SCHEMA,completed_updates=320,level=0,recovery_attempts=27,
        cargo_mass=8.,mission_distance=2.,next_episode=16,master_seed=42)
    recovered=recovery_metadata(state,infos)
    assert recovered["start_completed"]==320 and next_boundary(recovered["start_completed"])==500
    assert recovered["recovery_attempts"]==28 and recovered["episode_start"]==16 and recovered["seed"]==42
    with pytest.raises(ValueError):recovery_metadata({**state,"completed_updates":500},infos)
    with pytest.raises(ValueError):recovery_metadata({**state,"user_stopped":True},infos)
    assert recovery_metadata({**state,"user_stopped":True},infos,True)["start_completed"]==320

@pytest.mark.parametrize("mode",["continue","correct"])
def test_recovery_command_reaches_training_from_update_320_without_exam(mode,tmp_path,monkeypatch):
    """CPU command routing only; train is replaced, no simulated GPU success claim."""
    import sys
    import torch
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import delivery_workflow as workflow
    run=tmp_path/"runs/delivery/source";run.mkdir(parents=True)
    checkpoint=run/"interrupt_320.pt"
    infos=dict(schema=SCHEMA,completed_updates=320,level=0,recovery_attempts=27,
        cargo_mass=8.,mission_distance=2.,next_episode=16,master_seed=42)
    torch.save(dict(infos=infos),checkpoint)
    (run/"state.json").write_text(json.dumps(dict(completed_updates=320,level=0,checkpoint=str(checkpoint))))
    teacher=tmp_path/"teacher.pt";teacher.write_bytes(b"teacher fixture")
    monkeypatch.setattr(workflow,"ROOT",tmp_path)
    monkeypatch.setattr(workflow,"setup",lambda:teacher)
    observed={}
    def fake_train(args,folder,source,pretrained=False):
        observed.update(vars(args));observed.update(source=source,pretrained=pretrained)
        (folder/"state.json").write_text(json.dumps(dict(user_stopped=False)))
        return checkpoint,320
    monkeypatch.setattr(workflow,"train",fake_train)
    arguments=["delivery_workflow.py",mode,"--run",str(run),"--learning-rate",".0001"]
    if mode=="correct":arguments += ["--checkpoint",str(teacher)]
    monkeypatch.setattr(sys,"argv",arguments)
    workflow._main()
    assert observed["start_completed"]==320 and observed["episode_start"]==16
    assert observed["recovery_attempts"]==28 and observed["seed"]==42
    assert observed["source"]==(teacher if mode=="correct" else checkpoint)
    assert observed["learning_rate"]==.0001 and observed["run"].parent==run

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


def test_batched_docking_matches_scalar_and_resets_only_selected_worlds():
    import torch
    from loadshift_q.docking import BatchedDockingState
    batch=BatchedDockingState(2,"cpu")
    scalar=[DockingState(),DockingState()]
    base=dict(distance=.1,speed=0.,linear_speed=0.,previous_linear_speed=.03,angular_speed=0.,roll_deg=0.,pitch_deg=0.,feet_supported=4,body_contact=False,belly_force_n=0.,belly_contact_position=None,goal=[0.,0.,0.],min_hfe_abs=.4,min_kfe_abs=.8,cargo_lost=False)
    for step in range(80):
        good=base if step<26 else {**base,"body_contact":True,"belly_force_n":100.,"belly_contact_position":[.05,0.,0.],"min_hfe_abs":1.4,"min_kfe_abs":2.8}
        samples=[good,{**good,"distance":1.}]
        tensor={k:torch.tensor([v[k] for v in samples]) for k in ('distance','speed','linear_speed','previous_linear_speed','angular_speed','feet_supported','body_contact','belly_force_n','goal','min_hfe_abs','min_kfe_abs','cargo_lost')}
        tensor.update(tilt=torch.zeros(2),point=torch.tensor([v['belly_contact_position'] or [float('nan')]*3 for v in samples]),recent=torch.tensor([v['belly_force_n']>1 for v in samples]))
        tensor['recent_point']=tensor['point']
        batch.update(tensor,.02,torch.ones(2,dtype=torch.bool))
        for i in range(2):
            scalar[i].update(samples[i],.02)
            assert int(batch.phase[i])==('approach','brake','lower','hold','done').index(scalar[i].phase)
            assert bool(batch.failed[i])==scalar[i].failed
    assert batch.phase.tolist()==[4,0] and batch.failed.tolist()==[False,True]
    batch.reset(torch.tensor([1]))
    assert batch.phase.tolist()==[4,0] and batch.failed.tolist()==[False,False]
