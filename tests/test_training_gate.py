"""Fail-closed boundaries and synchronized visual/numerical evidence."""
import hashlib
import json
import math
import os
import shutil
import stat
import pytest
from loadshift_q.mission_speed import approach_deadline
from loadshift_q.training_gate import (BOUNDARY_INTERVAL as B,SCHEMA,PIPELINE,CURRENT_STAGE,FULL_SWEEP,Schedule,EvidenceJob,EvidenceQueue,next_boundary,combined_gate,digest,
    scenario_seed,promotion_gate,needs_correction,exam_schedule,mission_schedule,gate_scope,evidence_seeds,convert_legacy_flat,training_signal,
    recovery_metadata,stage_counter,write_control,read_json,write_json,write_ready,verify_ready,verify_frozen_evidence,scan_evidence,drain_evidence,
    retry_delay,descends,stage_handoff,stage_entry,effective_status,human_stop,unfinished,crash_recovery,stamp_user_stop,same_stage_descendants,
    newest_same_stage_run,lineage_runs,pending_evidence,combined_latest,run_has_progress,handoff_consumer,mark_consumed,unlock_level,
    curriculum_with_pending,curriculum_committed)
from loadshift_q.docking import DockingState,BRAKE_RADIUS

def test_boundaries_are_absolute():
    assert B==400  # user 2026-10-12: 500n -> 200n; user 2026-11-05: 200n -> 400n
    assert [next_boundary(i) for i in (0,49,B-1,B,B+1,2*B-1,2*B)]==[B,B,B,2*B,2*B,2*B,3*B]
    with pytest.raises(ValueError):next_boundary(-1)
    assert scenario_seed(42,7,"train")==scenario_seed(42,7,"train")
    assert len({scenario_seed(42,i,s) for i in range(100) for s in ("train","evaluation")})==200
    assert needs_correction([dict(distance=2.,arrived=False)]*9) is None
    assert needs_correction([dict(distance=2.,mission_distance=2.,arrived=False)]*10)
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
    assert recovered["start_completed"]==320 and next_boundary(recovered["start_completed"])==B*(320//B+1)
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
    assert observed["learning_rate"]==.0001 and observed["run"].parent==run/"runtime"
    assert read_json(run/"run.json")["active_execution"]==str(observed["run"])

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


def test_only_a_500_full_sweep_of_one_frozen_policy_can_certify_promotion(tmp_path):
    from loadshift_q.docking import DOCKING_CONTRACT
    video=tmp_path/"fixture.mp4";video.write_bytes(b"fixture only")
    series=tmp_path/'stop.json'
    series.write_text(json.dumps([dict(time_s=(i+1)*.02,distance=BRAKE_RADIUS/2,goal=[0.,0.,0.],speed=0.,linear_speed=0.,angular_speed=0.,roll_deg=0.,pitch_deg=0.,min_hfe_abs=.4,min_kfe_abs=.8,
        foot_positions_w=[[.55,.3,0.],[.55,-.3,0.],[-.55,.3,0.],[-.55,-.3,0.]],foot_contacts=[True]*4,foot_speeds_mps=[0.]*4,dock_phase='lower' if i==24 else 'brake') for i in range(25)]))
    trials=[dict(round=r,seed=i,scenario=dict(level=level,seed=i),video=str(video),video_sha256=digest(video),
        success=True,fall=False,cargo_loss=False,final_distance=.1,max_tilt_deg=5.,duration_s=15.,recording=dict(complete=True),
        docking_required=True,docking_verified=True,hold_s=1.02,touchdown_speed=.04,docking_contract=DOCKING_CONTRACT,belly_clearance_m=.08,qualified_stop_s=.5,foot_measurement_valid=True,timeseries=str(series),timeseries_sha256=digest(series),
        approach_time_s=4.,approach_deadline_s=approach_deadline(level),speed_verified=True)
        for i,(r,level) in enumerate(exam_schedule(4))]
    report=dict(schema=SCHEMA,level=4,completed_updates=10000,evidence_scope=FULL_SWEEP,gate_scope=FULL_SWEEP,freeze_sha256="fixture",
        checkpoint_sha256="fixture",trials=trials)
    def check():
        report.pop("evaluation_sha256",None)
        report["evaluation_sha256"]=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()
        review=dict(checkpoint_sha256="fixture",evaluation_sha256=report["evaluation_sha256"],verdict="pass",reviewer="fixture",evidence=["fixture only"])
        return promotion_gate(report,review)
    assert [(r,level+1) for r,level in exam_schedule(4)]==[(0,i) for i in range(1,6)]+[(1,i) for i in range(1,6)]
    assert check()
    for count in (499,9999,10001):report["completed_updates"]=count;assert not check()
    for count in (B,25*B,51*B):report["completed_updates"]=count;assert check()
    report["completed_updates"]=20000;assert check()  # every later sweep boundary stays eligible
    report["completed_updates"]=10000
    # A perfect 500n current-stage report with a passing review still cannot certify promotion.
    report.update(evidence_scope=CURRENT_STAGE,gate_scope="current-stage-evidence");assert not check()
    report.update(evidence_scope=FULL_SWEEP,gate_scope=FULL_SWEEP)
    report["smoke"]=True;assert not check();report["smoke"]=False
    report["freeze_sha256"]=None;assert not check();report["freeze_sha256"]="fixture"
    trials[0]["recording"]=dict(complete=False);assert not check();trials[0]["recording"]=dict(complete=True)
    assert check()
    trials[0],trials[1]=trials[1],trials[0];assert not check()
    trials[0],trials[1]=trials[1],trials[0]
    # Speed contract: stopped within the shared deadline of the trial's stage; every field present and numeric, else closed.
    last=trials[-1];deadline=approach_deadline(4)
    last["approach_time_s"]=deadline;assert check();last["approach_time_s"]=4.  # exactly on the deadline still counts
    for bad in (dict(speed_verified=False),dict(speed_verified=1),dict(approach_time_s=deadline+.1),dict(approach_time_s=0.),dict(approach_time_s=math.nan),
            dict(approach_time_s=None),dict(approach_deadline_s=deadline+5.),dict(approach_deadline_s=None)):
        kept={key:last[key] for key in bad};last.update(bad);assert not check();last.update(kept)
    for field in ("speed_verified","approach_time_s","approach_deadline_s"):  # evidence from before the speed contract has none of them
        kept=last.pop(field);assert not check();last[field]=kept
    assert check()
    trials[-1]["docking_verified"]=False;assert not check()
    trials[-1]["docking_verified"]=True;trials[-1]["hold_s"]=.8;assert not check()
    trials[-1]["hold_s"]=1.02;trials[-1]["seed"]=trials[0]["seed"];assert not check()


def test_evidence_boundaries_never_end_training_and_sweep_every_boundary():
    schedule=Schedule()
    due={n:schedule.scopes(n) for n in range(0,30001)}
    assert due[0]==() and due[B-1]==() and due[B]==(FULL_SWEEP,) and due[10000+B]==(FULL_SWEEP,)
    assert due[10000]==due[20000]==due[30000]==(FULL_SWEEP,)
    assert [n for n,scopes in due.items() if scopes]==list(range(B,30001,B))
    assert [n for n,scopes in due.items() if FULL_SWEEP in scopes]==list(range(B,30001,B))
    assert [schedule.next(n) for n in (0,B-1,B,10000)]==[B,B,2*B,10000+B]
    assert [schedule.next(n,FULL_SWEEP) for n in (0,9999,10000)]==[B,10000,10000+B]
    assert Schedule(2,4,smoke=True).scopes(4)==(CURRENT_STAGE,FULL_SWEEP)
    for interval,sweep in ((0,500),(500,750),(1000,500)):
        with pytest.raises(ValueError):Schedule(interval,sweep)


def test_500_evidence_is_all_stage_twice_with_fresh_seeds():
    assert mission_schedule(CURRENT_STAGE,4)==[(0,4),(1,4)]
    assert mission_schedule(FULL_SWEEP,4)==exam_schedule(4) and len(mission_schedule(FULL_SWEEP,4))==10
    assert mission_schedule(FULL_SWEEP,0)==[(0,0),(1,0)]
    with pytest.raises(ValueError):mission_schedule("elsewhere",1)
    schedule=Schedule()
    assert gate_scope(schedule,CURRENT_STAGE,500)=="diagnostic" and gate_scope(schedule,FULL_SWEEP,10000)==FULL_SWEEP
    assert gate_scope(schedule,FULL_SWEEP,B)==FULL_SWEEP and gate_scope(schedule,CURRENT_STAGE,B+1)=="diagnostic"
    assert gate_scope(schedule,FULL_SWEEP,10000,frozen=False)=="diagnostic"
    assert gate_scope(Schedule(2,4,smoke=True),FULL_SWEEP,4)=="smoke-diagnostic"
    assert gate_scope(schedule,CURRENT_STAGE,500,baseline=True)=="baseline-gait"
    first=evidence_seeds("sha",1,500,CURRENT_STAGE,2)
    assert first==evidence_seeds("sha",1,500,CURRENT_STAGE,2) and len(set(first))==2
    assert first!=evidence_seeds("sha",1,500,FULL_SWEEP,2) and first!=evidence_seeds("other",1,500,CURRENT_STAGE,2)
    assert len(set(evidence_seeds("sha",1,10000,FULL_SWEEP,18)))==18


def test_legacy_stage1_count_migrates_but_later_stage_counts_are_never_guessed():
    legacy=dict(schema=SCHEMA,completed_updates=1500,level=0,recovery_attempts=3,cargo_mass=8.,mission_distance=2.,next_episode=215955,master_seed=20260930)
    assert stage_counter(legacy)=={"stage_updates":1500,"migration":{"kind":"legacy-stage1","legacy_completed_updates":1500,"legacy_level":0,"stage_updates":1500}}
    with pytest.raises(ValueError):stage_counter({**legacy,"level":2})  # may include earlier stages
    asserted=stage_counter({**legacy,"level":2},asserted=700)
    assert asserted["stage_updates"]==700 and asserted["migration"]["kind"]=="legacy-asserted" and asserted["migration"]["legacy_completed_updates"]==1500
    for bad in (-1,1501,True):
        with pytest.raises(ValueError):stage_counter({**legacy,"level":2},asserted=bad)
    with pytest.raises(ValueError):stage_counter(legacy,asserted=1400)
    current={**legacy,"counter_scope":"stage","completed_updates":40,"level":2}
    assert stage_counter(current)["stage_updates"]==40
    with pytest.raises(ValueError):stage_counter(current,asserted=40)
    for broken in (dict(legacy,schema="old"),dict(legacy,completed_updates=-1),dict(legacy,level=9),dict(legacy,completed_updates=True)):
        with pytest.raises(ValueError):stage_counter(broken)


def test_same_stage_recovery_keeps_count_lineage_and_the_human_stop():
    infos=dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=40,level=3,recovery_attempts=2,cargo_mass=6.,
        mission_distance=2.,next_episode=900,master_seed=7,stage_entry={"to_level":3})
    state=dict(status="awaiting_correction",completed_updates=40,level=3)
    meta=recovery_metadata(state,infos)
    assert (meta["start_completed"],meta["level"],meta["recovery_attempts"],meta["episode_start"],meta["seed"],meta["cargo_mass"])==(40,3,3,900,7,6.)
    assert meta["stage_entry"]=={"to_level":3} and meta["migration"] is None
    for stopped in (dict(user_stopped=True),dict(status="stopped")):
        with pytest.raises(ValueError):recovery_metadata({**state,**stopped},infos)
        assert recovery_metadata({**state,**stopped},infos,True)["start_completed"]==40
    with pytest.raises(ValueError):recovery_metadata({**state,"level":2},infos)
    # The live stage 1 checkpoint: its legacy 1500 migrates as 1500, and only after an explicit human resume.
    live=dict(schema=SCHEMA,completed_updates=1500,level=0,recovery_attempts=3,cargo_mass=8.,mission_distance=2.,next_episode=215955,master_seed=20260930)
    stopped=dict(status="stopped",completed_updates=1500,level=0,user_stopped=True,stop_reason="Explicit user request: stop all training, controllers and heartbeat")
    with pytest.raises(ValueError):recovery_metadata(stopped,live)
    resumed=recovery_metadata(stopped,live,True)
    assert resumed["start_completed"]==1500 and resumed["recovery_attempts"]==4 and resumed["migration"]["kind"]=="legacy-stage1"
    assert resumed["episode_start"]==215955 and resumed["seed"]==20260930


def test_human_stop_is_sticky_and_repair_outranks_a_pending_promotion(tmp_path):
    assert write_control(tmp_path,"promote",request={"x":1})["action"]=="promote"
    assert write_control(tmp_path,"repair")["action"]=="repair"
    assert write_control(tmp_path,"promote",request={})["action"]=="repair"  # a lower request never replaces a higher one
    assert write_control(tmp_path,"stop")["action"]=="stop"
    for lower in ("repair","promote"):assert write_control(tmp_path,lower)["action"]=="stop"
    assert read_json(tmp_path/"control.json")["action"]=="stop"
    with pytest.raises(ValueError):write_control(tmp_path,"pause")


def frozen_run(tmp_path,count=500,scope=CURRENT_STAGE,level=0):
    """A frozen checkpoint with one finished evidence directory, built with the helpers the pipeline itself uses."""
    run=tmp_path/"run";run.mkdir(exist_ok=True)
    pt=run/f"model_{count}.pt";pt.write_bytes(b"exact policy bytes")
    freeze_path=run/f"model_{count}"/"freeze.json"
    write_json(freeze_path,dict(schema=SCHEMA,kind="frozen-checkpoint",checkpoint_name=pt.name,checkpoint_sha256=digest(pt),completed_updates=count,
        level=level,scopes_due=[scope]))
    evidence=run/f"model_{count}"/scope;(evidence/"trial-0").mkdir(parents=True)
    (evidence/"trial-0"/"mission-labeled.mp4").write_bytes(b"clip bytes")
    report=dict(checkpoint=str(pt),checkpoint_name=pt.name,checkpoint_sha256=digest(pt),freeze_sha256=digest(freeze_path),completed_updates=count,level=level,trials=[])
    write_json(evidence/"evaluation.json",report)
    write_json(evidence/"visual-review.json",{"verdict":"pending"})
    return run,pt,evidence,report


def test_frozen_evidence_proves_exactly_the_tested_policy_and_distinguishes_writing_from_complete(tmp_path):
    run,pt,evidence,report=frozen_run(tmp_path)
    assert not verify_ready(evidence)[0]  # no readiness marker: still being written, never consumable
    assert scan_evidence(run)["checkpoints"][0]["scopes"][CURRENT_STAGE]["status"]=="pending"
    assert scan_evidence(run)["latest_complete"][CURRENT_STAGE] is None
    write_ready(evidence,scope=CURRENT_STAGE,checkpoint_sha256=report["checkpoint_sha256"])
    assert verify_ready(evidence)==(True,"") and verify_frozen_evidence(evidence,report)==(True,"")
    assert scan_evidence(run,verify=True)["latest_complete"][CURRENT_STAGE]["completed_updates"]==500
    # The reviewer may rewrite visual-review.json afterwards without breaking the integrity proof.
    write_json(evidence/"visual-review.json",{"verdict":"pass","reviewer":"agent"})
    assert verify_ready(evidence)[0]
    # A relocated copy (publication) verifies itself: relative paths, checkpoint found by name and hash beside it.
    copy=tmp_path/"published"/"model_500";shutil.copytree(run/"model_500",copy);shutil.copy2(pt,copy.parent/pt.name)
    moved={**report,"checkpoint":str(run/"gone.pt")}
    assert verify_frozen_evidence(copy/CURRENT_STAGE,moved)==(True,"")
    inside=tmp_path/"published-inside"/"model_500";shutil.copytree(run/"model_500",inside);shutil.copy2(pt,inside/pt.name)  # pt published inside its directory
    assert verify_frozen_evidence(inside/CURRENT_STAGE,moved)==(True,"")
    clip=evidence/"trial-0"/"mission-labeled.mp4";original=clip.read_bytes()
    clip.write_bytes(b"tampered");assert not verify_ready(evidence)[0]
    clip.write_bytes(original.upper());assert len(original.upper())==len(original) and not verify_ready(evidence)[0]  # same size, other content
    assert scan_evidence(run,verify=True)["checkpoints"][0]["scopes"][CURRENT_STAGE]["status"]=="invalid"
    clip.write_bytes(original);assert verify_ready(evidence)[0]
    os.chmod(pt,stat.S_IWRITE);pt.write_bytes(b"retrained bytes");assert not verify_frozen_evidence(evidence,report)[0]
    pt.write_bytes(b"exact policy bytes");assert verify_frozen_evidence(evidence,report)[0]
    freeze=run/"model_500"/"freeze.json";freeze.write_text(freeze.read_text().replace('"completed_updates": 500','"completed_updates": 501'))
    assert not verify_frozen_evidence(evidence,report)[0]


def test_latest_complete_evidence_ignores_partial_and_failed_attempts(tmp_path):
    run,pt,evidence,report=frozen_run(tmp_path,500)
    write_ready(evidence,scope=CURRENT_STAGE)
    later=run/"model_1000";write_json(later/"freeze.json",dict(checkpoint_name="model_1000.pt",checkpoint_sha256="b",completed_updates=1000,level=0,scopes_due=[CURRENT_STAGE]))
    (later/(CURRENT_STAGE+".partial-1")).mkdir()  # an attempt that is still writing
    state=scan_evidence(run)
    assert [e["scopes"][CURRENT_STAGE]["status"] for e in state["checkpoints"]]==["complete","writing"]
    assert state["latest_complete"][CURRENT_STAGE]["completed_updates"]==500
    write_json(later/(CURRENT_STAGE+".partial-1")/"FAILED.json",{"error":"x"})
    assert scan_evidence(run)["checkpoints"][1]["scopes"][CURRENT_STAGE]=={"status":"failed","attempts":1}
    ready=later/CURRENT_STAGE;ready.mkdir();(ready/"evaluation.json").write_text("{}");write_ready(ready)
    assert scan_evidence(run)["latest_complete"][CURRENT_STAGE]["completed_updates"]==1000


def test_evidence_failures_are_recorded_rescheduled_and_never_raised():
    queue=EvidenceQueue();events=[]
    job=EvidenceJob(CURRENT_STAGE,"freeze","checkpoint",500,due_at=500)
    queue.add(job);queue.add(EvidenceJob(CURRENT_STAGE,"freeze","checkpoint",500))
    assert len(queue.jobs)==1
    def failing(_):raise RuntimeError("capture failed")
    hooks=(lambda:events.append("suspend") or "world",lambda state:events.append(("resume",state)),lambda j,e:events.append(("record",str(e))))
    results=drain_evidence(queue,500,failing,*hooks)
    assert [r[1] is not None for r in results]==[True] and events==["suspend",("record","capture failed"),("resume","world")]
    assert job.attempts==1 and job.due_at==510 and "capture failed" in job.last_error and queue.jobs==[job]
    events.clear();assert drain_evidence(queue,509,failing,*hooks)==[] and events==[]  # not due: the world is left alone
    drain_evidence(queue,510,failing,*hooks);assert (job.attempts,job.due_at)==(2,535)
    drain_evidence(queue,535,lambda _:None,*hooks);assert queue.jobs==[]
    assert [retry_delay(n) for n in (0,1,2,3,4,5,6,7,50)]==[10,10,25,50,100,250,500,500,500]
    queue.add(job);events.clear()
    def stop(_):raise KeyboardInterrupt("human stop")
    with pytest.raises(KeyboardInterrupt):drain_evidence(queue,10**6,stop,*hooks)
    assert events==["suspend"]  # a human stop leaves the world released so the caller saves and exits without a rebuild
    broken=lambda state:(_ for _ in ()).throw(RuntimeError("cannot rebuild"))
    with pytest.raises(RuntimeError):drain_evidence(queue,10**6,lambda _:None,hooks[0],broken,hooks[2])


def test_stage_handoff_starts_from_the_latest_checkpoint_and_certifies_only_the_tested_one():
    request={"from_level":0,"to_level":1,"certified":{"checkpoint_sha256":"A","stage_updates":10000,"evaluation_sha256":"E"}}
    lineage=dict(master_seed=7,next_episode=99,cargo_mass=8.,mission_distance=2.)
    later=stage_handoff(request,{"checkpoint":"later.pt","checkpoint_sha256":"B","stage_updates":12000,"level":0},lineage)
    assert later["start"]["relation"]=="later-than-certified" and later["start"]["certified"] is False and later["start"]["updates_after_certified"]==2000
    assert later["certified"]["checkpoint_sha256"]=="A"
    assert later["stage_counter"]=={"reset_to":0,"previous_stage_updates":12000,"actual_stage_updates":12000,"lost_policy_updates":0}
    assert later["lineage"]==lineage and stage_entry(later)["start_checkpoint_sha256"]=="B" and stage_entry(later)["certified_checkpoint_sha256"]=="A"
    # A crashed run's saved policy can embody fewer updates than the count it had reached: both are recorded, the lost ones explicitly.
    crashed=stage_handoff(request,{"checkpoint":"later.pt","checkpoint_sha256":"B","stage_updates":12000,"level":0,"actual_updates":12007},lineage)
    assert crashed["stage_counter"]=={"reset_to":0,"previous_stage_updates":12000,"actual_stage_updates":12007,"lost_policy_updates":7}
    assert stage_entry(crashed)["lost_policy_updates"]==7 and stage_entry(later)["lost_policy_updates"]==0
    # After a rollback the weights embody fewer updates than the count: the gap is the actual count minus the restored one, whatever caused it.
    rolled=stage_handoff(request,{"checkpoint":"later.pt","checkpoint_sha256":"B","stage_updates":12000,"level":0,"actual_updates":12010,"restored_updates":11990},lineage)
    assert rolled["stage_counter"]=={"reset_to":0,"previous_stage_updates":12000,"actual_stage_updates":12010,"lost_policy_updates":20}
    for bad in ({"actual_updates":11999},{"restored_updates":12001},{"restored_updates":-1},{"actual_updates":True},{"restored_updates":"1"}):
        with pytest.raises(ValueError):stage_handoff(request,{"checkpoint":"later.pt","checkpoint_sha256":"B","stage_updates":12000,"level":0,**bad},lineage)
    same=stage_handoff(request,{"checkpoint":"m.pt","checkpoint_sha256":"A","stage_updates":10000,"level":0},lineage)
    assert same["start"]["certified"] and same["start"]["relation"]=="same-as-certified"
    for bad in ({"stage_updates":9000,"checkpoint_sha256":"B","level":0},{"stage_updates":10000,"checkpoint_sha256":"B","level":0},
            {"stage_updates":12000,"checkpoint_sha256":"A","level":0},{"stage_updates":12000,"checkpoint_sha256":"B","level":1}):
        with pytest.raises(ValueError):stage_handoff(request,{"checkpoint":"x.pt",**bad},lineage)


def test_descent_requires_nested_continue_runs_without_a_rollback(tmp_path):
    root=tmp_path/"r1";mid=root/"continue-1";live=mid/"continue-2";live.mkdir(parents=True)
    other=tmp_path/"elsewhere";other.mkdir()
    write_json(mid/"lineage.json",{"operation":"continue"})
    assert descends(root,root,"train") and descends(root,mid,"continue") and descends(root,live,"continue")
    assert not descends(root,live,"correct") and not descends(root,other,"continue") and not descends(live,root,"continue")
    write_json(mid/"lineage.json",{"operation":"correct"});assert not descends(root,live,"continue")  # a rollback in between breaks the descent
    # Without a record, the folder name the CLI gave it (<operation>-<boundary>-<time>) still says how a run was started.
    (mid/"lineage.json").unlink();assert descends(root,live,"continue")
    write_json(mid/"manifest.json",{"operation":"correct"});assert not descends(root,live,"continue")  # a crashed run records it in its manifest
    (mid/"manifest.json").unlink()
    scratch=root/"scratch";(scratch/"continue-3").mkdir(parents=True)
    assert not descends(root,scratch/"continue-3","continue")  # a run of unknown origin in between is refused
    rolled=root/"correct-9-1";(rolled/"continue-9-2").mkdir(parents=True)
    assert not descends(root,rolled/"continue-9-2","continue")  # a rollback recognized by its name


def restart(folder,operation=None,**state):
    """A run folder as the pipeline leaves it (a state file; the operation only when it differs from the folder name)."""
    folder.mkdir(parents=True,exist_ok=True);write_json(folder/"state.json",{"status":"stopped",**state})
    if operation:write_json(folder/"manifest.json",{"operation":operation})
    return folder


def test_the_newest_same_stage_run_is_found_through_nested_restarts_and_a_rollback_is_named(tmp_path):
    root=restart(tmp_path/"r")
    assert same_stage_descendants(root)==[] and newest_same_stage_run(root)==(root,True)
    first=restart(root/"continue-500-100");inner=restart(first/"continue-700-200");restart(root/"stage-2-999")  # the next stage is not a descendant
    assert same_stage_descendants(root)==[first,inner] and newest_same_stage_run(root)==(inner,True)
    corrected=restart(root/"correct-800-300")  # the newest run restarted from a rollback: it does not continue the certified policy
    assert newest_same_stage_run(root)==(corrected,False)
    (corrected/"state.json").unlink()  # a folder that never wrote any state is not a run
    assert newest_same_stage_run(root)==(inner,True)
    assert lineage_runs(inner)==[inner.resolve(),first.resolve(),root.resolve()] and lineage_runs(tmp_path/"nowhere")==[]
    assert lineage_runs(restart(tmp_path/"fresh"))==[(tmp_path/"fresh").resolve()]


def frozen(run,count,scopes,level=0,smoke=False,ready=()):
    run.mkdir(parents=True,exist_ok=True);pt=run/f"model_{count}.pt";pt.write_bytes(b"policy %d"%count)
    write_json(run/f"model_{count}"/"freeze.json",dict(schema=SCHEMA,checkpoint_name=pt.name,checkpoint_sha256=digest(pt),completed_updates=count,level=level,
        scopes_due=list(scopes),smoke=smoke))
    for scope in ready:
        folder=run/f"model_{count}"/scope;folder.mkdir();(folder/"evaluation.json").write_text("{}");write_ready(folder,scope=scope)
    return pt


def test_pending_evidence_spans_the_same_stage_lineage_and_skips_other_stages_smoke_and_changed_files(tmp_path):
    parent=restart(tmp_path/"r1");child=restart(parent/"continue-1000-5")
    frozen(parent,500,[CURRENT_STAGE],ready=[CURRENT_STAGE])  # complete: nothing owed
    frozen(parent,1000,[CURRENT_STAGE,FULL_SWEEP],ready=[CURRENT_STAGE])  # only the sweep is owed
    frozen(parent,1500,[CURRENT_STAGE],level=1)  # another stage
    frozen(parent,2000,[CURRENT_STAGE],smoke=True)  # a verification run's checkpoint
    changed=frozen(parent,2500,[CURRENT_STAGE]);changed.write_bytes(b"not the frozen file anymore")
    frozen(child,1200,[CURRENT_STAGE])
    jobs=pending_evidence(lineage_runs(child),0)
    assert [(count,scope) for _,scope,_,count in jobs]==[(1000,FULL_SWEEP),(1200,CURRENT_STAGE)]  # oldest first, including an ancestor's
    freeze_path,scope,checkpoint,count=jobs[0]
    assert freeze_path==(parent/"model_1000"/"freeze.json").resolve() and checkpoint==(parent/"model_1000.pt").resolve()  # evidence goes to the checkpoint's own directory
    assert [(count,scope) for _,scope,_,count in pending_evidence([parent],0,smoke=True)]==[(2000,CURRENT_STAGE)]
    assert [(count,scope) for _,scope,_,count in pending_evidence([parent],1)]==[(1500,CURRENT_STAGE)]
    # The combined latest-complete spans the runs, and each entry names the run that owns it.
    folder=child/"model_1200"/CURRENT_STAGE;folder.mkdir();(folder/"evaluation.json").write_text("{}");write_ready(folder,scope=CURRENT_STAGE)
    latest=combined_latest([child,parent])
    assert latest[CURRENT_STAGE]["completed_updates"]==1200 and latest[CURRENT_STAGE]["run"]==str(child)
    assert latest[FULL_SWEEP] is None and combined_latest([parent])[CURRENT_STAGE]["completed_updates"]==1000


def crash_state(**changes):
    lineage=dict(level=1,cargo_mass=6.,mission_distance=2.,master_seed=7,recovery_attempts=2,next_episode=900,migration=None,stage_entry={"to_level":1},rollback=None)
    return {"status":"training","completed_updates":5,"level":1,"checkpoint":"/runs/x/model_4.pt","restored_policy_count":4,"lineage":lineage,**changes}


def test_crash_recovery_keeps_the_actual_count_and_records_the_lost_weight_updates():
    meta=crash_recovery(crash_state())
    assert (meta["start_completed"],meta["level"],meta["episode_start"],meta["seed"],meta["cargo_mass"],meta["distance"])==(5,1,900,7,6.,2.)
    assert meta["recovery_attempts"]==3 and meta["stage_entry"]=={"to_level":1} and meta["migration"] is None
    rollback=meta["rollback"]  # the durable policy is older than the count: that is recorded, never hidden or counted as progress
    assert (rollback["kind"],rollback["actual_count"],rollback["restored_policy_count"],rollback["lost_policy_updates"])==("crash-rollback",5,4,1)
    assert rollback["checkpoint"]=="/runs/x/model_4.pt" and rollback["recorded_status"]=="training"
    assert crash_recovery(crash_state(restored_policy_count=5))["rollback"] is None  # nothing was lost
    assert crash_recovery(crash_state(status="starting"))["rollback"]["kind"]=="crash-rollback"
    failed=crash_recovery(crash_state(status="awaiting_correction",bootstrap_failed=True))  # a start that failed before any update
    assert failed["rollback"]["kind"]=="bootstrap-rollback" and failed["start_completed"]==5
    assert crash_recovery(crash_state(status="awaiting_correction",bootstrap_failed=True,completed_updates=0,restored_policy_count=0))["rollback"] is None
    for broken in (crash_state(lineage=None),crash_state(checkpoint=None),crash_state(restored_policy_count=6),crash_state(restored_policy_count=-1),
            crash_state(level=0),crash_state(completed_updates=True),crash_state(restored_policy_count=None),
            crash_state(lineage={k:v for k,v in crash_state()["lineage"].items() if k!="next_episode"})):
        with pytest.raises(ValueError):crash_recovery(broken)
    # recovery_metadata needs no checkpoint infos for a crash: its own state is the authority.
    assert recovery_metadata(crash_state(),{})["start_completed"]==5
    for stopped in (crash_state(user_stopped=True),crash_state(status="stopped",status_before_user_stop="training")):
        with pytest.raises(ValueError):recovery_metadata(stopped,{})
        assert recovery_metadata(stopped,{},True)["rollback"]["lost_policy_updates"]==1  # a stamped crash stays a crash once a human resumes it
    with pytest.raises(ValueError):recovery_metadata(crash_state(),{},control={"action":"stop"})
    # A clean continuation keeps a rollback that an earlier restart recorded, so the weights' own count stays traceable.
    infos=dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=40,level=3,recovery_attempts=2,cargo_mass=6.,mission_distance=2.,
        next_episode=900,master_seed=7,rollback={"lost_policy_updates":3})
    assert recovery_metadata(dict(status="awaiting_correction",completed_updates=40,level=3),infos)["rollback"]=={"lost_policy_updates":3}


def test_a_stop_after_exit_is_a_human_stop_and_stamping_it_keeps_the_crash_status(tmp_path):
    state={"status":"training","completed_updates":5}
    assert not human_stop(state) and human_stop(state,{"action":"stop"}) and not human_stop(state,{"action":"promote"}) and not human_stop(state,"junk")
    assert human_stop({"status":"stopped"}) and human_stop({"user_stopped":True}) and human_stop({"stop_reason":"User requested safe stop"})
    write_json(tmp_path/"state.json",state)
    assert stamp_user_stop(tmp_path) is True
    stamped=read_json(tmp_path/"state.json")
    assert (stamped["status"],stamped["user_stopped"],stamped["status_before_user_stop"])==("stopped",True,"training") and "after the process ended" in stamped["stop_reason"]
    assert effective_status(stamped)=="training" and unfinished(stamped) and human_stop(stamped)
    assert stamp_user_stop(tmp_path) is False and read_json(tmp_path/"state.json")==stamped  # idempotent
    assert stamp_user_stop(tmp_path/"missing") is False
    assert effective_status({"status":"stopped"})=="stopped" and not unfinished({"status":"stopped"}) and unfinished({"status":"awaiting_correction","bootstrap_failed":True})


def test_a_consumed_handoff_names_its_child_and_only_a_child_without_progress_may_be_retried(tmp_path):
    run=tmp_path/"r";run.mkdir()
    handoff={"schema":SCHEMA,"kind":"stage-handoff","certified":{},"start":{}}
    assert handoff_consumer(run,handoff) is None
    first=run/"stage-2-1";first.mkdir()
    assert handoff_consumer(run,None)==first  # any stage child counts, even for a handoff written before consumed_by existed
    record=mark_consumed(run,handoff,first)
    assert read_json(run/"stage-handoff.json")["consumed_by"]==str(first) and "previous_consumers" not in record
    assert handoff_consumer(run,record)==first and not run_has_progress(first)
    write_json(first/"state.json",{"status":"training","completed_updates":0});assert not run_has_progress(first)  # started, never completed an update
    second=run/"stage-2-2";second.mkdir()
    again=mark_consumed(run,record,second)
    assert again["consumed_by"]==str(second) and again["previous_consumers"]==[str(first)]
    write_json(second/"state.json",{"status":"training","completed_updates":7});assert run_has_progress(second)
    nested=run/"stage-2-3";restart(nested/"continue-1-1");assert run_has_progress(nested)  # a restart inside the child is progress too


def test_a_promotion_stays_pending_until_resume_commits_it_and_a_user_unlock_survives():
    certified={"checkpoint_sha256":"A","stage_updates":10000,"evaluation_sha256":"E"}
    request={"from_level":1,"to_level":2,"certified":certified}
    user={"schema":SCHEMA,"unlocked_level":1,"requested_by":"user"}
    pending=curriculum_with_pending(user,request,"promotion-request.json")
    assert unlock_level(pending)==1 and pending["pending"]["to_level"]==2 and pending["pending"]["certified_evaluation_sha256"]=="E"  # nothing unlocked yet
    assert curriculum_with_pending(None,request,"p.json")["unlocked_level"]==0 and unlock_level(curriculum_with_pending(None,request,"p.json"))==0
    handoff=stage_handoff(request,{"checkpoint":"later.pt","checkpoint_sha256":"B","stage_updates":10200,"level":1},dict(master_seed=7,next_episode=99,cargo_mass=8.,mission_distance=2.))
    committed=curriculum_committed(pending,handoff,"stage-3-1","promotion-request.json")
    assert unlock_level(committed)==2 and committed["committed_by"]=="stage-3-1" and "pending" not in committed
    assert (committed["certified_checkpoint_sha256"],committed["start_checkpoint_sha256"])==("A","B")  # tested snapshot and started policy stay separate
    assert committed["previous"]["pending"]["to_level"]==2 and "previous" not in committed["previous"]
    assert unlock_level(curriculum_committed(None,handoff,"stage-3-1","p.json"))==2


def test_only_a_user_record_or_a_committed_full_sweep_promotion_unlocks_a_stage():
    unlocked=lambda **fields:unlock_level({"schema":SCHEMA,"unlocked_level":2,**fields})
    assert unlocked()==0  # historical records (such as 500-boundary unlocks) are no certificate
    assert unlocked(requested_by="user")==2
    full=dict(evidence_scope=FULL_SWEEP,certified_evaluation_sha256="E")
    assert unlocked(**full)==0  # a certificate that was never resumed unlocks nothing
    assert unlocked(**full,committed_by="stage-3-1")==2
    assert unlocked(evidence_scope=CURRENT_STAGE,certified_evaluation_sha256="E",committed_by="stage-3-1")==0  # 500-boundary evidence never certifies
    assert unlocked(evidence_scope=FULL_SWEEP,committed_by="stage-3-1")==0
    assert unlock_level({"schema":SCHEMA,"unlocked_level":0,"requested_by":"user"})==0
    for bad in (None,[],"1",{},{"unlocked_level":2,"requested_by":"user"},{"schema":"old","unlocked_level":2,"requested_by":"user"},
            {"schema":SCHEMA,"unlocked_level":9,"requested_by":"user"},{"schema":SCHEMA,"unlocked_level":-1,"requested_by":"user"},
            {"schema":SCHEMA,"unlocked_level":True,"requested_by":"user"},{"schema":SCHEMA,"unlocked_level":"2","requested_by":"user"}):
        assert unlock_level(bad)==0


def test_near_ground_success_requires_supported_stop_and_gentle_fold():
    sample=dict(distance=BRAKE_RADIUS/2,speed=0.,linear_speed=0.,previous_linear_speed=.03,angular_speed=0.,
        roll_deg=0.,pitch_deg=0.,feet_supported=4,body_contact=False,belly_force_n=0.,
        belly_contact_position=None,goal=[0.,0.,0.],min_hfe_abs=.4,min_kfe_abs=.8,cargo_lost=False,
        foot_positions_w=[[.55,.3,0.],[.55,-.3,0.],[-.55,.3,0.],[-.55,-.3,0.]],foot_contacts=[True]*4,foot_speeds_mps=[0.]*4,belly_clearance_m=.4,belly_bottom_position=[0.,0.,.4])
    state=DockingState()
    for _ in range(26):assert not state.update(sample,.02)
    assert state.phase=="lower"
    sample.update(body_contact=True,belly_force_n=100.,belly_contact_position=[.05,0.,0.],min_hfe_abs=1.4,min_kfe_abs=2.8,belly_clearance_m=.08,belly_bottom_position=[.05,0.,.08])
    for _ in range(51):state.update(sample,.02)
    assert state.phase=="done" and not state.failed
    assert not DockingState().update(sample,.02)  # Belly flop has no supported-stop history.
    # v6: a touchdown speed is recorded, not judged; a violent contact still fails through the contact force.
    for override in (dict(belly_contact_position=[1.,0.,0.]),dict(belly_force_n=2000.),dict(cargo_lost=True),dict(min_kfe_abs=.8)):
        failed=DockingState(phase="lower")
        assert not failed.update({**sample,**override},.02) and failed.failed
    sample.update(body_contact=False,belly_force_n=0.,belly_contact_position=None)
    state.update(sample,.02);assert state.held_s>1.  # Near-ground hold does not require pad contact.
    sample.update(belly_clearance_m=.2,belly_bottom_position=[.05,0.,.2])
    state.update(sample,.02);assert state.held_s==0.
    sample.update(belly_clearance_m=.08,belly_bottom_position=[.05,0.,.08])
    bounced={**sample,"body_contact":True,"belly_contact_recent":True,"recent_belly_contact_position":[.05,0.,0.]}
    safe=DockingState(phase="hold",held_s=.5)
    safe.update(bounced,.02);assert not safe.failed and .51<safe.held_s<.53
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
    base=dict(distance=BRAKE_RADIUS/2,speed=0.,linear_speed=0.,previous_linear_speed=.03,angular_speed=0.,roll_deg=0.,pitch_deg=0.,feet_supported=4,body_contact=False,belly_force_n=0.,belly_contact_position=None,goal=[0.,0.,0.],min_hfe_abs=.4,min_kfe_abs=.8,cargo_lost=False)
    base.update(foot_positions_w=[[.55,.3,0.],[.55,-.3,0.],[-.55,.3,0.],[-.55,-.3,0.]],foot_contacts=[True]*4,foot_speeds_mps=[0.]*4,belly_clearance_m=.4,belly_bottom_position=[0.,0.,.4])
    for step in range(80):
        good=base if step<26 else {**base,"body_contact":True,"belly_force_n":100.,"belly_contact_position":[.05,0.,0.],"min_hfe_abs":1.4,"min_kfe_abs":2.8,"belly_clearance_m":.08,"belly_bottom_position":[.05,0.,.08]}
        samples=[good,{**good,"distance":1.}]
        tensor={k:torch.tensor([v[k] for v in samples]) for k in ('distance','speed','linear_speed','previous_linear_speed','angular_speed','feet_supported','body_contact','belly_force_n','goal','min_hfe_abs','min_kfe_abs','cargo_lost','foot_positions_w','foot_contacts','foot_speeds_mps','belly_clearance_m','belly_bottom_position')}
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
