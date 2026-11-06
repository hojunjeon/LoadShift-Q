"""CPU checks of the continuous pipeline: loop, evidence scheduling, stage change, CLI routing and canonical frames.

The simulator, GL viewer and GPU are replaced by fakes, so these prove the orchestration contract only. Native behavior
(env rebuild around evidence, real clips, GUI) is exercised separately on the GPU.
"""
import hashlib
import json
import math
import os
import random
import shutil
import stat
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from loadshift_q.mission_speed import approach_deadline
from loadshift_q.training_gate import (SCHEMA,PIPELINE,CURRENT_STAGE,FULL_SWEEP,Schedule,digest,read_json,write_json,write_control,write_ready,
    mission_schedule,gate_scope,scan_evidence,unlock_level,curriculum_with_pending,scenario_seed)

def test_distill_done_rewarms_critic(workflow):
    """trainlog 133/134: a distillation recorded in stage 7 (start 2001) ends at stage 8's count and re-warms the critic once."""
    from loadshift_q import goal_reach
    t=SimpleNamespace(args=SimpleNamespace(task=goal_reach.TASK,level=7),completed=1002,distill={"start":2001,"teacher":"t.pt"},gamma_rewarm=False,gamma_rewarm_until=None)
    assert not workflow.Trainer.distill_active(t) and t.distill["done"] and t.gamma_rewarm and t.rewarm_updates==goal_reach.ONBOARD_REWARM_UPDATES
    s=SimpleNamespace(args=t.args,completed=1003,distill=dict(t.distill),gamma_rewarm=False,gamma_rewarm_until=None)
    assert not workflow.Trainer.distill_active(s) and not s.gamma_rewarm  # a record saved as done never re-warms again
    n=SimpleNamespace(args=t.args,completed=40,distill={"start":None,"teacher":"t.pt"},gamma_rewarm=False,gamma_rewarm_until=None)
    assert workflow.Trainer.distill_active(n) and n.distill["start"]==40 and n.distill["level"]==7 and not n.gamma_rewarm


@pytest.fixture
def workflow(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import delivery_workflow as module
    monkeypatch.setattr(module,"ROOT",tmp_path)
    monkeypatch.setattr(module,"_PROVENANCE",None)  # each test captures its own process-start provenance
    (tmp_path/"runs/delivery").mkdir(parents=True)
    return module

class FakeEnv:
    def __init__(self,folder):
        self.control=Path(folder)/"control.json";self.history=[];self.episode=0
        self.env=SimpleNamespace(stop_requested=False)

def fake_trainer(workflow,tmp_path,schedule,on_update=None,failures=None,interrupts=None,start=0,level=0,name="run",checkpoint=None,mode="train",rollback=None,source_run=None):
    """The real Trainer loop with only the GPU-bound methods replaced."""
    folder=tmp_path/name;folder.mkdir(parents=True,exist_ok=True)
    args=SimpleNamespace(level=level,seed=7,cargo_mass=8.,distance=2.,recovery_attempts=0,episode_start=0,start_completed=start,smoke_updates=0,
        learning_rate=.0001,mode=mode,checkpoint=None,gui=False,schedule=schedule,migration=None,stage_entry=None,rollback=rollback,source_run=source_run)
    log=SimpleNamespace(updates=0,generated=[],suspends=0,resumes=0,restores=0,states=[])
    failures=dict(failures or {});interrupts=set(interrupts or ())
    class Fake(workflow.Trainer):
        def prepare(self):
            self.source_hash="source";self.env=FakeEnv(self.folder);self.completed=self.window_from=start;self.init_durable(start)
        def update(self):
            log.updates+=1;n=self.completed+1
            assert log.updates<80,"the loop never stopped"
            self.env.episode+=3;self.env.history.extend({"arrived":False,"distance":2.,"update":n,"k":k} for k in range(3))
            if on_update:on_update(n,self)
            return {"loss":1.},0.,0.
        def snapshot_safe(self):pass
        def commit(self,*_):pass
        def restore(self):log.restores+=1
        def save_checkpoint(self,path,infos):
            torch.save({"iter":self.completed,"infos":infos,"actor_state_dict":{"w":torch.full((2,),float(self.completed))}},path)
        def stop_writer(self):pass
        def generate(self,job):
            key=(job.stage_updates,job.scope);log.generated.append((self.completed,)+key)
            self.publish_state(activity=f"evidence:{job.scope}@{job.stage_updates}");log.states.append(read_json(self.folder/"state.json"))
            target=Path(job.freeze).parent/job.scope;partial=workflow.fresh_partial(target);partial.mkdir(parents=True)
            (partial/"evaluation.json").write_text("{}")
            if failures.get(key,0)>0:
                failures[key]-=1;write_json(partial/"FAILED.json",{"error":"injected"});raise RuntimeError("injected capture failure")
            if key in interrupts:
                write_json(partial/"INTERRUPTED.json",{"reason":"stop"});raise KeyboardInterrupt("human stop")
            write_ready(partial,scope=job.scope,checkpoint_sha256=digest(job.checkpoint),freeze_sha256=digest(job.freeze));workflow.publish_evidence(partial,target)
        def suspend(self):
            log.suspends+=1;return "world"
        def resume(self,state):
            log.resumes+=1;assert state=="world"
        def close(self):pass
    return Fake(args,folder,checkpoint or tmp_path/"source.pt"),folder,log

def stop_at(update):
    def hook(n,trainer):
        if n==update:write_control(trainer.folder,"stop")
    return hook

def test_loop_continues_through_every_boundary_and_only_a_human_stop_ends_it(workflow,tmp_path):
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),stop_at(9))
    checkpoint,completed=trainer.run()
    assert (completed,log.updates,checkpoint)==(9,9,folder/"interrupt_9.pt")
    # Evidence appears at each boundary (the 4n boundaries add a full sweep) and learning goes on in between.
    assert log.generated==[(2,2,CURRENT_STAGE),(4,4,CURRENT_STAGE),(4,4,FULL_SWEEP),(6,6,CURRENT_STAGE),(8,8,CURRENT_STAGE),(8,8,FULL_SWEEP)]
    assert (log.suspends,log.resumes)==(4,4)
    state=read_json(folder/"state.json")
    assert (state["status"],state["user_stopped"],state["completed_updates"],state["counter_scope"],state["stage"])==("stopped",True,9,"stage",1)
    expected_pt={2,4,6,8}
    assert {int(p.stem.split("_")[1]) for p in folder.glob("model_*.pt")}==expected_pt
    for count in expected_pt:
        pt=folder/f"model_{count}.pt";freeze=read_json(folder/f"model_{count}"/"freeze.json")
        assert freeze["checkpoint_sha256"]==digest(pt) and freeze["completed_updates"]==count and freeze["frozen_by"]=="pipeline"
        assert not os.stat(pt).st_mode&stat.S_IWRITE  # the consumed checkpoint is read-only while training goes on
        saved=torch.load(pt,weights_only=True)
        assert saved["iter"]==count and saved["infos"]["completed_updates"]==count and saved["infos"]["counter_scope"]=="stage"
        for scope in freeze["scopes_due"]:
            assert (folder/f"model_{count}"/scope/"READY.json").is_file()
    assert read_json(folder/"model_4"/"freeze.json")["scopes_due"]==[CURRENT_STAGE,FULL_SWEEP]
    assert read_json(folder/"model_6"/"freeze.json")["scopes_due"]==[CURRENT_STAGE]
    # Episode history is written per window at boundaries and at the stop, once, never per update.
    windows=sorted((folder/"training-windows").glob("episodes-*.json"),key=lambda p:int(p.stem.split("-")[1]))
    assert [p.stem for p in windows]==["episodes-0-2","episodes-2-4","episodes-4-6","episodes-6-8","episodes-8-9"]
    written=[json.loads(p.read_text()) for p in windows]
    assert [len(w) for w in written]==[6,6,6,6,3] and [e["update"] for w in written for e in w]==[n for n in range(1,10) for _ in range(3)]
    assert read_json(folder/"model_4"/"freeze.json")["training_window"]["sha256"]==digest(windows[1])
    assert len(trainer.env.history)<=10
    index=read_json(folder/"evidence-index.json")
    assert index["latest_complete"][CURRENT_STAGE]["completed_updates"]==8 and index["latest_complete"][FULL_SWEEP]["completed_updates"]==8

def test_evidence_failure_is_recorded_and_retried_while_learning_continues(workflow,tmp_path):
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),stop_at(20),failures={(4,FULL_SWEEP):1})
    trainer.run()
    assert log.updates==20
    assert [(at,n) for at,n,scope in log.generated if scope==FULL_SWEEP and n==4]==[(4,4),(14,4)]  # retried 10 updates later
    entries=[json.loads(line) for line in (folder/"evidence-failures.jsonl").read_text().splitlines()]
    assert len(entries)==1 and entries[0]["scope"]==FULL_SWEEP and entries[0]["retry_at_update"]==14 and "injected" in entries[0]["error"]
    assert (folder/"model_4"/FULL_SWEEP/"READY.json").is_file()
    assert (folder/"model_4"/(FULL_SWEEP+".partial-1")/"FAILED.json").is_file()  # the failed attempt stays as a record
    assert read_json(folder/"state.json")["evidence_pending"]==[]
    assert read_json(folder/"model_4"/"freeze.json")["checkpoint_sha256"]==digest(folder/"model_4.pt")

def test_human_stop_during_evidence_saves_the_frozen_boundary_and_leaves_evidence_pending(workflow,tmp_path):
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),interrupts={(4,FULL_SWEEP)})
    checkpoint,completed=trainer.run()
    assert (completed,checkpoint,log.restores)==(4,folder/"model_4.pt",1)
    state=read_json(folder/"state.json")
    assert (state["status"],state["user_stopped"])==("stopped",True)
    assert [job["scope"] for job in state["evidence_pending"]]==[FULL_SWEEP]
    assert (folder/"model_4"/CURRENT_STAGE/"READY.json").is_file() and not (folder/"model_4"/FULL_SWEEP).exists()
    assert (log.suspends,log.resumes)==(2,1)  # the stop did not pay for a rebuild of the training world
    assert read_json(folder/"evidence-index.json")["checkpoints"][-1]["scopes"][FULL_SWEEP]["status"]=="interrupted"
    # Saving the stop must not rewrite the freeze record that finished evidence points at, nor add an empty window.
    ready=read_json(folder/"model_4"/CURRENT_STAGE/"READY.json")
    assert ready["freeze_sha256"]==digest(folder/"model_4"/"freeze.json") and read_json(folder/"model_4"/"freeze.json")["training_window"]["to_updates"]==4
    assert sorted(p.stem for p in (folder/"training-windows").glob("*.json"))==["episodes-0-2","episodes-2-4"]

def test_stop_at_a_boundary_freezes_it_and_the_next_start_generates_only_the_missing_evidence(workflow,tmp_path):
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),stop_at(4))
    checkpoint,completed=trainer.run()
    assert (checkpoint,completed)==(folder/"model_4.pt",4)
    assert [(n,scope) for _,n,scope in log.generated]==[(2,CURRENT_STAGE)]  # stopped before boundary 4 produced evidence
    assert read_json(folder/"model_4"/"freeze.json")["scopes_due"]==[CURRENT_STAGE,FULL_SWEEP]
    write_ready_scope=folder/"model_4"/CURRENT_STAGE;write_ready_scope.mkdir();(write_ready_scope/"evaluation.json").write_text("{}")
    write_ready(write_ready_scope,scope=CURRENT_STAGE)  # one scope had already finished before the stop
    child,child_folder,child_log=fake_trainer(workflow,tmp_path,Schedule(2,4),start=4,name="child",checkpoint=checkpoint,mode="continue")
    child.source_hash=digest(checkpoint);child.completed=4
    child.startup_evidence()
    assert [(n,scope) for _,n,scope in child_log.generated]==[(4,FULL_SWEEP)]
    starting=child_log.states[0]  # a crash while starting stays recoverable: the source checkpoint is the latest saved policy
    assert starting["status"]=="starting" and starting["checkpoint"]==str(checkpoint.resolve()) and starting["completed_updates"]==4
    assert read_json(child_folder/"state.json")["status"]=="starting"  # until the first update publishes training state
    assert (folder/"model_4"/FULL_SWEEP/"READY.json").is_file()  # written into the frozen checkpoint's own directory
    # Everything the lineage owed is complete now (and complete evidence is never redone): another restart generates nothing.
    other,_,other_log=fake_trainer(workflow,tmp_path,Schedule(2,4),start=4,name="other",checkpoint=checkpoint,mode="continue")
    other.source_hash=digest(checkpoint);other.startup_evidence()
    assert other_log.generated==[]
    later=folder/"model_6.pt";later.write_bytes(b"frozen later");write_json(folder/"model_6"/"freeze.json",dict(schema=SCHEMA,checkpoint_name=later.name,
        checkpoint_sha256=digest(later),completed_updates=6,level=0,scopes_due=[CURRENT_STAGE]))
    # A new stage (resume) or a fresh run (train) starts its own lineage: another run's frozen checkpoints are not its debt; a restart owes them.
    fresh,_,fresh_log=fake_trainer(workflow,tmp_path,Schedule(2,4),start=4,name="fresh",checkpoint=checkpoint,mode="resume")
    assert fresh.lineage_runs()==[];fresh.startup_evidence();assert fresh_log.generated==[]
    again,_,again_log=fake_trainer(workflow,tmp_path,Schedule(2,4),start=4,name="again",checkpoint=checkpoint,mode="continue")
    again.startup_evidence();assert [(n,scope) for _,n,scope in again_log.generated]==[(6,CURRENT_STAGE)]

def test_repair_handoff_saves_the_last_update_and_requests_correction(workflow,tmp_path):
    def repair(n,trainer):
        if n==3:write_control(trainer.folder,"repair")
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),repair)
    checkpoint,completed=trainer.run()
    state=read_json(folder/"state.json")
    assert (completed,checkpoint,state["status"],state["user_stopped"])==(3,folder/"interrupt_3.pt",\
        "awaiting_correction",False)
    assert not (folder/"stage-handoff.json").exists() and log.generated==[(2,2,CURRENT_STAGE)]

@pytest.mark.parametrize("error,status,human",[(ValueError("Nonfinite actor weights"),"awaiting_correction",False),(KeyboardInterrupt("GUI window closed"),"stopped",True)])
def test_errors_restore_the_last_completed_update_and_save_it(workflow,tmp_path,error,status,human):
    def boom(n,trainer):
        if n==5:raise error
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),boom)
    checkpoint,completed=trainer.run()
    assert (completed,checkpoint,log.restores)==(4,folder/"model_4.pt",1)  # update 5 never completed
    state=read_json(folder/"state.json")
    assert (state["status"],state["user_stopped"])==(status,human) and str(error) in state["stop_reason"]
    if not human:assert "ValueError" in state["error_traceback"]

def test_a_run_that_fails_before_any_update_does_not_forge_a_boundary_checkpoint(workflow,tmp_path):
    def boom(n,trainer):raise RuntimeError("environment rebuild failed")
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),boom,start=4,checkpoint=tmp_path/"model_4.pt")
    checkpoint,completed=trainer.run()
    assert (completed,checkpoint)==(4,folder/"interrupt_4.pt")  # count 4 was inherited, not trained here: no model_4.pt, no evidence
    assert not (folder/"model_4.pt").exists() and not (folder/"model_4").exists() and not (folder/"training-windows").exists()
    assert log.generated==[] and read_json(folder/"state.json")["status"]=="awaiting_correction"
    assert torch.load(checkpoint,weights_only=True)["infos"]["completed_updates"]==4

def test_promotion_ends_the_stage_only_when_valid_and_starts_from_the_latest_checkpoint(workflow,tmp_path):
    def certificate(folder,**changes):
        cert={"checkpoint_name":"model_4.pt","checkpoint_sha256":digest(folder/"model_4.pt"),"stage_updates":4,"evaluation_sha256":"E1"}
        return {"from_level":0,"to_level":1,"run":str(folder),"certified":cert,**changes}
    def requests(n,trainer):
        folder=trainer.folder
        if n==5:write_control(folder,"promote",request=certificate(folder,run=str(tmp_path/"another")))
        if n==7:write_control(folder,"promote",request=certificate(folder,certified={**certificate(folder)["certified"],"checkpoint_sha256":"0"*64,"evaluation_sha256":"E2"}))
        if n==9:write_control(folder,"promote",request=certificate(folder))
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),requests)
    checkpoint,completed=trainer.run()
    assert (completed,log.updates)==(9,9)  # the two invalid certificates never ended learning
    rejected=[json.loads(line) for line in (folder/"control-rejected.jsonl").read_text().splitlines()]
    assert [r["problem"] for r in rejected]==["certified policy is not an ancestor of this run's policy","certified checkpoint missing or changed"]
    state=read_json(folder/"state.json")
    assert (state["status"],state["stage_change"],state["user_stopped"])==("awaiting_stage_change",True,False)
    handoff=read_json(folder/"stage-handoff.json")
    assert checkpoint==folder/"interrupt_9.pt" and handoff["start"]["checkpoint"]==str(checkpoint.resolve())
    # The tested policy (update 4) certifies only itself; the next stage continues from the newest saved policy (update 9).
    assert handoff["certified"]["stage_updates"]==4 and handoff["certified"]["checkpoint_sha256"]==digest(folder/"model_4.pt")
    assert handoff["start"]["stage_updates"]==9 and handoff["start"]["certified"] is False and handoff["start"]["updates_after_certified"]==5
    assert handoff["stage_counter"]=={"reset_to":0,"previous_stage_updates":9,"actual_stage_updates":9,"lost_policy_updates":0}
    assert handoff["to_level"]==1 and handoff["rollback"] is None
    assert handoff["lineage"]=={"master_seed":7,"next_episode":28,"cargo_mass":8.,"mission_distance":2.}
    # The state of the ended run says the same, from state alone: durable checkpoint, its own count, lineage.
    assert (state["checkpoint"],state["checkpoint_completed_updates"],state["restored_policy_count"])==(str(checkpoint.resolve()),9,9)
    assert state["lineage"]["next_episode"]==28 and state["lineage"]["master_seed"]==7

def test_a_certificate_from_an_ancestor_run_reaches_the_live_continuation_but_not_a_rollback(workflow,tmp_path):
    parent=tmp_path/"r1";parent.mkdir();(parent/"model_4.pt").write_bytes(b"tested policy")
    cert={"checkpoint_name":"model_4.pt","checkpoint_sha256":digest(parent/"model_4.pt"),"stage_updates":4,"evaluation_sha256":"E1"}
    request={"from_level":0,"to_level":1,"run":str(parent),"certified":cert}
    def run(name,mode,stop=None):
        def hook(n,trainer):
            if n==6:write_control(trainer.folder,"promote",request=request)
            if n==stop:write_control(trainer.folder,"stop")
        trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),hook,start=4,name=name,mode=mode)
        trainer.run();return folder,read_json(folder/"state.json")
    folder,state=run("r1/continue-4-1","continue")
    assert (state["status"],state["completed_updates"])==("awaiting_stage_change",6)
    handoff=read_json(folder/"stage-handoff.json")
    # The tested snapshot (update 4, run r1) certifies only itself; the continuation's newer policy starts the next stage.
    assert handoff["certified"]["stage_updates"]==4 and handoff["start"]["stage_updates"]==6 and handoff["start"]["relation"]=="later-than-certified"
    assert Path(handoff["start"]["checkpoint"]).parent==folder
    mid=parent/"continue-4-9";mid.mkdir();write_json(mid/"lineage.json",{"operation":"continue"})
    folder,state=run("r1/continue-4-9/continue-6-1","continue");assert state["status"]=="awaiting_stage_change"  # nested continues keep the descent
    write_json(mid/"lineage.json",{"operation":"correct"})
    for name,mode in (("r1/continue-4-9/continue-6-2","continue"),("r1/correct-4-1","correct")):
        folder,state=run(name,mode,stop=9)  # a rollback between certificate and live policy: never applied, learning goes on
        assert (state["status"],state["completed_updates"])==("stopped",9) and not (folder/"stage-handoff.json").exists()
        assert "not an ancestor" in (folder/"control-rejected.jsonl").read_text()

def test_every_invalid_promotion_certificate_is_named_and_none_is_applied(workflow,tmp_path):
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4))
    trainer.prepare();trainer.completed=6
    (folder/"model_4.pt").write_bytes(b"policy")
    cert={"checkpoint_name":"model_4.pt","checkpoint_sha256":digest(folder/"model_4.pt"),"stage_updates":4,"evaluation_sha256":"E"}
    good={"from_level":0,"to_level":1,"run":str(folder),"certified":cert}
    assert trainer.promotion_problem(good) is None
    assert trainer.promotion_problem({**good,"from_level":1})=="promotion is for another stage"
    assert trainer.promotion_problem({**good,"to_level":2})=="promotion is for another stage"
    assert "ancestor" in trainer.promotion_problem({**good,"run":str(tmp_path/"other")})
    assert "missing or changed" in trainer.promotion_problem({**good,"certified":{**cert,"checkpoint_sha256":"0"*64}})
    assert "missing or changed" in trainer.promotion_problem({**good,"certified":{**cert,"checkpoint_name":"model_8.pt"}})
    assert "ahead" in trainer.promotion_problem({**good,"certified":{**cert,"stage_updates":7}})
    assert "ahead" in trainer.promotion_problem({**good,"certified":{**cert,"stage_updates":"4"}})
    assert trainer.promotion_problem({})=="promotion is for another stage"

class NoLock:
    """filelock stand-in: no other process holds the GPU, so every acquire succeeds."""
    def __init__(self,*_):pass
    def acquire(self,timeout=0):pass
    def release(self):pass

class BusyLock(NoLock):
    """filelock stand-in for a live pipeline process: the GPU lock is held elsewhere."""
    def acquire(self,timeout=0):
        import filelock
        raise filelock.Timeout("gpu.lock")

def run_cli(workflow,monkeypatch,*argv,busy=False):
    import filelock
    monkeypatch.setattr(filelock,"FileLock",BusyLock if busy else NoLock)
    monkeypatch.setattr(sys,"argv",["delivery_workflow.py",*argv])
    return workflow._main()

def last_json(capsys):
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])

def teacher_file(workflow,tmp_path,monkeypatch):
    path=tmp_path/"teacher.pt";path.write_bytes(b"teacher fixture");monkeypatch.setattr(workflow,"setup",lambda:path)
    return path

def curriculum_path(tmp_path):
    return tmp_path/"runs/delivery/curriculum-state.json"

def unlocked_curriculum(tmp_path,level):
    """A stage a human unlocked: the record that lets a level>0 run exist (promotions only count once a resume committed them)."""
    write_json(curriculum_path(tmp_path),{"schema":SCHEMA,"unlocked_level":level,"requested_by":"user"})

def promoted_run(tmp_path,human_stop=False,handoff=False,unlocked=0):
    """A promoted run whose process ended before writing its handoff: only the saved checkpoints and the request exist."""
    run=tmp_path/"runs/delivery/promoted";run.mkdir(parents=True)
    (run/"model_4.pt").write_bytes(b"certified policy")
    infos=dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=9,level=0,recovery_attempts=2,cargo_mass=6.,mission_distance=2.,
        next_episode=28,master_seed=7)
    torch.save({"infos":infos,"iter":9},run/"interrupt_9.pt")
    cert={"checkpoint_name":"model_4.pt","checkpoint_sha256":digest(run/"model_4.pt"),"stage_updates":4,"evaluation_sha256":"E1"}
    request={"kind":"promotion-request","from_level":0,"to_level":1,"run":str(run),"certified":cert}
    write_json(run/"promotion-request.json",request)
    write_json(run/"state.json",{"status":"stopped" if human_stop else "awaiting_stage_change","stage_change":True,"user_stopped":human_stop,
        "checkpoint":str(run/"interrupt_9.pt"),"completed_updates":9,"level":0})
    # What `promote` leaves behind: the unlock is pending, not granted.
    write_json(curriculum_path(tmp_path),curriculum_with_pending({"schema":SCHEMA,"unlocked_level":unlocked},request,run/"promotion-request.json"))
    return run

def test_resume_resets_only_the_stage_counter_and_carries_the_lineage(workflow,tmp_path,monkeypatch):
    run=promoted_run(tmp_path)
    teacher_file(workflow,tmp_path,monkeypatch)
    assert unlock_level(read_json(curriculum_path(tmp_path)))==0  # a pending promotion unlocks nothing
    seen={}
    def fake_train(args,folder,source,pretrained=False):
        seen.update(vars(args),source=source,pretrained=pretrained);write_json(folder/"state.json",{"status":"training"})
        return source,0
    monkeypatch.setattr(workflow,"train",fake_train)
    run_cli(workflow,monkeypatch,"resume","--run",str(run))
    assert (seen["level"],seen["start_completed"],seen["recovery_attempts"])==(1,0,0)  # stage counter and same-stage recovery count reset here only
    assert (seen["episode_start"],seen["seed"],seen["cargo_mass"],seen["distance"])==(28,7,6.,2.)
    assert seen["source"]==run/"interrupt_9.pt" and seen["pretrained"] is False
    assert seen["run"].parent==workflow.ROOT/"runs/delivery" and seen["run"].name.startswith("stage-2-")
    entry=seen["stage_entry"]
    assert entry["start_relation"]=="later-than-certified" and entry["certified_stage_updates"]==4 and entry["previous_stage_updates"]==9
    assert entry["certified_checkpoint_sha256"]==digest(run/"model_4.pt") and entry["start_checkpoint_sha256"]==digest(run/"interrupt_9.pt")
    handoff=read_json(run/"stage-handoff.json")
    assert handoff["start"]["updates_after_certified"]==5  # provenance written for the record
    assert (seen["schedule"].interval,seen["schedule"].sweep,seen["schedule"].smoke)==(500,500,False)
    # The handoff names the run that consumed it, and only now (valid handoff, child folder made) the unlock is committed.
    assert handoff["consumed_by"]==str(seen["run"])
    curriculum=read_json(curriculum_path(tmp_path))
    assert unlock_level(curriculum)==1 and curriculum["committed_by"]==str(seen["run"]) and "pending" not in curriculum
    assert curriculum["certified_checkpoint_sha256"]==digest(run/"model_4.pt") and curriculum["start_checkpoint_sha256"]==digest(run/"interrupt_9.pt")
    assert curriculum["certified_evaluation_sha256"]=="E1" and curriculum["evidence_scope"]==FULL_SWEEP

def test_resume_and_continue_respect_the_human_stop_and_a_pending_stage_change(workflow,tmp_path,monkeypatch):
    run=promoted_run(tmp_path,human_stop=True)
    teacher_file(workflow,tmp_path,monkeypatch)
    started=[]
    monkeypatch.setattr(workflow,"train",lambda args,folder,source,pretrained=False:(started.append(args.level),(source,0))[1])
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(run))
    assert started==[] and unlock_level(read_json(curriculum_path(tmp_path)))==0 and "consumed_by" not in (read_json(run/"stage-handoff.json") or {})
    run_cli(workflow,monkeypatch,"resume","--run",str(run),"--resume-user-stop")
    assert started==[1]
    state=read_json(run/"state.json");state.update(user_stopped=False,status="awaiting_stage_change");write_json(run/"state.json",state)
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"continue","--run",str(run))  # a promoted run is resumed, not continued
    assert started==[1]

def sweep_evidence(workflow,tmp_path,scope=FULL_SWEEP,count=10000,level=1):
    """Finished evidence of a frozen policy exactly as the pipeline lays it out, with real files and hashes."""
    run=tmp_path/"runs/delivery/promoted";run.mkdir(parents=True,exist_ok=True)
    pt=run/f"model_{count}.pt"
    torch.save({"iter":count,"infos":dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=count,level=level,cargo_mass=8.,
        mission_distance=2.,next_episode=5,master_seed=7)},pt)
    freeze_path=run/f"model_{count}"/"freeze.json"
    write_json(freeze_path,dict(schema=SCHEMA,kind="frozen-checkpoint",checkpoint_name=pt.name,checkpoint_sha256=digest(pt),completed_updates=count,level=level,
        scopes_due=[scope],run=str(run)))
    evidence=run/f"model_{count}"/scope;trials=[]
    for index,(round_index,stage) in enumerate(mission_schedule(scope,level)):
        trial=evidence/f"trial-{index}";trial.mkdir(parents=True)
        (trial/"mission-labeled.mp4").write_bytes(b"clip %d"%index);(trial/"timeseries.json").write_text("[]")
        trials.append(dict(round=round_index,seed=100+index,scenario=dict(level=stage,seed=100+index),video=f"trial-{index}/mission-labeled.mp4",
            video_sha256=digest(trial/"mission-labeled.mp4"),timeseries=f"trial-{index}/timeseries.json",timeseries_sha256=digest(trial/"timeseries.json"),
            success=True,fall=False,cargo_loss=False,final_distance=.1,max_tilt_deg=5.,duration_s=15.,recording=dict(complete=True),
            docking_required=True,docking_verified=True,hold_s=1.02,touchdown_speed=.04,docking_contract="belly-near-ground-v2",belly_clearance_m=.08,approach_time_s=4.,approach_deadline_s=approach_deadline(stage),speed_verified=True))
    report=dict(schema=SCHEMA,pipeline=PIPELINE,evidence_scope=scope,gate_scope=gate_scope(Schedule(),scope,count),checkpoint=str(pt),checkpoint_name=pt.name,
        checkpoint_sha256=digest(pt),freeze_sha256=digest(freeze_path),level=level,stage=level+1,baseline=False,trials=trials,completed_updates=count,
        counter_scope="stage",smoke=False,boundary_interval=500,sweep_interval=10000)
    report["evaluation_sha256"]=__import__("hashlib").sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()
    write_json(evidence/"evaluation.json",report)
    write_ready(evidence,scope=scope,checkpoint_sha256=report["checkpoint_sha256"])
    write_json(evidence/"visual-review.json",{"checkpoint_sha256":report["checkpoint_sha256"],"evaluation_sha256":report["evaluation_sha256"],"verdict":"pass",
        "reviewer":"agent","evidence":["full clips watched"]})
    return run,evidence,report

def test_review_and_promote_accept_the_reviewed_500_full_sweep(workflow,tmp_path,monkeypatch,capsys):
    run,evidence,report=sweep_evidence(workflow,tmp_path,count=500)
    unlocked_curriculum(tmp_path,1)
    write_control(run,"stop")  # a standing human stop must survive a promotion request
    run_cli(workflow,monkeypatch,"review","--run",str(evidence))
    gate=read_json(evidence/"gate.json")
    assert gate["passed"] is True and gate["scope"]==FULL_SWEEP and gate["promotion_eligible_scope"] and gate["evidence_verified"]
    capsys.readouterr()
    run_cli(workflow,monkeypatch,"promote","--run",str(run/"model_500"/FULL_SWEEP))
    printed=last_json(capsys)
    assert printed["passed"] is True and printed["target_run"]==printed["resume_run"]==str(run.resolve()) and printed["live_process"] is False
    assert printed["human_stop"] is True and printed["control_action"]=="stop" and printed["unlock"].startswith("pending")
    request=read_json(run/"promotion-request.json")
    assert request["from_level"]==1 and request["to_level"]==2 and request["run"]==str(run.resolve())
    assert request["certified"]["checkpoint_sha256"]==report["checkpoint_sha256"] and request["certified"]["evaluation_sha256"]==report["evaluation_sha256"]
    # Delivery is not an unlock: the stage stays locked until a valid handoff is resumed, and the human's own unlock is kept.
    curriculum=read_json(curriculum_path(tmp_path))
    assert curriculum["unlocked_level"]==1 and curriculum["requested_by"]=="user" and unlock_level(curriculum)==1
    assert curriculum["pending"]["to_level"]==2 and curriculum["pending"]["certified_evaluation_sha256"]==report["evaluation_sha256"]
    assert read_json(run/"control.json")["action"]=="stop"  # sticky human stop outranks the promotion request
    # Tampered evidence fails closed, and the gate is rewritten as failed.
    (evidence/"trial-0"/"mission-labeled.mp4").write_bytes(b"swapped clip")
    run_cli(workflow,monkeypatch,"review","--run",str(evidence))
    assert read_json(evidence/"gate.json")["passed"] is False
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"promote","--run",str(evidence))

def test_promote_reaches_the_live_continuation_and_resume_starts_from_its_latest_policy(workflow,tmp_path,monkeypatch,capsys):
    run,evidence,report=sweep_evidence(workflow,tmp_path)  # level 1 sweep at 10000, certified in the run that produced it
    live=run/"continue-10000-1";live.mkdir()  # a repair restart nested inside it kept learning meanwhile
    write_json(live/"manifest.json",{"operation":"continue"});write_json(live/"state.json",{"status":"training","level":1,"completed_updates":10200})
    write_json(tmp_path/"runs/delivery/active-run.json",{"run":str(live),"operation":"continue"})
    unlocked_curriculum(tmp_path,1)
    capsys.readouterr()
    run_cli(workflow,monkeypatch,"promote","--run",str(run/"model_10000"/FULL_SWEEP),busy=True)  # busy: the GPU lock is held by that live process
    printed=last_json(capsys)
    assert printed["target_run"]==printed["resume_run"]==str(live.resolve()) and printed["control_action"]=="promote"
    assert printed["live_process"] is True and printed["human_stop"] is False
    for folder in (run,live):assert read_json(folder/"promotion-request.json")["certified"]["stage_updates"]==10000
    assert read_json(live/"control.json")["action"]=="promote" and not (run/"control.json").exists()  # the process that can apply it is told
    assert unlock_level(read_json(curriculum_path(tmp_path)))==1  # nothing is unlocked by delivery alone
    # The live process applied the handoff and ended; its newest policy (not the tested 10000 snapshot) starts the next stage.
    infos=dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=10200,level=1,recovery_attempts=1,cargo_mass=8.,mission_distance=2.,
        next_episode=77,master_seed=7)
    torch.save({"infos":infos,"iter":10200},live/"interrupt_10200.pt")
    write_json(live/"state.json",{"status":"awaiting_stage_change","stage_change":True,"user_stopped":False,"level":1,"completed_updates":10200,
        "checkpoint":str(live/"interrupt_10200.pt")})
    teacher_file(workflow,tmp_path,monkeypatch)
    seen={}
    def fake_train(args,folder,source,pretrained=False):
        seen.update(vars(args),source=source);write_json(folder/"state.json",{"status":"training"});return source,0
    monkeypatch.setattr(workflow,"train",fake_train)
    write_json(run/"state.json",{"status":"awaiting_correction","completed_updates":10000,"level":1,"checkpoint":str(run/"model_10000.pt")})  # its older final save
    capsys.readouterr()
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(run))  # the certified ancestor was continued: never resume it
    assert not seen and str(live.resolve()) in capsys.readouterr().err  # the refusal names the run that holds the newer policy
    run_cli(workflow,monkeypatch,"resume","--run",printed["resume_run"])
    assert (seen["level"],seen["start_completed"],seen["recovery_attempts"],seen["episode_start"])==(2,0,0,77)
    assert seen["source"]==live/"interrupt_10200.pt" and seen["run"].parent==live.resolve()
    entry=seen["stage_entry"]
    assert (entry["certified_stage_updates"],entry["previous_stage_updates"],entry["start_relation"])==(10000,10200,"later-than-certified")
    assert entry["certified_checkpoint_sha256"]==report["checkpoint_sha256"]!=entry["start_checkpoint_sha256"]
    curriculum=read_json(curriculum_path(tmp_path))  # committed now, by the resumed stage run, naming the tested snapshot and the started policy separately
    assert unlock_level(curriculum)==2 and curriculum["committed_by"]==str(seen["run"])
    assert (curriculum["certified_checkpoint_sha256"],curriculum["start_checkpoint_sha256"])==(report["checkpoint_sha256"],entry["start_checkpoint_sha256"])
    assert read_json(live/"stage-handoff.json")["consumed_by"]==str(seen["run"])

def test_verify_is_a_read_only_integrity_check_and_a_mistyped_run_is_never_created(workflow,tmp_path,monkeypatch,capsys):
    run,evidence,report=sweep_evidence(workflow,tmp_path)
    run_cli(workflow,monkeypatch,"verify","--run",str(run))
    index=json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert index["latest_complete"][FULL_SWEEP]["completed_updates"]==10000
    with pytest.raises(SystemExit) as ok:run_cli(workflow,monkeypatch,"verify","--run",str(evidence))
    assert ok.value.code==0 and json.loads(capsys.readouterr().out.strip().splitlines()[-1])["complete"] is True
    before={p.name for p in evidence.rglob("*")}
    (evidence/"trial-1"/"mission-labeled.mp4").write_bytes(b"swapped clip")
    with pytest.raises(SystemExit) as bad:run_cli(workflow,monkeypatch,"verify","--run",str(evidence))
    result=json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert bad.value.code==1 and result["complete"] is False and "trial-1" in result["reason"] and {p.name for p in evidence.rglob("*")}==before
    run_cli(workflow,monkeypatch,"verify","--run",str(run))
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["checkpoints"][0]["scopes"][FULL_SWEEP]["status"]=="invalid"
    missing=tmp_path/"runs/delivery/typo-run"
    for mode in ("stop","repair","review","verify","promote","resume","continue"):
        with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,mode,"--run",str(missing))
    assert not missing.exists()

def fake_trial_factory(workflow,fail_on=None,interrupt_on=None):
    """Replaces only the simulator-bound mission; evaluate() itself (partial dirs, hashing, markers, publishing) runs for real."""
    def run_trial(local,trial,checkpoint,pretrained,baseline,round_index,abort=None):
        trial.mkdir(parents=True,exist_ok=False)
        if fail_on==trial.name:raise RuntimeError("video recorder failed")
        if interrupt_on==trial.name:raise KeyboardInterrupt("human stop")
        for name,data in (("mission_0000.mp4",b"raw "+trial.name.encode()),("mission-labeled.mp4",b"labeled "+trial.name.encode()),("timeseries.json",b"[]")):
            (trial/name).write_bytes(data)
        seed=workflow.scenario_seed(local.seed,0,"evaluation")
        return dict(seed=seed,round=round_index,success=True,fall=False,cargo_loss=False,final_distance=.1,max_tilt_deg=5.,duration_s=15.,
            scenario=dict(level=local.level,seed=seed),docking_required=True,docking_verified=True,hold_s=1.02,touchdown_speed=.04,
            approach_time_s=4.,approach_deadline_s=approach_deadline(local.level),speed_verified=True,
            video=f"{trial.name}/mission-labeled.mp4",video_sha256=digest(trial/"mission-labeled.mp4"),
            timeseries=f"{trial.name}/timeseries.json",timeseries_sha256=digest(trial/"timeseries.json"),recording=dict(complete=True))
    return run_trial

def frozen_checkpoint(tmp_path,count,level):
    run=tmp_path/"runs/delivery/run";run.mkdir(parents=True,exist_ok=True)
    pt=run/f"model_{count}.pt"
    torch.save({"iter":count,"infos":dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=count,level=level,cargo_mass=8.,
        mission_distance=2.,next_episode=5,master_seed=7)},pt)
    freeze_path=run/f"model_{count}"/"freeze.json"
    write_json(freeze_path,dict(schema=SCHEMA,kind="frozen-checkpoint",checkpoint_name=pt.name,checkpoint_sha256=digest(pt),completed_updates=count,level=level,
        scopes_due=[CURRENT_STAGE,FULL_SWEEP],run=str(run)))
    return run,pt,freeze_path

def evaluation_args(level):
    return SimpleNamespace(gui=True,level=level,seed=7,cargo_mass=8.,distance=2.,schedule=Schedule())

def test_evaluate_writes_complete_evidence_that_review_and_promote_accept(workflow,tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,"run_trial",fake_trial_factory(workflow))
    run,pt,freeze_path=frozen_checkpoint(tmp_path,10000,1)
    sweep=run/"model_10000"/FULL_SWEEP;current=run/"model_10000"/CURRENT_STAGE
    report=workflow.evaluate(evaluation_args(1),pt,sweep,scope=FULL_SWEEP,freeze_path=freeze_path,completed=10000)
    current_report=workflow.evaluate(evaluation_args(1),pt,current,scope=CURRENT_STAGE,freeze_path=freeze_path,completed=10000)
    assert not list((run/"model_10000").glob("*.partial-*")) and (sweep/"READY.json").is_file() and (current/"READY.json").is_file()
    assert [(t["round"],t["scenario"]["level"]) for t in report["trials"]]==[(0,0),(0,1),(1,0),(1,1)]  # stages 1..2, twice, in order
    assert [(t["round"],t["scenario"]["level"]) for t in current_report["trials"]]==[(0,1),(1,1)]  # the current stage only
    seeds=[t["seed"] for t in report["trials"]+current_report["trials"]]
    assert len(set(seeds))==6  # independent fresh seeds across missions and across both scopes of one checkpoint
    assert (report["gate_scope"],report["evidence_scope"],report["completed_updates"],report["counter_scope"])==(FULL_SWEEP,FULL_SWEEP,10000,"stage")
    assert current_report["gate_scope"]=="current-stage-evidence"
    assert report["checkpoint_sha256"]==digest(pt)==read_json(freeze_path)["checkpoint_sha256"] and report["freeze_sha256"]==digest(freeze_path)
    assert all(not Path(t["video"]).is_absolute() and (sweep/t["video"]).is_file() for t in report["trials"])  # relative: copies verify themselves
    ready=read_json(sweep/"READY.json");assert ready["evaluation_sha256"]==report["evaluation_sha256"] and ready["recording_complete"] is True and ready["missions"]==4
    assert "visual-review.json" not in {f["path"] for f in ready["files"]} and not (sweep/"WRITING.json").exists()
    review=read_json(sweep/"visual-review.json");assert review["verdict"]=="pending"  # the pipeline never judges
    review.update(verdict="pass",reviewer="agent",evidence=["watched every clip"]);write_json(sweep/"visual-review.json",review)
    unlocked_curriculum(tmp_path,1)
    run_cli(workflow,monkeypatch,"review","--run",str(sweep))
    assert read_json(sweep/"gate.json")["passed"] is True
    run_cli(workflow,monkeypatch,"promote","--run",str(sweep))
    assert read_json(run/"promotion-request.json")["certified"]["freeze_sha256"]==digest(freeze_path)
    # Evidence is never overwritten: a second attempt for a finished scope fails and leaves the published directory untouched.
    before=read_json(sweep/"READY.json")
    with pytest.raises(FileExistsError):workflow.evaluate(evaluation_args(1),pt,sweep,scope=FULL_SWEEP,freeze_path=freeze_path,completed=10000)
    assert read_json(sweep/"READY.json")==before and (run/"model_10000"/(FULL_SWEEP+".partial-1")/"FAILED.json").is_file()

def test_evaluate_failures_leave_only_marked_partial_directories(workflow,tmp_path,monkeypatch):
    run,pt,freeze_path=frozen_checkpoint(tmp_path,500,0)
    target=run/"model_500"/CURRENT_STAGE
    monkeypatch.setattr(workflow,"run_trial",fake_trial_factory(workflow,fail_on="trial-1"))
    with pytest.raises(RuntimeError):workflow.evaluate(evaluation_args(0),pt,target,scope=CURRENT_STAGE,freeze_path=freeze_path,completed=500)
    partial=run/"model_500"/(CURRENT_STAGE+".partial-1")
    failed=read_json(partial/"FAILED.json")
    assert not target.exists() and "video recorder failed" in failed["error"] and failed["missions_done"]==1
    assert (partial/"trial-0"/"mission-labeled.mp4").is_file() and not (partial/"READY.json").exists()  # kept as a record, never consumable
    monkeypatch.setattr(workflow,"run_trial",fake_trial_factory(workflow,interrupt_on="trial-0"))
    with pytest.raises(KeyboardInterrupt):workflow.evaluate(evaluation_args(0),pt,target,scope=CURRENT_STAGE,freeze_path=freeze_path,completed=500)
    assert read_json(run/"model_500"/(CURRENT_STAGE+".partial-2")/"INTERRUPTED.json")["missions_done"]==0
    monkeypatch.setattr(workflow,"run_trial",fake_trial_factory(workflow))
    with pytest.raises(KeyboardInterrupt):
        workflow.evaluate(evaluation_args(0),pt,target,scope=CURRENT_STAGE,freeze_path=freeze_path,completed=500,abort=lambda:True)
    assert not target.exists()  # a stop request is honored before the first mission
    with pytest.raises(ValueError):  # the freeze record must describe this exact file and count
        workflow.evaluate(evaluation_args(0),pt,target,scope=CURRENT_STAGE,freeze_path=freeze_path,completed=501)
    workflow.evaluate(evaluation_args(0),pt,target,scope=CURRENT_STAGE,freeze_path=freeze_path,completed=500)  # the retry gets its own fresh directory
    assert scan_evidence(run)["latest_complete"][CURRENT_STAGE]["completed_updates"]==500 and (target/"READY.json").is_file()

def test_current_stage_evidence_is_reviewable_but_never_promotes(workflow,tmp_path,monkeypatch):
    run,evidence,report=sweep_evidence(workflow,tmp_path,scope=CURRENT_STAGE,count=500,level=0)
    write_json(tmp_path/"runs/delivery/curriculum-state.json",{"schema":SCHEMA,"unlocked_level":0})
    run_cli(workflow,monkeypatch,"review","--run",str(run/"model_500"))  # a single evidence directory under the checkpoint is found
    gate=read_json(evidence/"gate.json")
    assert gate["passed"] is None and gate["scope"]==CURRENT_STAGE and gate["promotion_eligible_scope"] is False
    assert gate["metrics_and_review_pass"] is True and gate["evidence_verified"] is True
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"promote","--run",str(evidence))
    assert not (run/"promotion-request.json").exists() and not (run/"control.json").exists()

def test_smoke_runs_are_flagged_and_boundary_override_needs_a_smoke_run(workflow,tmp_path,monkeypatch):
    teacher=tmp_path/"teacher.pt";teacher.write_bytes(b"teacher fixture")
    monkeypatch.setattr(workflow,"setup",lambda:teacher)
    seen=[]
    monkeypatch.setattr(workflow,"train",lambda args,folder,source,pretrained=False:(seen.append(args.schedule),(source,0))[1])
    run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"smoke-a"),"--smoke-updates","3")
    run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"smoke-b"),"--smoke-updates","3","--smoke-boundary","1")
    run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"real"))
    assert seen==[Schedule(smoke=True),Schedule(1,2,smoke=True),Schedule()]
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"bad"),"--smoke-boundary","2")

def test_stop_and_repair_commands_record_priority_without_touching_training_state(workflow,tmp_path,monkeypatch):
    run=tmp_path/"runs/delivery/live";run.mkdir(parents=True)
    run_cli(workflow,monkeypatch,"repair","--run",str(run));assert read_json(run/"control.json")["action"]=="repair"
    run_cli(workflow,monkeypatch,"stop","--run",str(run));assert read_json(run/"control.json")["action"]=="stop"
    run_cli(workflow,monkeypatch,"repair","--run",str(run));assert read_json(run/"control.json")["action"]=="stop"
    assert not (run/"state.json").exists()

def test_recorder_frames_are_always_1280x720_and_gaps_are_counted(workflow):
    exact,resized=workflow.canonical_frame(np.full((720,1280,3),7,np.uint8))
    assert exact.shape==(720,1280,3) and not resized and int(exact[0,0,0])==7
    same_aspect,resized=workflow.canonical_frame(np.full((900,1600,3),9,np.uint8))
    assert same_aspect.shape==(720,1280,3) and resized and abs(int(same_aspect[0,0,0])-9)<=1 and abs(int(same_aspect[719,1279,2])-9)<=1
    tall,resized=workflow.canonical_frame(np.full((1000,500,4),200,np.uint8))  # RGBA, wrong aspect: letterboxed, not stretched
    assert tall.shape==(720,1280,3) and resized and tall[:,:100].max()==0 and abs(int(tall[360,640,0])-200)<=1
    for bad in (np.zeros((10,10),np.uint8),np.zeros((10,10,3),np.float32),np.zeros((0,10,3),np.uint8)):
        with pytest.raises(ValueError):workflow.canonical_frame(bad)
    frames=iter([np.zeros((720,1280,3),np.uint8),np.zeros((900,1600,3),np.uint8),None,np.zeros((600,800,3),np.uint8)])
    recorder=SimpleNamespace(_get_frame=lambda:next(frames))
    audit=workflow.install_canonical_frames(SimpleNamespace(video_recorders=[recorder]))
    out=[recorder._get_frame() for _ in range(4)]
    assert all(frame.shape==(720,1280,3) and frame.dtype==np.uint8 for frame in out)  # one clip, one frame size, full timeline
    assert (audit.captured,audit.resized,audit.missing)==(3,2,1) and audit.sizes=={"1280x720":1,"1600x900":1,"800x600":1}
    flagged=audit.summary(steps=8,stride=2,length=1200,video_frames=4,video_shape=(720,1280,3))
    assert flagged["complete"] is False and flagged["frames_missing"]==1 and flagged["frames_expected"]==4  # a substituted frame is never hidden
    clean=workflow.FrameAudit();clean.recorders=1;clean.captured=4
    assert clean.summary(8,2,1200,4,(720,1280,3))["complete"] is True
    assert clean.summary(8,2,1200,3,(720,1280,3))["complete"] is False  # timeline shorter than the mission
    assert clean.summary(8,2,1200,4,(900,1600,3))["complete"] is False  # clip not canonical
    assert clean.summary(5000,2,1200,600,(720,1280,3))["frames_expected"]==600  # a clip is capped at video_length steps
    first=workflow.FrameAudit();lost=SimpleNamespace(_get_frame=lambda:None);first.wrap(lost)
    assert lost._get_frame().shape==(720,1280,3) and first.missing==1 and first.summary(2,2,1200,1,(720,1280,3))["complete"] is False

def test_r6_a_clip_captured_entirely_at_the_wrong_framebuffer_size_is_incomplete(workflow):
    frames=iter([np.zeros((1659,2880,3),np.uint8)]*4);recorder=SimpleNamespace(_get_frame=lambda:next(frames))  # a maximized window: 2880x1659 on every frame
    audit=workflow.install_canonical_frames(SimpleNamespace(video_recorders=[recorder]))
    for _ in range(4):assert recorder._get_frame().shape==(720,1280,3)  # post-processing still yields a canonical file...
    summary=audit.summary(8,2,1200,4,(720,1280,3))
    assert summary["frames_resized"]==4 and summary["source_sizes"]=={"2880x1659":4} and summary["complete"] is False  # ...but never a complete recording

def test_evidence_is_published_atomically_and_never_overwritten(workflow,tmp_path):
    target=tmp_path/"model_500"/CURRENT_STAGE
    first=workflow.fresh_partial(target);first.mkdir(parents=True);(first/"a.txt").write_text("first")
    assert first.name==CURRENT_STAGE+".partial-1" and workflow.fresh_partial(target).name==CURRENT_STAGE+".partial-2"
    workflow.publish_evidence(first,target)
    assert not first.exists() and (target/"a.txt").read_text()=="first"
    second=workflow.fresh_partial(target);second.mkdir();(second/"a.txt").write_text("second")
    with pytest.raises(FileExistsError):workflow.publish_evidence(second,target)
    assert (target/"a.txt").read_text()=="first" and second.exists()  # the new attempt is kept, the published evidence is untouched
    empty=tmp_path/"empty-run";empty.mkdir();partial=workflow.fresh_partial(empty);partial.mkdir();(partial/"b.txt").write_text("b")
    workflow.publish_evidence(partial,empty)  # an empty pre-created folder (baseline runs) is replaced, not merged
    assert (empty/"b.txt").read_text()=="b"


# ---- Repair regressions (Opus review R1-R8) and the rules of the stage-change handoff: CLI level -------------------------------

def descendant(run,name,operation,count,status="awaiting_correction",level=1,**state):
    """A restart nested in `run` as the pipeline leaves it: a saved policy, its state and how it was started."""
    child=run/name;child.mkdir()
    infos=dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=count,level=level,recovery_attempts=1,cargo_mass=8.,mission_distance=2.,
        next_episode=77,master_seed=7)
    torch.save({"infos":infos,"iter":count},child/f"interrupt_{count}.pt")
    write_json(child/"manifest.json",{"operation":operation});write_json(child/"lineage.json",{"operation":operation})
    write_json(child/"state.json",{"status":status,"level":level,"completed_updates":count,"checkpoint":str(child/f"interrupt_{count}.pt"),**state})
    return child

def recording_train(workflow,monkeypatch,seen):
    """Replaces only the GPU run: every CLI decision before it is the real code."""
    def fake_train(args,folder,source,pretrained=False):
        seen.append(dict(vars(args),source=source,folder=folder,pretrained=pretrained));return source,0
    monkeypatch.setattr(workflow,"train",fake_train)

def test_r3_a_stop_written_after_the_run_exited_is_honored_by_continue_correct_and_resume(workflow,tmp_path,monkeypatch,capsys):
    def repaired(name):
        def hook(n,trainer):
            if n==3:write_control(trainer.folder,"repair")
        trainer,folder,_=fake_trainer(workflow,tmp_path,Schedule(2,4),hook,name=f"runs/delivery/{name}");trainer.run()
        assert read_json(folder/"state.json")["status"]=="awaiting_correction"
        return folder
    teacher=teacher_file(workflow,tmp_path,monkeypatch);seen=[]
    recording_train(workflow,monkeypatch,seen)
    # The process is gone (the GPU lock is free): the stop is written to control.json AND stamped on the state, keeping the crash status.
    gone=repaired("gone")
    run_cli(workflow,monkeypatch,"stop","--run",str(gone));printed=last_json(capsys)
    assert printed["action"]=="stop" and printed["state_stamped"] is True
    stamped=read_json(gone/"state.json")
    assert (stamped["status"],stamped["user_stopped"],stamped["status_before_user_stop"])==("stopped",True,"awaiting_correction")
    for mode,extra in (("continue",()),("correct",("--checkpoint",str(teacher)))):
        with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,mode,"--run",str(gone),*extra)
    assert seen==[]
    run_cli(workflow,monkeypatch,"continue","--run",str(gone),"--resume-user-stop")
    assert [s["start_completed"] for s in seen]==[3]
    # A stop sent while the process was still alive (the lock was held, so no stamp) is in control.json only, and that is enough.
    alive=repaired("alive")
    run_cli(workflow,monkeypatch,"stop","--run",str(alive),busy=True);printed=last_json(capsys)
    assert printed["state_stamped"] is False and read_json(alive/"state.json")["status"]=="awaiting_correction"
    for mode,extra in (("continue",()),("correct",("--checkpoint",str(teacher)))):
        with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,mode,"--run",str(alive),*extra)
    assert len(seen)==1
    run_cli(workflow,monkeypatch,"continue","--run",str(alive),"--resume-user-stop");assert len(seen)==2
    # The same holds for the stage change: a control-only stop on the promoted run keeps `resume` from consuming its handoff.
    run=promoted_run(tmp_path);write_control(run,"stop")
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(run))
    assert len(seen)==2 and unlock_level(read_json(curriculum_path(tmp_path)))==0 and not (run/"stage-handoff.json").exists()
    run_cli(workflow,monkeypatch,"resume","--run",str(run),"--resume-user-stop")
    assert len(seen)==3 and seen[-1]["start_completed"]==0 and seen[-1]["level"]==1

def test_r4_a_handoff_is_resumed_once_a_failed_start_may_be_retried_and_the_consumer_is_recorded(workflow,tmp_path,monkeypatch,capsys):
    run=promoted_run(tmp_path);teacher_file(workflow,tmp_path,monkeypatch);children=[]
    def fake_train(args,folder,source,pretrained=False):
        children.append((folder,args.start_completed))
        # The first start dies before its first update; the second makes real progress.
        write_json(folder/"state.json",{"status":"awaiting_correction","completed_updates":700 if len(children)==2 else 0,"level":1})
        return source,0
    monkeypatch.setattr(workflow,"train",fake_train)
    run_cli(workflow,monkeypatch,"resume","--run",str(run))
    first=children[0][0];handoff=read_json(run/"stage-handoff.json")
    assert handoff["consumed_by"]==str(first) and children[0][1]==0 and first.parent==run.resolve()
    assert unlock_level(read_json(curriculum_path(tmp_path)))==1 and read_json(curriculum_path(tmp_path))["committed_by"]==str(first)
    # The first stage run completed no update: resuming again is a retry, the earlier attempt stays listed.
    time.sleep(.01)
    run_cli(workflow,monkeypatch,"resume","--run",str(run))
    second=children[1][0];handoff=read_json(run/"stage-handoff.json")
    assert second!=first and handoff["consumed_by"]==str(second) and handoff["previous_consumers"]==[str(first)]
    assert read_json(curriculum_path(tmp_path))["committed_by"]==str(second)
    # The second stage run made progress: a third resume would reset a real stage counter, so it is refused, by either folder.
    capsys.readouterr();time.sleep(.01)
    for target in (run,second):
        with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(target))
        assert str(second) in capsys.readouterr().err
    assert len(children)==2 and read_json(run/"stage-handoff.json")["consumed_by"]==str(second)
    # The promoted stage is not continued either: its policy lives on in the stage run.
    state=read_json(run/"state.json");state.pop("stage_change");state["status"]="awaiting_correction";write_json(run/"state.json",state)
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"continue","--run",str(run))
    assert "promoted into" in capsys.readouterr().err and len(children)==2

def test_r5_train_checkpoint_accepts_only_the_official_teacher(workflow,tmp_path,monkeypatch):
    stopped=tmp_path/"runs/delivery/stopped";stopped.mkdir(parents=True);pt=stopped/"model_1500.pt"
    torch.save({"iter":1500,"infos":dict(schema=SCHEMA,counter_scope="stage",completed_updates=1500,level=0,cargo_mass=8.,mission_distance=2.,next_episode=9)},pt)
    write_json(stopped/"state.json",{"status":"stopped","user_stopped":True,"completed_updates":1500,"level":0,"checkpoint":str(pt)})
    unlocked_curriculum(tmp_path,1)  # the stage is unlocked: only the checkpoint is at issue
    teacher=teacher_file(workflow,tmp_path,monkeypatch);seen=[]
    recording_train(workflow,monkeypatch,seen)
    for extra in ((),("--stage","2")):
        with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"runs/delivery/fresh"),*extra,"--checkpoint",str(pt))
    assert seen==[] and not (tmp_path/"runs/delivery/active-run.json").exists()
    run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"runs/delivery/fresh2"),"--checkpoint",str(teacher))
    assert [(s["level"],s["start_completed"],s["migration"],s["stage_entry"],s["source"],s["pretrained"]) for s in seen]==[(0,None,None,None,teacher,True)]

def test_same_policy_hardware_benchmark_is_finite_experiment_only(workflow,tmp_path,monkeypatch):
    pt=tmp_path/'durable.pt'
    infos=dict(schema=SCHEMA,counter_scope='stage',completed_updates=5111,level=1,cargo_mass=8.,mission_distance=8.,master_seed=7,next_episode=901,
               learning_strategy={'version':'phase-bridge-v1'})
    torch.save({'iter':5111,'infos':infos},pt);teacher_file(workflow,tmp_path,monkeypatch);unlocked_curriculum(tmp_path,1)
    seen=[];recording_train(workflow,monkeypatch,seen)
    for extra,folder in (([],tmp_path/'runs/experiments/no-limit'),(['--smoke-updates','8'],tmp_path/'runs/delivery/invalid')):
        with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,'train','--run',str(folder),'--benchmark-checkpoint',str(pt),*extra)
    assert seen==[]
    run_cli(workflow,monkeypatch,'train','--run',str(tmp_path/'runs/experiments/finite'),'--benchmark-checkpoint',str(pt),'--smoke-updates','8','--num-envs','16384')
    actual=seen[0]
    assert (actual['start_completed'],actual['seed'],actual['episode_start'],actual['level'],actual['cargo_mass'],actual['distance'])==(5111,7,901,1,8.,8.)
    assert actual['source']==pt and not actual['pretrained'] and actual['schedule'].smoke
    assert actual['learning_strategy']=='phase-bridge-v1' and actual['num_envs']==16384
    assert actual['folder'].is_relative_to(tmp_path/'runs/experiments')
    assert not (tmp_path/'runs/delivery/active-run.json').exists()
    with pytest.raises(ValueError):workflow.benchmark_metadata({**infos,'smoke':True})
    with pytest.raises(ValueError):workflow.benchmark_metadata({**infos,'live_preview':True})


def test_r7_standalone_evaluation_of_a_frozen_checkpoint_writes_its_canonical_directory_and_verifies(workflow,tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(workflow,"run_trial",fake_trial_factory(workflow));teacher_file(workflow,tmp_path,monkeypatch)
    run,pt,freeze_path=frozen_checkpoint(tmp_path,10000,1);elsewhere=tmp_path/"runs/delivery/re-eval"
    run_cli(workflow,monkeypatch,"evaluate","--checkpoint",str(pt),"--run",str(elsewhere),"--scope",FULL_SWEEP,"--gui")
    sweep=run/"model_10000"/FULL_SWEEP
    assert (sweep/"READY.json").is_file() and not (elsewhere/FULL_SWEEP).exists()  # beside the checkpoint's freeze record, not under --run
    report=read_json(sweep/"evaluation.json")
    assert report["gate_scope"]==FULL_SWEEP and report["freeze_sha256"]==digest(freeze_path) and report["completed_updates"]==10000
    capsys.readouterr()
    with pytest.raises(SystemExit) as verified:run_cli(workflow,monkeypatch,"verify","--run",str(sweep))
    assert verified.value.code==0 and last_json(capsys)["complete"] is True
    review=read_json(sweep/"visual-review.json");review.update(verdict="pass",reviewer="agent",evidence=["watched every clip"]);write_json(sweep/"visual-review.json",review)
    unlocked_curriculum(tmp_path,1)
    run_cli(workflow,monkeypatch,"review","--run",str(sweep))
    gate=read_json(sweep/"gate.json");assert gate["passed"] is True and gate["evidence_verified"] is True  # it verifies, so it can promote
    # Complete evidence is never redone; the scopes that are still owed are generated into their own directories.
    before=read_json(sweep/"READY.json");capsys.readouterr()
    run_cli(workflow,monkeypatch,"evaluate","--checkpoint",str(pt),"--run",str(elsewhere),"--gui")
    assert read_json(sweep/"READY.json")==before and (run/"model_10000"/CURRENT_STAGE/"READY.json").is_file()
    assert not list((run/"model_10000").glob("*.partial-*")) and "skipped" in capsys.readouterr().out
    # A file that is not a frozen model_<N>.pt is diagnostic only, under --run, and can never certify anything.
    copy=run/"copy.pt";shutil.copy(pt,copy)
    run_cli(workflow,monkeypatch,"evaluate","--checkpoint",str(copy),"--run",str(elsewhere),"--scope",CURRENT_STAGE,"--gui")
    diagnostic=read_json(elsewhere/CURRENT_STAGE/"evaluation.json")
    assert diagnostic["gate_scope"]=="diagnostic" and diagnostic["freeze_sha256"] is None

def test_r8_promotion_reaches_a_stopped_newest_run_and_the_unlock_waits_for_the_resume(workflow,tmp_path,monkeypatch,capsys):
    run,evidence,report=sweep_evidence(workflow,tmp_path)
    child=descendant(run,"continue-10000-1","continue",10200)  # a repair restart that is not running
    write_json(tmp_path/"runs/delivery/active-run.json",{"run":str(child),"operation":"continue"})
    unlocked_curriculum(tmp_path,1);teacher_file(workflow,tmp_path,monkeypatch);seen=[]
    recording_train(workflow,monkeypatch,seen);capsys.readouterr()
    run_cli(workflow,monkeypatch,"promote","--run",str(evidence));printed=last_json(capsys)
    target=str(child.resolve())
    assert (printed["target_run"],printed["resume_run"],printed["live_process"],printed["human_stop"])==(target,target,False,False)
    for folder in (run,child):assert read_json(folder/"promotion-request.json")["certified"]["stage_updates"]==10000
    assert read_json(child/"control.json")["action"]=="promote"
    curriculum=read_json(curriculum_path(tmp_path))  # delivered, not unlocked
    assert unlock_level(curriculum)==1 and curriculum["pending"]["to_level"]==2 and curriculum["pending"]["certified_evaluation_sha256"]==report["evaluation_sha256"]
    capsys.readouterr()
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(run))  # the certified ancestor was continued
    assert seen==[] and target in capsys.readouterr().err
    run_cli(workflow,monkeypatch,"resume","--run",printed["resume_run"])
    (stage,)=seen
    assert (stage["level"],stage["start_completed"],stage["recovery_attempts"],stage["episode_start"])==(2,0,0,77)
    assert stage["source"]==(child/"interrupt_10200.pt").resolve() and stage["folder"].parent==child.resolve()
    entry=stage["stage_entry"]
    assert (entry["certified_stage_updates"],entry["previous_stage_updates"],entry["start_relation"])==(10000,10200,"later-than-certified")
    committed=read_json(curriculum_path(tmp_path))
    assert unlock_level(committed)==2 and committed["committed_by"]==str(stage["folder"]) and "pending" not in committed
    assert committed["certified_checkpoint_sha256"]==report["checkpoint_sha256"]!=committed["start_checkpoint_sha256"]
    assert read_json(child/"stage-handoff.json")["consumed_by"]==str(stage["folder"])
    # The stage is promoted now: the same evidence cannot deliver a second request.
    capsys.readouterr()
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"promote","--run",str(evidence))
    assert "already promoted" in capsys.readouterr().err and len(seen)==1

def test_promotion_honors_a_standing_human_stop_even_when_it_delivers(workflow,tmp_path,monkeypatch,capsys):
    run,evidence,report=sweep_evidence(workflow,tmp_path)
    child=descendant(run,"continue-10000-1","continue",10200);write_control(child,"stop")
    unlocked_curriculum(tmp_path,1);teacher_file(workflow,tmp_path,monkeypatch);seen=[]
    recording_train(workflow,monkeypatch,seen);capsys.readouterr()
    run_cli(workflow,monkeypatch,"promote","--run",str(evidence));printed=last_json(capsys)
    assert printed["human_stop"] is True and printed["control_action"]=="stop" and read_json(child/"control.json")["action"]=="stop"
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(child))
    assert seen==[] and unlock_level(read_json(curriculum_path(tmp_path)))==1 and "pending" in read_json(curriculum_path(tmp_path))
    run_cli(workflow,monkeypatch,"resume","--run",str(child),"--resume-user-stop")
    assert len(seen)==1 and unlock_level(read_json(curriculum_path(tmp_path)))==2

def test_promotion_without_a_deliverable_target_changes_nothing(workflow,tmp_path,monkeypatch,capsys):
    run,evidence,report=sweep_evidence(workflow,tmp_path)
    descendant(run,"continue-10000-1","continue",10200)
    rolled=descendant(run,"correct-10100-2","correct",10100)  # the newest run restarted from a rollback: it does not continue the certified policy
    unlocked_curriculum(tmp_path,1);before=curriculum_path(tmp_path).read_bytes();capsys.readouterr()
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"promote","--run",str(evidence))
    assert "rollback" in capsys.readouterr().err
    assert not (run/"promotion-request.json").exists() and not (rolled/"promotion-request.json").exists() and not (rolled/"control.json").exists()
    assert curriculum_path(tmp_path).read_bytes()==before  # the lock is never advanced before something can apply the request

def test_a_historical_unlock_is_not_a_certificate_for_a_new_sweep_or_a_stage_start(workflow,tmp_path,monkeypatch):
    run,evidence,report=sweep_evidence(workflow,tmp_path);teacher_file(workflow,tmp_path,monkeypatch);seen=[]
    recording_train(workflow,monkeypatch,seen)
    write_json(curriculum_path(tmp_path),{"schema":SCHEMA,"unlocked_level":1,"evidence_scope":CURRENT_STAGE,"certified_evaluation_sha256":"E500"})  # a 500-boundary era record
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"promote","--run",str(evidence))  # the stage-2 sweep needs stage 2 to be genuinely unlocked
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"runs/delivery/s2"),"--stage","2")
    assert seen==[] and not (run/"promotion-request.json").exists()
    write_json(curriculum_path(tmp_path),{"schema":SCHEMA,"unlocked_level":1,"evidence_scope":FULL_SWEEP,"certified_evaluation_sha256":"E",
        "committed_by":str(tmp_path/"runs/delivery/promoted/stage-2-1")})  # committed by a resumed full-sweep promotion
    run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"runs/delivery/s2"),"--stage","2");assert len(seen)==1 and seen[0]["level"]==1

def test_a_locked_stage_can_only_be_smoked_and_a_smoke_policy_never_seeds_production(workflow,tmp_path,monkeypatch,capsys):
    teacher=teacher_file(workflow,tmp_path,monkeypatch);seen=[];recording_train(workflow,monkeypatch,seen)
    pointer=tmp_path/"runs/delivery/active-run.json";write_json(pointer,{"run":"production","marker":1});pointer_bytes=pointer.read_bytes()
    stage2=("train","--stage","2","--run",str(tmp_path/"runs/delivery/smoke"))
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,*stage2,"--smoke-updates","3")  # locked, and the exception was not asked for
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,*stage2,"--smoke-allow-locked-stage")  # production: refused
    capsys.readouterr()
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"stop","--run",str(tmp_path),"--smoke-allow-locked-stage")
    assert "verification option" in capsys.readouterr().err and seen==[]
    run_cli(workflow,monkeypatch,*stage2,"--smoke-updates","3","--smoke-allow-locked-stage")
    (smoke,)=seen
    assert smoke["level"]==1 and smoke["schedule"].smoke is True and smoke["smoke_allow_locked_stage"] is True and smoke["smoke_updates"]==3
    assert pointer.read_bytes()==pointer_bytes and not curriculum_path(tmp_path).exists()  # neither the pointer nor the unlock state is touched
    # What a locked-stage smoke run saved can only seed another smoke run, never a production restart.
    run=tmp_path/"runs/delivery/smoke-saved";run.mkdir();pt=run/"interrupt_3.pt"
    torch.save({"iter":3,"infos":dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=3,level=1,cargo_mass=8.,mission_distance=2.,
        next_episode=9,master_seed=7,smoke=True)},pt)
    write_json(run/"state.json",{"status":"smoke_complete","completed_updates":3,"level":1,"checkpoint":str(pt)})
    capsys.readouterr()
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"continue","--run",str(run))
    assert "smoke run" in capsys.readouterr().err and len(seen)==1
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"correct","--run",str(run),"--checkpoint",str(teacher))  # a teacher rollback would still start the smoke run's locked stage as production
    assert "smoke run" in capsys.readouterr().err and len(seen)==1
    run_cli(workflow,monkeypatch,"continue","--run",str(run),"--smoke-updates","2");assert len(seen)==2 and seen[-1]["schedule"].smoke is True
    production=tmp_path/"runs/delivery/prod";production.mkdir();ppt=production/"interrupt_3.pt"
    torch.save({"iter":3,"infos":dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=3,level=0,cargo_mass=8.,mission_distance=2.,
        next_episode=9,master_seed=7)},ppt)
    write_json(production/"state.json",{"status":"awaiting_correction","completed_updates":3,"level":0,"checkpoint":str(ppt)})
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"correct","--run",str(production),"--checkpoint",str(pt))  # a smoke rollback target
    assert "smoke run" in capsys.readouterr().err and len(seen)==2

def test_correct_records_the_rollback_and_keeps_the_actual_count(workflow,tmp_path,monkeypatch):
    run=tmp_path/"runs/delivery/failed";run.mkdir(parents=True)
    def save(name,count,**extra):
        path=run/name;torch.save({"iter":count,"infos":dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=count,level=0,cargo_mass=8.,
            mission_distance=2.,next_episode=9,master_seed=7,**extra)},path);return path
    failed=save("interrupt_320.pt",320);older=save("model_200.pt",200);already=save("model_100.pt",100,rollback={"lost_policy_updates":30})
    write_json(run/"state.json",{"status":"awaiting_correction","completed_updates":320,"level":0,"checkpoint":str(failed)})
    teacher=teacher_file(workflow,tmp_path,monkeypatch);seen=[];recording_train(workflow,monkeypatch,seen)
    for checkpoint in (teacher,older,already,failed):run_cli(workflow,monkeypatch,"correct","--run",str(run),"--checkpoint",str(checkpoint));time.sleep(.002)
    assert [s["start_completed"] for s in seen]==[320,320,320,320]  # the completed count is never reset by a rollback
    rollbacks=[s["rollback"] for s in seen]
    assert [(r["kind"],r["restored_policy_count"],r["lost_policy_updates"],r["actual_count"]) for r in rollbacks[:3]]==[
        ("correct-rollback",0,320,320),("correct-rollback",200,120,320),("correct-rollback",70,250,320)]  # the weights' own count, not the file name
    assert rollbacks[1]["checkpoint"]==str(older) and rollbacks[3] is None  # restarting from the failed checkpoint itself loses nothing
    assert rollbacks[1]["checkpoint_stage_updates"]==200
    # 2026-10-29: the newest policy of a lineage that was rolled back earlier keeps that rollback; its lost updates are not a new rollback.
    carried={"kind":"correct-rollback","actual_count":250,"restored_policy_count":70,"lost_policy_updates":180,"checkpoint":"model_100.pt"}
    newest=torch.load(save("interrupt_320b.pt",320,rollback=carried),weights_only=False)["infos"]
    assert workflow.correct_rollback(run/"interrupt_320b.pt",newest,0,320)==carried

# ---- Repair regressions: the Trainer loop (evidence debt, crash state, late stop, pointer, provenance, startup failures) ----------

class Crash(BaseException):
    """A hard kill: nothing after it runs, so state.json stays exactly what the last publish left."""

def repaired_run(workflow,tmp_path,name="run"):
    """A run whose boundary-2 evidence failed once, then was repaired at update 5 (a non-boundary save)."""
    def hook(n,trainer):
        if n==5:write_control(trainer.folder,"repair")
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),hook,name=name,failures={(2,CURRENT_STAGE):1})
    checkpoint,done=trainer.run()
    assert done==5 and checkpoint==folder/"interrupt_5.pt"
    return folder,checkpoint

def test_r1_evidence_a_repaired_run_still_owed_is_generated_by_the_restart_into_the_checkpoints_own_directory(workflow,tmp_path):
    folder,checkpoint=repaired_run(workflow,tmp_path)
    assert [(j["stage_updates"],j["scope"]) for j in read_json(folder/"state.json")["evidence_pending"]]==[(2,CURRENT_STAGE)]
    assert not (folder/"model_2"/CURRENT_STAGE/"READY.json").exists() and (folder/"model_4"/FULL_SWEEP/"READY.json").is_file()
    child,child_folder,child_log=fake_trainer(workflow,tmp_path,Schedule(2,4),start=5,name="run/continue-500-1",checkpoint=checkpoint,mode="continue")
    child.source_hash=digest(checkpoint);child.completed=5
    child.startup_evidence()  # the source was saved at update 5, not at the boundary that owes the evidence
    assert [(n,scope) for _,n,scope in child_log.generated]==[(2,CURRENT_STAGE)]
    assert (folder/"model_2"/CURRENT_STAGE/"READY.json").is_file() and not (child_folder/"model_2").exists()  # the checkpoint's canonical directory
    assert (folder/"model_2"/(CURRENT_STAGE+".partial-1")/"FAILED.json").is_file()  # the failed attempt stays as a record
    assert read_json(folder/"evidence-index.json")["checkpoints"][0]["scopes"][CURRENT_STAGE]["status"]=="complete"  # the owner's index is refreshed
    index=read_json(child_folder/"evidence-index.json")
    assert index["lineage_runs"]==[str(folder.resolve())]
    latest=index["lineage_latest_complete"][FULL_SWEEP]  # the child's view is combined with the run it continues
    assert (latest["completed_updates"],latest["run"])==(4,str(folder.resolve())) and read_json(child_folder/"state.json")["evidence_pending"]==[]

def test_pending_evidence_is_found_through_nested_restarts_even_when_a_middle_restart_never_paid_it(workflow,tmp_path):
    folder,checkpoint=repaired_run(workflow,tmp_path,name="chain")
    middle,middle_folder,middle_log=fake_trainer(workflow,tmp_path,Schedule(2,4),stop_at(7),start=5,name="chain/continue-500-1",checkpoint=checkpoint,mode="continue")
    saved,done=middle.run()  # trains to 7 without paying the parent's debt and stops at a non-boundary count
    assert done==7 and saved==middle_folder/"interrupt_7.pt" and middle_log.generated==[(6,6,CURRENT_STAGE)]
    last,last_folder,last_log=fake_trainer(workflow,tmp_path,Schedule(2,4),start=7,name="chain/continue-500-1/continue-500-2",checkpoint=saved,mode="continue")
    last.source_hash=digest(saved);last.completed=7
    last.startup_evidence()
    assert [(n,scope) for _,n,scope in last_log.generated]==[(2,CURRENT_STAGE)]  # the grandparent's evidence, through the nested folders
    assert (folder/"model_2"/CURRENT_STAGE/"READY.json").is_file()
    assert read_json(last_folder/"evidence-index.json")["lineage_runs"]==[str(middle_folder.resolve()),str(folder.resolve())]

def test_r2_state_always_names_the_durable_checkpoint_and_a_hard_crash_recovers_with_the_actual_count(workflow,tmp_path,monkeypatch):
    seen={}
    def hook(n,trainer):
        if n in (2,5):seen[n]=read_json(trainer.folder/"state.json")
        if n==6:raise Crash("power loss")
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),hook,name="runs/delivery/crashed")
    with pytest.raises(Crash):trainer.run()
    source=tmp_path/"source.pt";model_4=(folder/"model_4.pt").resolve()
    first=seen[2]  # after update 1: nothing frozen yet, so the source checkpoint is the durable policy
    assert (first["status"],first["completed_updates"],first["checkpoint"],first["checkpoint_completed_updates"],first["restored_policy_count"])==("training",1,str(source.resolve()),0,0)
    second=seen[5]  # after the freeze at 4: the durable checkpoint and its own count move together
    assert (second["completed_updates"],second["checkpoint"],second["checkpoint_completed_updates"],second["restored_policy_count"])==(4,str(model_4),4,4)
    dead=read_json(folder/"state.json")  # the run was killed during update 6
    assert (dead["status"],dead["completed_updates"],dead["checkpoint"],dead["checkpoint_completed_updates"],dead["restored_policy_count"])==("training",5,str(model_4),4,4)
    assert dead["lineage"]=={"level":0,"cargo_mass":8.,"mission_distance":2.,"master_seed":7,"recovery_attempts":0,"next_episode":16,"migration":None,
        "stage_entry":None,"rollback":None} and dead["pid"]==os.getpid()
    teacher_file(workflow,tmp_path,monkeypatch);recovered=[];recording_train(workflow,monkeypatch,recovered)
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"continue","--run",str(folder),busy=True)  # a live source holds the GPU: never recovered underneath it
    assert recovered==[]
    run_cli(workflow,monkeypatch,"continue","--run",str(folder))
    (args,)=recovered
    assert (args["start_completed"],args["episode_start"],args["seed"],args["recovery_attempts"])==(5,16,7,1)  # the last recorded actual count, episode and seed
    rollback=args["rollback"]
    assert (rollback["kind"],rollback["actual_count"],rollback["restored_policy_count"],rollback["lost_policy_updates"])==("crash-rollback",5,4,1)
    assert args["source"]==model_4 and args["source_run"]==folder.resolve()
    # The restart trains on from count 5 with the older weights; its records keep both numbers apart, and the lost update stays named.
    child,child_folder,_=fake_trainer(workflow,tmp_path,Schedule(2,4),stop_at(7),start=5,name="runs/delivery/crashed/continue-500-1",checkpoint=model_4,mode="continue",
        rollback=rollback,source_run=folder)
    child.run()
    freeze=read_json(child_folder/"model_6"/"freeze.json")
    assert freeze["completed_updates"]==6 and freeze["rollback"]["lost_policy_updates"]==1
    assert torch.load(child_folder/"model_6.pt",weights_only=True)["infos"]["rollback"]["lost_policy_updates"]==1
    final=read_json(child_folder/"state.json")
    assert (final["completed_updates"],final["checkpoint_completed_updates"],final["restored_policy_count"])==(7,7,6)  # 7 actual, its weights embody 6
    assert final["lineage"]["rollback"]["lost_policy_updates"]==1 and final["rollback"]["kind"]=="crash-rollback"  # the heartbeat sees an applied correction at the top level
    assert read_json(folder/"state.json")["rollback"] is None and dead["rollback"] is None  # the crashed run itself applied none

def test_autosave_bounds_the_loss_of_a_hard_crash_between_boundaries(workflow,tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,"AUTOSAVE_INTERVAL",3)
    seen={}
    def hook(n,trainer):
        if n in (5,8):seen[n]=read_json(trainer.folder/"state.json")
        if n==11:raise Crash("windows update restart")
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(6,12),hook,name="runs/delivery/autosaved")
    with pytest.raises(Crash):trainer.run()
    autosave_3=(folder/"autosave_3.pt").resolve();autosave_9=(folder/"autosave_9.pt").resolve();model_6=(folder/"model_6"/"model_6.pt").resolve()
    assert (seen[5]["checkpoint"],seen[5]["checkpoint_completed_updates"],seen[5]["restored_policy_count"])==(str(autosave_3),3,3)
    assert (seen[8]["checkpoint"],seen[8]["checkpoint_completed_updates"])==(str(model_6),6)  # a boundary freeze is the durable file there, no autosave
    assert sorted(p.name for p in folder.glob("autosave_*.pt"))==["autosave_9.pt"] and model_6.is_file()  # one autosave kept, frozen files untouched
    saved=torch.load(autosave_9,weights_only=True);assert saved["iter"]==9 and saved["infos"]["completed_updates"]==9
    dead=read_json(folder/"state.json")
    assert (dead["status"],dead["completed_updates"],dead["checkpoint"],dead["checkpoint_completed_updates"],dead["restored_policy_count"])==("training",10,str(autosave_9),9,9)
    teacher_file(workflow,tmp_path,monkeypatch);recovered=[];recording_train(workflow,monkeypatch,recovered)
    run_cli(workflow,monkeypatch,"continue","--run",str(folder))
    (args,)=recovered
    rollback=args["rollback"]
    assert (args["start_completed"],rollback["kind"],rollback["restored_policy_count"],rollback["lost_policy_updates"])==(10,"crash-rollback",9,1)
    assert args["source"]==autosave_9  # one update lost instead of everything since the last boundary

def test_a_state_without_a_durable_checkpoint_is_refused_with_guidance_not_a_traceback(workflow,tmp_path,monkeypatch,capsys):
    old=tmp_path/"runs/delivery/old";old.mkdir(parents=True)
    write_json(old/"state.json",{"status":"training","completed_updates":3,"level":0})  # written by code that never recorded the checkpoint
    teacher_file(workflow,tmp_path,monkeypatch);seen=[];recording_train(workflow,monkeypatch,seen)
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"continue","--run",str(old))
    assert "no durable checkpoint" in capsys.readouterr().err and seen==[]

def stubbed_native(workflow,monkeypatch,fail=None):
    """The simulator and RSL-RL replaced by minimal stand-ins, so the real Trainer.prepare/run wiring executes on CPU."""
    monkeypatch.setattr(torch,"set_num_threads",lambda n:None)
    class Env:
        def __init__(self,args,folder):
            if fail is not None:raise fail
            self.control=Path(folder)/"control.json";self.history=[];self.episode=args.episode_start;self.env=SimpleNamespace(stop_requested=False)
            self.num_envs=4;self.device="cpu"
        def get_observations(self):return {"policy":torch.zeros(4,2)}
        def close(self):pass
    def runner(env,folder=None,learning_rate=3.e-4):
        made=SimpleNamespace(current_learning_iteration=0,cfg={"num_steps_per_env":2},get_inference_policy=lambda device:(lambda obs:None),
            alg=SimpleNamespace(optimizer=SimpleNamespace(param_groups=[{"lr":0.}]),learning_rate=0.,eval_mode=lambda:None,train_mode=lambda:None,save=lambda:{"w":1}),
            logger=SimpleNamespace(init_logging_writer=lambda:None,stop_logging_writer=lambda:None))
        made.save=lambda path,infos=None:torch.save({"iter":made.current_learning_iteration,"infos":infos},path)
        return made
    def load(runner,path,pretrained=False):
        if not pretrained:runner.current_learning_iteration=torch.load(path,weights_only=True)["iter"]
    monkeypatch.setattr(workflow,"EpisodeEnv",Env);monkeypatch.setattr(workflow,"runner_for",runner);monkeypatch.setattr(workflow,"load_policy",load)

def native_args(**changes):
    values=dict(level=0,seed=7,cargo_mass=8.,distance=2.,recovery_attempts=0,episode_start=None,start_completed=None,smoke_updates=0,learning_rate=.0001,
        mode="train",checkpoint=None,gui=False,schedule=Schedule(),migration=None,stage_entry=None,rollback=None,source_run=None)
    values.update(changes);return SimpleNamespace(**values)

def saved_policy(tmp_path,count=1500):
    path=tmp_path/"runs/delivery/old"/f"model_{count}.pt";path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"iter":count,"infos":dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=count,level=0,cargo_mass=8.,mission_distance=2.,
        next_episode=215955,master_seed=7)},path)
    return path

@pytest.mark.parametrize("start,existing,expected",[(6000,False,True),(6001,False,False),(6000,True,False),(6000,"sibling",False)])
def test_startup_validation_uses_the_restored_runner_before_collecting_observations(workflow,tmp_path,monkeypatch,start,existing,expected):
    stubbed_native(workflow,monkeypatch)
    source=saved_policy(tmp_path,start)
    run=tmp_path/"runs/delivery/recovery";run.mkdir()
    boundary=workflow.boundary_root(run,0,start);boundary.mkdir(parents=True,exist_ok=True)
    (boundary/f"model_{start}.pt").write_bytes(source.read_bytes())
    if existing:write_json((run if existing is True else run.parent/"earlier-run")/"validation-windows"/f"validation-{start}.json",{})
    restored={key:{"weight":torch.ones(1)} for key in ("actor_state_dict","critic_state_dict","optimizer_state_dict")}
    def load(runner,path,pretrained=False):
        assert path==source and not pretrained
        runner.current_learning_iteration=start
        runner.alg.save=lambda:restored
        return restored
    monkeypatch.setattr(workflow,"load_policy",load)
    monkeypatch.setattr(workflow.Trainer,"write_manifest",lambda self:None)
    monkeypatch.setattr(workflow.goal_reach,"DOCK_SKILL",True)
    calls=[]
    def validate(trainer,completed):
        assert completed==start==trainer.completed==trainer.runner.current_learning_iteration
        assert read_json(run/"startup-preservation.json")["exact_tensor_and_optimizer_checks"]==dict.fromkeys(restored,True)
        trainer.runner.get_inference_policy(trainer.env.device)
        trainer.env.get_observations=lambda:{"rebuilt":True}
        calls.append(completed)
    monkeypatch.setattr(workflow.Trainer,"validate",validate)
    trainer=workflow.Trainer(native_args(task=workflow.goal_reach.TASK,start_completed=start,mode="continue"),run,source)
    trainer.prepare()
    assert calls==([start] if expected else [])
    if expected:assert trainer.obs=={"rebuilt":True}
    assert trainer.safe_state.keys()==restored.keys()

def test_prepare_publishes_the_pointer_only_for_production_and_records_the_captured_provenance(workflow,tmp_path,monkeypatch):
    stubbed_native(workflow,monkeypatch);source=saved_policy(tmp_path)
    pointer=tmp_path/"runs/delivery/active-run.json";captured=workflow.provenance()
    production=tmp_path/"runs/delivery/production";production.mkdir()
    trainer=workflow.Trainer(native_args(start_completed=1500,episode_start=215955,mode="continue"),production,source);trainer.prepare()
    published=read_json(pointer)
    assert published["run"]==str(production.resolve()) and published["operation"]=="continue" and published["pid"]==os.getpid()
    assert (trainer.completed,trainer.window_from)==(1500,1500) and trainer.runner.alg.learning_rate==.0001
    durable=trainer.durable_fields()  # the source is the durable policy until the first freeze, with its own count
    assert (durable["checkpoint"],durable["checkpoint_completed_updates"],durable["restored_policy_count"])==(str(source.resolve()),1500,1500)
    assert durable["lineage"]["level"]==0 and durable["lineage"]["master_seed"]==7 and durable["checkpoint_sha256"]==digest(source)
    manifest=read_json(production/"manifest.json")
    assert manifest["code_sha256"]==captured["code"] and manifest["profile_sha256"]==captured["profile_sha256"] and manifest["frozen_profile"]==captured["profile"]
    assert manifest["asset_sha256"]==captured["asset_sha256"] and manifest["code_drift"]=={} and "process start" in manifest["code_sha256_meaning"]
    assert (manifest["start_completed"],manifest["source_checkpoint_sha256"],manifest["rollback"],manifest["locked_stage_smoke"])==(1500,digest(source),None,False)
    # A smoke run (and so any resource probe) neither writes nor refreshes the production pointer, with or without the locked-stage exception.
    before=pointer.read_bytes()
    for name,allow in (("smoke",False),("smoke-locked",True)):
        folder=tmp_path/f"runs/delivery/{name}";folder.mkdir()
        smoke=workflow.Trainer(native_args(start_completed=1500,episode_start=215955,mode="continue",schedule=Schedule(2,4,smoke=True),smoke_updates=3,
            smoke_allow_locked_stage=allow),folder,source);smoke.prepare();smoke.refresh_index();smoke.finish(("limit","smoke"))
        assert pointer.read_bytes()==before
        assert read_json(folder/"manifest.json")["locked_stage_smoke"] is allow and read_json(folder/"state.json")["status"]=="smoke_complete"

def test_m5_a_failed_start_leaves_a_recoverable_state_naming_its_source_and_count(workflow,tmp_path,monkeypatch,capsys):
    source=saved_policy(tmp_path);folder=tmp_path/"runs/delivery/failed";folder.mkdir()
    stubbed_native(workflow,monkeypatch,fail=RuntimeError("physics audit failed: stale asset"))
    with pytest.raises(RuntimeError):workflow.train(native_args(start_completed=1500,episode_start=215955,recovery_attempts=4,mode="continue"),folder,source,False)
    state=read_json(folder/"state.json")
    assert (state["status"],state["bootstrap_failed"],state["user_stopped"],state["completed_updates"])==("awaiting_correction",True,False,1500)
    assert state["checkpoint"]==str(source.resolve()) and (state["checkpoint_completed_updates"],state["restored_policy_count"])==(1500,1500)
    assert "physics audit failed" in state["stop_reason"] and "RuntimeError" in state["error_traceback"]
    assert (state["lineage"]["next_episode"],state["lineage"]["recovery_attempts"])==(215955,4)
    teacher_file(workflow,tmp_path,monkeypatch);seen=[];recording_train(workflow,monkeypatch,seen)
    run_cli(workflow,monkeypatch,"continue","--run",str(folder))  # recoverable from state alone: the same count, episode and seed
    (args,)=seen
    assert (args["start_completed"],args["episode_start"],args["seed"],args["recovery_attempts"],args["rollback"])==(1500,215955,7,5,None)
    assert args["source"]==source.resolve()
    # A human stop while starting is not an error: it is recorded as the stop it is, with the same source and count.
    stopped=tmp_path/"runs/delivery/stopped-start";stopped.mkdir()
    stubbed_native(workflow,monkeypatch,fail=KeyboardInterrupt("window closed"))
    checkpoint,completed=workflow.Trainer(native_args(start_completed=1500,episode_start=215955,mode="continue"),stopped,source,False).run()  # not train(): that is the recorder above
    state=read_json(stopped/"state.json")
    assert (checkpoint,completed)==(source,1500) and (state["status"],state["user_stopped"],state["checkpoint"])==("stopped",True,str(source.resolve()))
    capsys.readouterr()
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"continue","--run",str(stopped))
    assert "explicit user resume" in capsys.readouterr().err

def test_a_late_stop_wins_and_the_validated_promotion_is_kept_in_memory(workflow,tmp_path):
    def certificate(folder):
        cert={"checkpoint_name":"model_4.pt","checkpoint_sha256":digest(folder/"model_4.pt"),"stage_updates":4,"evaluation_sha256":"E1"}
        return {"from_level":0,"to_level":1,"run":str(folder),"certified":cert}
    def promote_at_5(n,trainer):
        if n==5:write_control(trainer.folder,"promote",request=certificate(trainer.folder))
    # A stop arrives between the last poll and the final save: the human stop outranks the validated promotion.
    racing,folder,_=fake_trainer(workflow,tmp_path,Schedule(2,4),promote_at_5,name="late-stop")
    original=racing.finish
    racing.finish=lambda stop,trace=None:(write_control(racing.folder,"stop"),original(stop,trace))[1]
    racing.run()
    state=read_json(folder/"state.json")
    assert (state["status"],state["user_stopped"],state["stage_change"])==("stopped",True,False) and "while the run was ending" in state["stop_reason"]
    assert not (folder/"stage-handoff.json").exists() and read_json(folder/"control.json")["action"]=="stop"
    # The control file is gone by then (rewritten, rotated, deleted): the request validated at the poll is applied from memory, not re-read.
    vanishing,folder,_=fake_trainer(workflow,tmp_path,Schedule(2,4),promote_at_5,name="vanished-request")
    original=vanishing.finish
    vanishing.finish=lambda stop,trace=None:((vanishing.folder/"control.json").unlink(),original(stop,trace))[1]
    vanishing.run()
    state=read_json(folder/"state.json");handoff=read_json(folder/"stage-handoff.json")
    assert (state["status"],state["stage_change"],state["user_stopped"])==("awaiting_stage_change",True,False)
    assert handoff["start"]["stage_updates"]==5 and handoff["certified"]["stage_updates"]==4 and handoff["to_level"]==1

def test_smoke_runs_never_refresh_the_production_pointer_but_production_runs_do(workflow,tmp_path):
    pointer=tmp_path/"runs/delivery/active-run.json";outcomes={}
    for smoke in (True,False):
        trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4,smoke=smoke),stop_at(5),name=f"run-{smoke}")
        write_json(pointer,{"schema":SCHEMA,"run":str(folder.resolve()),"pid":123,"marker":"production"})
        before=pointer.read_bytes();trainer.run();outcomes[smoke]=(before,pointer.read_bytes())
    assert outcomes[True][0]==outcomes[True][1]  # the pointer names this very run and was still left alone
    refreshed=json.loads(outcomes[False][1])
    assert refreshed["marker"]=="production" and refreshed["evidence_index"].endswith("evidence-index.json")
    assert refreshed["latest_complete"][CURRENT_STAGE]["completed_updates"]==4 and refreshed["latest_complete"][FULL_SWEEP]["completed_updates"]==4

def test_provenance_is_captured_once_and_later_disk_edits_are_reported_as_drift_not_as_the_running_code(workflow,tmp_path):
    for name in workflow.CODE_FILES:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(f"# {name} as the process started it\n")
    start=workflow.provenance();hashes=dict(start["code"])
    assert set(hashes)==set(workflow.CODE_FILES) and all(hashes.values()) and start["asset_sha256"] is None
    assert "src/loadshift_q/terrain_lookup.py" in hashes and workflow.provenance_drift()=={}
    edited=workflow.CODE_FILES[1];(tmp_path/edited).write_text("# edited after the process started\n")
    asset=tmp_path/"assets/generated/anymal_c_box.usda";asset.parent.mkdir(parents=True);asset.write_text("usda")
    assert workflow.provenance() is start and workflow.code_hashes()==hashes  # what ran, not what is on disk now
    drift=workflow.provenance_drift()
    assert set(drift)=={edited,"asset_sha256"}
    assert drift[edited]=={"at_process_start":hashes[edited],"on_disk_now":digest(tmp_path/edited)}
    assert drift["asset_sha256"]=={"at_process_start":None,"on_disk_now":digest(asset)}
    trainer,folder,_=fake_trainer(workflow,tmp_path,Schedule(2,4),stop_at(3),name="after-edit");trainer.run()
    freeze=read_json(folder/"model_2"/"freeze.json")  # every later record carries the captured hashes and names the drift beside them
    assert freeze["code_sha256"]==hashes and set(freeze["code_drift"])=={edited,"asset_sha256"} and freeze["asset_sha256"] is None
    assert freeze["profile_sha256"]==start["profile_sha256"]
    saved=torch.load(folder/"model_2.pt",weights_only=True)["infos"]
    assert saved["asset_sha256"] is None and saved["profile_sha256"]==start["profile_sha256"] and saved["frozen_profile"]==start["profile"]
    assert workflow.provenance(refresh=True) is not start  # only an explicit refresh recaptures

# ---- Native contract on CPU: fixed 1280x720 recording, the window pin, the synchronous rough batch and the goal heights ----------

ROW=dict(time_s=.02,dock_phase="approach",arrived=False,cargo_lost=False,roll_deg=1.,pitch_deg=2.,distance=1.5,unsafe_body_contact=False,docking_required=True,
    docking_verified=False,hold_s=0.,touchdown_speed=0.,cargo_relative=[0.,0.,0.],approach_time_s=3.,approach_deadline_s=8.,speed_verified=None)
FINAL={**ROW,"dock_phase":"done","arrived":True,"distance":.1,"docking_verified":True,"hold_s":1.02,"touchdown_speed":.04,"approach_time_s":4.2,"speed_verified":True}

def recorded_mission(workflow,monkeypatch,source_size=(1280,720),missing=0,video_frames=4,steps=8,final=FINAL,script=None):
    """Replaces only the simulator, the GL window and the video encoder: run_trial's own recording audit, files and failure handling run for real.
    `script` gives the snapshot of each step (the final step still comes from `final`)."""
    import imageio.v2 as iio
    class Mission:
        def __init__(self,local,trial,baseline=False,record_dir=None):
            self.trial=Path(trial);self.history=[];self.steps=0;self.device="cpu"
            self.scenario={"episode":0,"seed":workflow.scenario_seed(local.seed,0,"evaluation"),"level":local.level,"family":"flat","terrain_sha256":"flat-plane"}
            snapshot=lambda:dict(script[self.steps-1] if script else ROW)
            terms=SimpleNamespace(active_terms=["time_out","base_contact"],get_term=lambda name:torch.tensor([name=="base_contact"]))
            self.env=SimpleNamespace(camera_mode="overview",stop_requested=False,snapshot=snapshot,_camera=lambda:None,
                action_manager=SimpleNamespace(action=torch.full((1,12),.5)),termination_manager=terms)
            frames=steps//2;width,height=source_size
            self.audit=workflow.FrameAudit();self.audit.recorders=1;self.audit.window={"framebuffer":[width,height]}
            self.audit.sizes={f"{width}x{height}":frames-missing};self.audit.captured=frames-missing;self.audit.missing=missing
            self.audit.resized=frames-missing if (width,height)!=(1280,720) else 0
            self.cfg=SimpleNamespace(video_recorders=[SimpleNamespace(frame_stride=2,video_length=1200)])
        def get_observations(self):return {"policy":torch.tensor([[float(self.steps),float("nan")]])}  # NaN must survive in policy-io
        def step(self,actions):
            self.steps+=1;done=self.steps==steps
            if done:self.history.append(dict(final))
            return {},torch.zeros(1),torch.tensor([done]),{}
        def close(self):(self.trial/"mission_0000.mp4").write_bytes(b"raw clip")
    class Reader:
        def __init__(self,path):pass
        def count_frames(self):return video_frames
        def get_data(self,index):return np.zeros((720,1280,3),np.uint8)
        def close(self):pass
    def label(video,rows,checkpoint,level,seed):
        target=video.with_name("mission-labeled.mp4");target.write_bytes(b"labeled clip");return target
    monkeypatch.setattr(workflow,"EpisodeEnv",Mission)
    monkeypatch.setattr(workflow,"runner_for",lambda env,folder=None,learning_rate=0.:SimpleNamespace(get_inference_policy=lambda device:(lambda obs:torch.ones(1,12))))
    monkeypatch.setattr(workflow,"load_policy",lambda runner,path,pretrained=False:None)
    monkeypatch.setattr(workflow,"annotate_video",label)
    monkeypatch.setattr(iio,"get_reader",Reader);monkeypatch.setattr(iio,"imwrite",lambda path,array:Path(path).write_bytes(b"png"))

def test_b5_a_resized_substituted_or_short_clip_is_never_published_and_is_retried_as_a_fresh_attempt(workflow,tmp_path,monkeypatch):
    run,pt,freeze_path=frozen_checkpoint(tmp_path,500,0);target=run/"model_500"/CURRENT_STAGE
    def attempt():return workflow.evaluate(evaluation_args(0),pt,target,scope=CURRENT_STAGE,freeze_path=freeze_path,completed=500)
    cases=[(dict(source_size=(2880,1659)),lambda r:(r["frames_resized"],r["source_sizes"],r["window"])==(4,{"2880x1659":4},{"framebuffer":[2880,1659]})),
        (dict(missing=1),lambda r:(r["frames_missing"],r["frames_resized"])==(1,0)),  # a substituted frame keeps the timeline but is counted
        (dict(video_frames=3),lambda r:(r["frames_in_video"],r["frames_expected"])==(3,4))]  # the clip is shorter than the mission
    for number,(case,expected) in enumerate(cases,1):
        recorded_mission(workflow,monkeypatch,**case)
        with pytest.raises(RuntimeError,match="Recording incomplete"):attempt()
        partial=run/"model_500"/f"{CURRENT_STAGE}.partial-{number}"
        incomplete=read_json(partial/"trial-0"/"recording-incomplete.json")
        assert incomplete["complete"] is False and expected(incomplete)
        assert "Recording incomplete" in read_json(partial/"FAILED.json")["error"] and not (partial/"READY.json").exists()
        assert not (partial/"trial-0"/"mission-labeled.mp4").exists() and not target.exists()  # never annotated, never published
    assert scan_evidence(run)["checkpoints"][0]["scopes"][CURRENT_STAGE]=={"status":"failed","attempts":3}
    recorded_mission(workflow,monkeypatch)  # the retry gets a canonical framebuffer
    report=attempt()
    assert len(report["trials"])==2 and all(t["recording"]["complete"] is True and t["recording"]["frames_resized"]==0 for t in report["trials"])
    assert read_json(target/"READY.json")["recording_complete"] is True
    assert scan_evidence(run)["checkpoints"][0]["scopes"][CURRENT_STAGE]["status"]=="complete" and not (run/"model_500"/f"{CURRENT_STAGE}.partial-4").exists()

def test_evaluation_always_releases_the_pinned_window_even_when_a_mission_fails(workflow,tmp_path,monkeypatch):
    released=[];monkeypatch.setattr(workflow,"release_recording_window",lambda:released.append(1))
    run,pt,freeze_path=frozen_checkpoint(tmp_path,500,0);target=run/"model_500"/CURRENT_STAGE
    def attempt():return workflow.evaluate(evaluation_args(0),pt,target,scope=CURRENT_STAGE,freeze_path=freeze_path,completed=500)
    monkeypatch.setattr(workflow,"run_trial",fake_trial_factory(workflow,fail_on="trial-0"))
    with pytest.raises(RuntimeError):attempt()
    monkeypatch.setattr(workflow,"run_trial",fake_trial_factory(workflow,interrupt_on="trial-0"))
    with pytest.raises(KeyboardInterrupt):attempt()
    monkeypatch.setattr(workflow,"run_trial",fake_trial_factory(workflow));attempt()
    assert released==[1,1,1]

class FakeGLWindow:
    """pyglet-like window. scaled=True models dpi_scaling "scaled": set_size() takes logical units and the framebuffer is int(size*scale)."""
    def __init__(self,scale=1.0,scaled=False,size=(2880,1659),visible=True,minimized=False,maximized=False):
        self.scale=scale;self.scaled=scaled;self.visible=visible;self._hwnd=1;self.minimized=minimized;self.maximized=maximized
        self._minimum_size=None;self._maximum_size=None;self.size=tuple(size);self.events=0;self.closed=False
    def set_size(self,width,height):
        if self.closed:raise RuntimeError("window closed")
        if self.scaled:width,height=int(width*self.scale),int(height*self.scale)
        if self._minimum_size:width,height=max(width,self._minimum_size[0]),max(height,self._minimum_size[1])
        if self._maximum_size:width,height=min(width,self._maximum_size[0]),min(height,self._maximum_size[1])
        self.size=(width,height)
    def get_size(self):return self.size
    def get_framebuffer_size(self):return self.size
    def set_minimum_size(self,width,height):self._minimum_size=(width,height)
    def set_maximum_size(self,width,height):self._maximum_size=(width,height)
    def dispatch_events(self):self.events+=1

win_only=pytest.mark.skipif(sys.platform!="win32",reason="the native window pin is Win32-specific")

@win_only
def test_b5_the_window_pin_restores_sizes_locks_and_hands_the_old_constraints_back(workflow):
    window=FakeGLWindow(maximized=True);log=[]
    def restore(w):log.append("restore");w.maximized=w.minimized=False;w.size=(1000,600)
    pin=workflow.WindowPin(state=lambda w:(w.minimized,w.maximized),restore=restore)
    report=pin.apply(window)
    assert log==["restore"] and report["restored"] is True and report["locked"] is True and report["requested"]==[1280,720]
    assert window.get_framebuffer_size()==(1280,720) and report["framebuffer"]==[1280,720] and window.events>=2  # pumped, so the viewer sees the resize
    assert window._minimum_size==window._maximum_size==(1280,720)
    window.size=(1500,900);window.minimized=True  # before every later mission: dragged or minimized meanwhile
    again=pin.apply(window)
    assert log==["restore","restore"] and again["restored"] is True and window.get_framebuffer_size()==(1280,720)
    pin.release()
    assert (window._minimum_size,window._maximum_size,window.size)==(None,None,(2880,1659)) and pin.window is None and pin.saved is None
    pin.release()  # idempotent

@win_only
def test_b5_the_pin_accounts_for_the_physical_framebuffer_on_a_scaled_display(workflow):
    platform=FakeGLWindow(scale=1.5,visible=False)  # pyglet's default: sizes are physical pixels, only the reported scale differs
    report=workflow.WindowPin().apply(platform)
    assert platform.get_framebuffer_size()==(1280,720) and report["dpi_scale"]==1.5
    scaled=FakeGLWindow(scale=1.25,scaled=True,visible=False)  # dpi_scaling "scaled": the platform multiplies the request, so the logical size is searched for
    report=workflow.WindowPin().apply(scaled)
    assert scaled.get_framebuffer_size()==(1280,720) and scaled._minimum_size==scaled._maximum_size==(1280,720) and report["dpi_scale"]==1.25
    stuck=FakeGLWindow(scale=1.5,scaled=True,visible=False)  # no integer size gives exactly 1280x720 at 150 %: refuse, never record a resized clip
    with pytest.raises(RuntimeError,match="Cannot pin the native framebuffer to 1280x720"):workflow.WindowPin().apply(stuck)
    assert stuck._minimum_size is None and stuck._maximum_size is None  # no lock was taken

@win_only
def test_b5_a_hidden_window_is_never_restored_and_a_closed_one_does_not_break_the_release(workflow):
    hidden=FakeGLWindow(maximized=True,visible=False);log=[]
    pin=workflow.WindowPin(state=lambda w:(w.minimized,w.maximized),restore=lambda w:log.append("restore"))
    assert pin.apply(hidden)["restored"] is False and log==[] and hidden.get_framebuffer_size()==(1280,720)
    gone=FakeGLWindow(visible=False);pin=workflow.WindowPin();pin.apply(gone);gone.closed=True
    pin.release()  # nothing left to restore, nothing raised
    assert pin.window is None

@win_only
def test_b5_the_shared_window_is_pinned_before_each_mission_and_released_when_evidence_ends(workflow,monkeypatch):
    monkeypatch.setattr(workflow,"_window_pin",None)
    window=FakeGLWindow(visible=False,size=(1500,900))
    viewer=SimpleNamespace(_viewer=SimpleNamespace(renderer=SimpleNamespace(window=window)))
    assert workflow.pin_recording_window(viewer)["framebuffer"]==[1280,720] and window._maximum_size==(1280,720)
    assert workflow.pin_recording_window(viewer)["locked"] is True  # repeated before every mission
    workflow.release_recording_window()
    assert (window._minimum_size,window._maximum_size,window.size,workflow._window_pin)==(None,None,(1500,900),None)
    workflow.release_recording_window()  # nothing pinned: a no-op

class FakePhysics:
    """What DeliveryEnv exposes to the workflow for a deferred rough batch."""
    def __init__(self,n):
        self.rough_waiting=torch.zeros(n,dtype=torch.bool);self.last_episodes=[];self.gui_env_index=0;self.stop_requested=False;self.camera_mode="overview"
        self.step_dt=.02

    def snapshots(self,ids):
        return [{"env_index":int(i),"arrived":False,"cargo_lost":False} for i in ids]

class ScriptedBatch:
    """The wrapped env: each step replays one scripted physics result, as the real env reports it (a finished world keeps reporting every step)."""
    def __init__(self,physics,script):self.physics=physics;self.script=list(script);self.actions=[];self.observation=None
    def get_observations(self):
        from tensordict import TensorDict
        if self.observation is None:self.observation=TensorDict({"policy":torch.zeros(len(self.physics.rough_waiting),2)},batch_size=[len(self.physics.rough_waiting)])
        return self.observation
    def step(self,actions):
        from tensordict import TensorDict
        self.actions.append(actions.clone());done,reward,obs,timeouts,terminals=self.script.pop(0)
        self.physics.last_episodes=[dict(t) for t in terminals]
        self.observation=TensorDict({"policy":torch.tensor(obs,dtype=torch.float32)},batch_size=[len(done)])
        return (self.observation,torch.tensor(reward,dtype=torch.float32),
            torch.tensor(done,dtype=torch.long),{"log":{},"time_outs":torch.tensor(timeouts,dtype=torch.bool)})

def rough_batch(workflow,script,n=4,gui=False):
    """An EpisodeEnv with its simulator replaced; the deferred-reset bookkeeping (step, absorb, rebuild) is the real code."""
    from tensordict import TensorDict
    env=workflow.EpisodeEnv.__new__(workflow.EpisodeEnv)
    env.args=SimpleNamespace(gui=gui);env.deferred=True;env.held=None;env.fresh=None;env.rebuilt=False;env.history=[];env.episode=0;env.rebuilds=[];env.collects=[]
    env.pacer=workflow.GpuPacer({"mode":"normal","gpu_duty_cycle":1.})  # normal mode never sleeps
    env.scenario={"episode":0,"seed":11,"level":1,"family":"slope","terrain_sha256":"map-0"}
    env.env=FakePhysics(n);env.wrapped=ScriptedBatch(env.env,script)
    def suspend(collect=False):
        env.rebuilds.append("suspend");env.collects.append(collect);return {"stop":False}
    def resume(state):
        env.rebuilds.append("resume");env.env=FakePhysics(n);env.wrapped.physics=env.env  # a new DeliveryEnv: nothing is waiting
        env.held=None;env.fresh=None;env.rebuilt=False  # what open() clears
        env.scenario={**env.scenario,"episode":env.episode,"terrain_sha256":f"map-{len(env.rebuilds)//2}"}
        return TensorDict({"policy":torch.full((n,2),-1.)},batch_size=[n])
    env.suspend=suspend;env.resume=resume
    return env

def batch_rows(base):return [[base+i,base+i] for i in range(4)]

ROUGH_SCRIPT=[
    ([0,0,1,0],[1,1,1,1],batch_rows(0),[0,0,0,0],[{"world":2,"arrived":False,"cargo_lost":True}]),  # world 2 falls
    ([0,0,1,0],[1,1,5,1],batch_rows(10),[0,0,1,0],[]),  # it keeps reporting: a reward, a time-out, a moved observation
    ([1,1,1,0],[3,3,5,1],batch_rows(20),[0,1,0,0],[{"world":0,"arrived":True,"cargo_lost":False},{"world":1,"arrived":False,"cargo_lost":False}]),
    ([1,1,1,1],[3,3,5,2],batch_rows(30),[0,0,0,1],[{"world":3,"arrived":False,"cargo_lost":False}]),  # the last healthy world finishes: one fresh map
    ([0,0,0,0],[1,1,1,1],batch_rows(40),[0,0,0,0],[])]  # the new batch

def test_the_rough_batch_waits_for_every_world_then_rebuilds_once_with_a_fresh_map(workflow):
    env=rough_batch(workflow,ROUGH_SCRIPT);ones=torch.ones(4,3)
    logger=SimpleNamespace(cur_reward_sum=torch.ones(4),cur_episode_length=torch.ones(4),dones=[])
    logger.process_env_step=lambda reward,dones,extras,intrinsic:logger.dones.append(dones.tolist())
    trainer=SimpleNamespace(runner=SimpleNamespace(logger=logger),env=env)
    def step():
        result=env.step(ones.clone());workflow.Trainer.log_step(trainer,result[1],result[2],result[3]);return result
    env.policy_updates=37  # Trainer.update sets the count of the policy running this rollout (P0-B)
    obs,reward,dones,extras=step()  # world 2 falls at step 1
    assert dones.tolist()==[0,0,1,0] and reward.tolist()==[1,1,1,1]  # the three healthy missions are not cut short; the fallen world is paid once
    assert [(t["world"],t["seed"],t["policy_completed_updates"]) for t in env.history]==[(2,11,37)] and env.episode==1
    assert env.env.rough_waiting.tolist()==[False,False,True,False] and env.rebuilds==[] and env.rebuilt is False
    assert extras["log"]["Delivery/mission_success"]==0.0 and logger.dones[-1]==[0,0,1,0]
    obs,reward,dones,extras=step()
    assert env.wrapped.actions[1].tolist()==[[1,1,1],[1,1,1],[1,1,1],[1,1,1]]  # retain the terminal target, not zero/default standing
    assert dones.tolist()==[0,0,1,0] and reward.tolist()==[1,1,0,1]  # absorbing: terminal and reward-free
    assert obs["policy"].tolist()==[[10,10],[11,11],[2,2],[13,13]]  # the stale held observation, for the finished world only
    assert extras["time_outs"].tolist()==[False]*4 and env.episode==1 and len(env.history)==1  # never a time-out, never counted twice
    assert "Delivery/mission_success" not in extras["log"] and logger.dones[-1]==[0,0,0,0]  # the logger never sees an absorbed step as an episode
    obs,reward,dones,extras=step()
    assert env.episode==3 and [t["world"] for t in env.history]==[2,0,1] and env.env.rough_waiting.tolist()==[True,True,True,False]
    assert dones.tolist()==[1,1,1,0] and reward.tolist()==[3,3,0,1] and extras["time_outs"].tolist()==[False,True,False,False]  # a real time-out is kept at its own step
    assert extras["log"]["Delivery/mission_success"]==0.5 and logger.dones[-1]==[1,1,0,0]
    obs,reward,dones,extras=step()  # the last healthy world times out: now, and only now, one fresh map for the whole batch
    assert env.rebuilds==["suspend","resume"] and env.rebuilt is True and env.collects==[True]  # the closed batch is collected before the new map
    assert obs["policy"].tolist()==[[-1.,-1.]]*4 and dones.tolist()==[1,1,1,1] and reward.tolist()==[0,0,0,2]
    assert extras["time_outs"].tolist()==[False,False,False,True] and env.fresh.tolist()==[False,False,False,True]  # open() cleared it; the step's mask survives
    assert logger.dones[-1]==[0,0,0,1] and logger.cur_reward_sum.sum()==0 and logger.cur_episode_length.sum()==0  # logging restarts clean on the new batch
    assert env.episode==4 and sorted(t["world"] for t in env.history)==[0,1,2,3] and env.env.rough_waiting.tolist()==[False]*4
    assert env.scenario["terrain_sha256"]=="map-1" and {t["terrain_sha256"] for t in env.history}=={"map-0"}  # a fresh map; every terminal names the map it ended on
    obs,reward,dones,extras=step()
    assert env.wrapped.actions[4].tolist()==ones.tolist() and dones.tolist()==[0,0,0,0] and reward.tolist()==[1,1,1,1] and env.rebuilt is False
    assert logger.dones[-1]==[0,0,0,0] and env.held is not None and env.rebuilds==["suspend","resume"]

def restart_batch(workflow,script,n=4):
    """rough_batch in restart mode: the physics env restarts a finished world on its tile, the workflow rebuilds after the first wave."""
    env=rough_batch(workflow,script,n);env.restart_finished=True;env.finished_once=None;env.nonfinite=None
    reopen=env.resume
    def resume(state):
        env.finished_once=None;env.nonfinite=None  # what build() clears for the new batch
        return reopen(state)
    env.resume=resume
    return env

RESTART_SCRIPT=[
    ([0,0,1,0],[1,1,-9,1],batch_rows(0),[0,0,0,0],[{"world":2,"arrived":False,"cargo_lost":True}]),  # world 2 falls; the env restarts it on its tile
    ([0,0,0,0],[1,1,1,1],batch_rows(10),[0,0,0,0],[]),  # world 2 runs its second episode instead of idling
    ([1,1,0,0],[3,3,1,1],batch_rows(20),[0,1,0,0],[{"world":0,"arrived":True,"cargo_lost":False},{"world":1,"arrived":False,"cargo_lost":False}]),
    ([0,0,0,1],[1,1,1,2],batch_rows(30),[0,0,0,1],[{"world":3,"arrived":False,"cargo_lost":False}]),  # the last first episode ends
    ([0,0,0,0],[1,1,1,1],batch_rows(40),[0,0,0,0],[])]  # the new batch

def test_restart_mode_keeps_every_world_running_and_rebuilds_after_the_first_wave(workflow):
    env=restart_batch(workflow,RESTART_SCRIPT);ones=torch.ones(4,3)
    logger=SimpleNamespace(cur_reward_sum=torch.ones(4),cur_episode_length=torch.ones(4),dones=[])
    logger.process_env_step=lambda reward,dones,extras,intrinsic:logger.dones.append(dones.tolist())
    trainer=SimpleNamespace(runner=SimpleNamespace(logger=logger),env=env)
    def step(actions=ones):
        result=env.step(actions.clone());workflow.Trainer.log_step(trainer,result[1],result[2],result[3]);return result
    obs,reward,dones,extras=step()
    assert dones.tolist()==[0,0,1,0] and reward.tolist()==[1,1,-9,1] and env.env.rough_waiting.tolist()==[False]*4  # nothing waits
    assert env.episode==1 and [t["world"] for t in env.history]==[2] and logger.dones[-1]==[0,0,1,0] and env.rebuilds==[]
    obs,reward,dones,extras=step(torch.full((4,3),-2.))
    assert dones.tolist()==[0,0,0,0] and reward.tolist()==[1,1,1,1]  # the restarted world is paid for its new episode, not absorbed
    assert obs["policy"].tolist()==batch_rows(10) and env.wrapped.actions[1].tolist()==[[-2.,-2.,-2.]]*4  # live observation, the policy's own action
    assert logger.dones[-1]==[0,0,0,0] and env.episode==1
    obs,reward,dones,extras=step()
    assert env.episode==3 and env.rebuilds==[] and extras["time_outs"].tolist()==[False,True,False,False] and logger.dones[-1]==[1,1,0,0]
    obs,reward,dones,extras=step()  # world 3 ends its first episode: every world has now, so one fresh map
    assert env.rebuilds==["suspend","resume"] and env.rebuilt is True and env.collects==[True]
    assert dones.tolist()==[1,1,1,1] and extras["time_outs"].tolist()==[True]*4 and reward.tolist()==[1,1,1,2]  # worlds 0-2 were mid-episode: bootstrapped time-outs
    assert extras["log"]["Delivery/rebuild_truncated_share"]==.75 and obs["policy"].tolist()==[[-1.,-1.]]*4
    assert logger.dones[-1]==[0,0,0,1] and env.episode==4 and logger.cur_reward_sum.sum()==0  # a cut episode is never counted as one
    assert sorted(t["world"] for t in env.history)==[0,1,2,3] and env.finished_once is None
    obs,reward,dones,extras=step()
    assert dones.tolist()==[0,0,0,0] and env.rebuilt is False and env.rebuilds==["suspend","resume"]

def test_restart_mode_holds_a_numerically_failed_world_until_the_rebuild(workflow):
    rows=batch_rows(10);rows[1][0]=float("nan")
    env=restart_batch(workflow,[([0,0,0,0],[1,1,1,1],rows,[0,0,0,0],[]),([0,0,0,0],[1,float("nan"),1,1],rows,[0,0,0,0],[])])
    ones=torch.ones(4,3)
    obs,reward,dones,extras=env.step(ones)
    assert dones.tolist()==[0,1,0,0] and reward.tolist()==[1,-4,1,1] and env.env.rough_waiting.tolist()==[False,True,False,False]
    obs,reward,dones,extras=env.step(ones)
    assert reward.tolist()==[1,0,1,1] and dones.tolist()==[0,1,0,0] and torch.isfinite(obs["policy"]).all()  # absorbing, never restarted
    assert env.episode==1 and len(env.history)==1 and env.rebuilds==[]

def test_rough_training_batches_restart_finished_worlds(workflow,tmp_path,monkeypatch):
    native_standins(workflow,monkeypatch,tmp_path)
    for seed in (replay_seed(1,True),replay_seed(1,False)):
        cfg=workflow.make_cfg(batch_args(1),seed,0);assert (cfg.defer_rough_reset,cfg.restart_finished_worlds)==(True,True)
    evidence=workflow.make_cfg(batch_args(1),3,0,record_dir=tmp_path/"clip")
    assert evidence.defer_rough_reset is False and "restart_finished_worlds" not in vars(evidence)  # evidence stays one native world

def test_restarting_worlds_get_the_ground_under_both_of_their_goals_from_one_query(workflow,monkeypatch):
    from loadshift_q import terrain_lookup
    calls=[];real=terrain_lookup.surface_heights
    monkeypatch.setattr(terrain_lookup,"surface_heights",lambda v,f,xy,tile_size=(8.,8.):calls.append(xy.shape) or real(v,f,xy,tile_size=tile_size))
    vertices=np.array([[-5,-5,0],[5,-5,0],[5,5,0],[-5,5,0]],np.float32);vertices[:,2]=.3*vertices[:,0]-.2*vertices[:,1]+1.
    faces=np.array([[0,1,2],[0,2,3]],np.int32)
    starts=torch.tensor([[0.,0.],[1.,-1.],[-2.,1.]]);route=torch.tensor([3.,0.])  # heading 0, 3 m: world 1 practises at its start
    distance=torch.tensor([3.,0.,3.]);goals=torch.cat((starts+route*(distance>0)[:,None],torch.full((3,1),.04)),1)
    sets=[];grounds=[];env=workflow.EpisodeEnv.__new__(workflow.EpisodeEnv);env.restart_finished=True
    env.env=SimpleNamespace(goal=goals,episode_distance=distance,device="cpu",cfg=SimpleNamespace(goal_heading=0.,mission_distance=3.),
        set_goal_ground_height=lambda index,height:sets.append(height),set_restart_ground=lambda full,practice:grounds.append((full,practice)),_show_goal=lambda:None)
    env.place_goals(vertices,faces)
    surface=lambda xy:.3*xy[:,0]-.2*xy[:,1]+1.
    (full,practice),=grounds
    assert calls==[(6,2)] and np.allclose(full,surface(starts+route),atol=1e-5) and np.allclose(practice,surface(starts),atol=1e-5)
    assert torch.allclose(sets[0],surface(goals[:,:2]),atol=1e-5)  # today's goals: a full route or the practice start, each on its own ground
    env.env.cfg.goal_heading=None
    with pytest.raises(RuntimeError,match="route heading"):env.place_goals(vertices,faces)

def test_restarting_worlds_measure_goals_along_their_own_tile_routes(workflow):
    vertices=np.array([[-20,-20,0],[20,-20,0],[20,20,0],[-20,20,0]],np.float32);vertices[:,2]=.3*vertices[:,0]-.2*vertices[:,1]+1.
    faces=np.array([[0,1,2],[0,2,3]],np.int32)
    starts=torch.tensor([[0.,0.],[1.,-1.],[-2.,1.]]);heading=torch.tensor([0.,math.pi/2,-2.5]);full=torch.tensor([5.,6.,7.5])
    distance=torch.tensor([5.,0.,7.5])  # world 1 practises at its start
    offsets=distance[:,None]*torch.stack((heading.cos(),heading.sin()),1)
    goals=torch.cat((starts+offsets,torch.full((3,1),.04)),1)
    grounds=[];env=workflow.EpisodeEnv.__new__(workflow.EpisodeEnv);env.restart_finished=True
    env.env=SimpleNamespace(goal=goals,episode_distance=distance,device="cpu",cfg=SimpleNamespace(goal_heading=.1,mission_distance=2.),
        route_heading=heading,route_distance=full,
        set_goal_ground_height=lambda index,height:None,set_restart_ground=lambda full,practice:grounds.append((full,practice)),_show_goal=lambda:None)
    env.place_goals(vertices,faces)
    surface=lambda xy:.3*xy[:,0]-.2*xy[:,1]+1.
    route=full[:,None]*torch.stack((heading.cos(),heading.sin()),1)
    (measured_full,practice),=grounds
    assert np.allclose(measured_full,surface(starts+route),atol=1e-5) and np.allclose(practice,surface(starts),atol=1e-5)

def test_corner_training_batches_draw_one_route_per_tile_and_a_random_spawn_yaw(workflow,tmp_path,monkeypatch):
    native_standins(workflow,monkeypatch,tmp_path)
    Base=sys.modules["loadshift_q.isaac.delivery"].DeliveryCfg
    class Cfg(Base):
        def __init__(self):
            super().__init__();self.events=SimpleNamespace(reset_base=SimpleNamespace(params={"pose_range":{},"velocity_range":{}}))
    monkeypatch.setattr(sys.modules["loadshift_q.isaac.delivery"],"DeliveryCfg",Cfg)
    from loadshift_q.goals import ROUTE_SAMPLING
    from loadshift_q.mixed_terrain import batch_tile_seeds,tile_route
    from loadshift_q.mission_speed import approach_deadline
    seed=replay_seed(1,False)
    cfg=workflow.make_cfg(batch_args(1,distance=8.),seed,0)
    rows,cols=workflow.rough_tile_grid(4)
    assert cfg.tile_routes==[tile_route(s,8.) for s in batch_tile_seeds(seed,rows*cols)] and cfg.route_sampling==ROUTE_SAMPLING
    assert len({round(r["heading"],9) for r in cfg.tile_routes})==rows*cols
    assert cfg.events.reset_base.params["pose_range"]=={"yaw":(-math.pi,math.pi)}
    assert cfg.episode_length_s==math.ceil(approach_deadline(cfg.level,max(r["distance"] for r in cfg.tile_routes))+8.)
    assert cfg.scene.terrain.terrain_generator.sub_terrains["mixed"].route_cfg.per_tile_route is True
    exam=workflow.make_cfg(batch_args(1,distance=8.),seed,0,record_dir=tmp_path/"clip")
    assert getattr(exam,"tile_routes",None) is None or isinstance(exam.tile_routes,StandIn)
    assert exam.events.reset_base.params["pose_range"]=={} and exam.scene.terrain.terrain_generator.sub_terrains["mixed"].route_cfg.per_tile_route is False

def test_the_logger_gets_plain_dones_when_nothing_is_deferred(workflow):
    logger=SimpleNamespace(cur_reward_sum=torch.ones(2),cur_episode_length=torch.ones(2),dones=[])
    logger.process_env_step=lambda reward,dones,extras,intrinsic:logger.dones.append(dones.tolist())
    flat=SimpleNamespace(runner=SimpleNamespace(logger=logger),env=SimpleNamespace(fresh=None,rebuilt=False))
    workflow.Trainer.log_step(flat,torch.zeros(2),torch.tensor([1,0]),{})
    assert logger.dones==[[1,0]] and logger.cur_reward_sum.tolist()==[1.,1.]  # flat batches reset natively: unchanged behavior

def test_the_gui_view_moves_to_a_running_world_when_its_world_has_finished(workflow,monkeypatch):
    shown=[]
    monkeypatch.setattr(workflow,"_shared_visualizer",SimpleNamespace(_viewer=SimpleNamespace(set_visible_worlds=lambda worlds:shown.append(worlds))))
    env=rough_batch(workflow,[],gui=True)
    rings=[];env.env._show_goal=lambda:rings.append(env.env.gui_env_index)
    env.show_running_world(torch.tensor([False,False,False,False]));assert shown==[] and env.env.gui_env_index==0  # its world is running: nothing moves
    env.show_running_world(torch.tensor([True,False,False,False]));assert shown==[[1]] and env.env.gui_env_index==1
    env.show_running_world(torch.tensor([True,False,False,False]));assert shown==[[1]]  # still running: no repeated call
    env.show_running_world(torch.tensor([True,True,True,False]));assert shown==[[1],[3]] and env.env.gui_env_index==3
    env.show_running_world(torch.tensor([True,True,True,True]));assert shown==[[1],[3]] and rings==[1,3]  # refresh the selected ring only when the view moves

def test_goal_heights_come_from_one_batch_query_and_go_through_the_env(workflow,monkeypatch):
    from loadshift_q import terrain_lookup
    assert "src/loadshift_q/terrain_lookup.py" in workflow.CODE_FILES
    calls=[];real=terrain_lookup.surface_heights
    def spy(vertices,faces,goals_xy,tile_size=(8.,8.)):
        calls.append((str(vertices.dtype),faces.shape,goals_xy.shape,tile_size));return real(vertices,faces,goals_xy,tile_size=tile_size)
    monkeypatch.setattr(terrain_lookup,"surface_heights",spy)
    vertices=np.array([[-5,-5,0],[5,-5,0],[5,5,0],[-5,5,0]],np.float32);vertices[:,2]=.3*vertices[:,0]-.2*vertices[:,1]+1.  # a slope z = .3x - .2y + 1
    faces=np.array([[0,1,2],[0,2,3]],np.int32);goals=torch.tensor([[0.,0.,.04],[1.,.5,.04],[2.,-1.,.04]])
    sets=[];marker=[];env=workflow.EpisodeEnv.__new__(workflow.EpisodeEnv)
    env.env=SimpleNamespace(goal=goals,device="cpu",set_goal_ground_height=lambda index,height:sets.append((index,height)),_show_goal=lambda:marker.append("ring"))
    env.place_goals(vertices,faces)
    assert calls==[("float32",(2,3),(3,2),(8.,8.))]  # one query for the whole batch, not one scan of every face per world
    (index,heights),=sets
    assert index is None and heights.dtype==torch.float32 and heights.shape==(3,) and len(marker)==1  # every world at once, marker refreshed afterwards
    assert torch.allclose(heights,.3*goals[:,0]-.2*goals[:,1]+1.,atol=1e-5)  # the real surface height; the env adds its own marker lift
    env.env=SimpleNamespace(goal=goals,device="cpu")  # a physics env without the setter is refused, never silently skipped
    with pytest.raises(RuntimeError,match="set_goal_ground_height"):env.place_goals(vertices,faces)
    env.env=SimpleNamespace(goal=torch.tensor([[50.,0.,.04]]),device="cpu",set_goal_ground_height=lambda index,height:None,_show_goal=lambda:marker.append("ring"))
    with pytest.raises(ValueError):env.place_goals(vertices,faces)  # a goal off the terrain is an error, never a default height

# ---- The handoff states the gap between the actual count and the updates the saved weights embody -------------------------------

def test_a_handoff_from_a_rolled_back_run_names_the_updates_its_weights_lack(workflow,tmp_path):
    parent=tmp_path/"r1";parent.mkdir();(parent/"model_4.pt").write_bytes(b"tested policy")
    cert={"checkpoint_name":"model_4.pt","checkpoint_sha256":digest(parent/"model_4.pt"),"stage_updates":4,"evaluation_sha256":"E1"}
    request={"from_level":0,"to_level":1,"run":str(parent),"certified":cert}
    rollback={"kind":"crash-rollback","actual_count":4,"restored_policy_count":2,"lost_policy_updates":2}
    def hook(n,trainer):
        if n==6:write_control(trainer.folder,"promote",request=request)
    trainer,folder,_=fake_trainer(workflow,tmp_path,Schedule(2,4),hook,start=4,name="r1/continue-500-1",mode="continue",rollback=rollback,source_run=parent)
    trainer.run()
    handoff=read_json(folder/"stage-handoff.json")  # the stage ended at count 6, but its weights embody 4 of those updates
    assert handoff["stage_counter"]=={"reset_to":0,"previous_stage_updates":6,"actual_stage_updates":6,"lost_policy_updates":2}
    assert handoff["rollback"]["lost_policy_updates"]==2 and handoff["start"]["stage_updates"]==6 and handoff["certified"]["stage_updates"]==4
    assert (read_json(folder/"state.json")["restored_policy_count"],read_json(folder/"state.json")["completed_updates"])==(4,6)

def test_resuming_a_crashed_promoted_run_keeps_its_actual_count_episode_and_lost_updates(workflow,tmp_path,monkeypatch):
    run=promoted_run(tmp_path);teacher_file(workflow,tmp_path,monkeypatch);seen=[];recording_train(workflow,monkeypatch,seen)
    # The process died after update 12; its newest durable policy is the interrupt save of update 9, whose weights embody 8 updates (an earlier rollback).
    rollback={"kind":"crash-rollback","actual_count":9,"restored_policy_count":8,"lost_policy_updates":1}
    write_json(run/"state.json",{"status":"training","completed_updates":12,"level":0,"checkpoint":str(run/"interrupt_9.pt"),"checkpoint_completed_updates":9,
        "restored_policy_count":8,"lineage":{"level":0,"cargo_mass":6.,"mission_distance":2.,"master_seed":7,"recovery_attempts":2,"next_episode":40,
        "migration":None,"stage_entry":None,"rollback":rollback}})
    run_cli(workflow,monkeypatch,"resume","--run",str(run))  # the lock is free, so nothing is alive to contradict this state
    (stage,)=seen
    assert (stage["level"],stage["start_completed"],stage["episode_start"],stage["seed"],stage["cargo_mass"])==(1,0,40,7,6.)  # the recorded episode, not the file's
    handoff=read_json(run/"stage-handoff.json")
    assert handoff["stage_counter"]=={"reset_to":0,"previous_stage_updates":9,"actual_stage_updates":12,"lost_policy_updates":4}  # 12 recorded, weights embody 8
    assert handoff["rollback"]==rollback and handoff["start"]["stage_updates"]==9 and handoff["lineage"]["next_episode"]==40
    assert stage["stage_entry"]["lost_policy_updates"]==4 and stage["stage_entry"]["previous_stage_updates"]==9
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(run),busy=True)  # a live source holds the GPU: not resumed underneath it

# ---- Final repair (Opus re-review N1-N3, open() cleanup, capture buffer guard) -------------------------------------------------

def test_n1_a_stage_run_the_user_stopped_before_its_first_update_is_not_revived_by_a_second_resume(workflow,tmp_path,monkeypatch,capsys):
    run=promoted_run(tmp_path);teacher_file(workflow,tmp_path,monkeypatch);starts=[];seen=[]
    def first(a,f,s,pretrained=False):  # the Opus N1 appendix, unchanged: the user presses GUI save-stop while the new stage is still starting
        starts.append(f.name);seen.append(dict(vars(a)))
        write_json(f/"state.json",{"status":"stopped","user_stopped":True,"completed_updates":0,"level":1,"checkpoint":str(s)});return s,0
    monkeypatch.setattr(workflow,"train",first)
    run_cli(workflow,monkeypatch,"resume","--run",str(run))
    time.sleep(.01)
    consumer=str(run.resolve()/starts[0]);consumed=read_json(run/"stage-handoff.json");committed=read_json(curriculum_path(tmp_path));capsys.readouterr()
    for target in (run,run/starts[0]):  # asked through the parent or through the stage run's own folder
        with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(target))  # no --resume-user-stop
        assert consumer in capsys.readouterr().err
    assert len(starts)==1  # the Opus assertion was `== 2`: a second stage run started although the first one is user-stopped
    assert read_json(run/"stage-handoff.json")==consumed and read_json(curriculum_path(tmp_path))==committed  # nothing was consumed or committed again
    # The explicit user resume request is the documented way back. The consumed handoff keeps every earlier consumer and its stage lineage.
    run_cli(workflow,monkeypatch,"resume","--run",str(run),"--resume-user-stop")
    assert len(starts)==2
    after=read_json(run/"stage-handoff.json")
    assert after["consumed_by"]==str(run.resolve()/starts[1]) and after["previous_consumers"]==[consumer]
    for key in ("lineage","stage_counter","start","certified","rollback","from_level","to_level"):assert after[key]==consumed[key]
    assert [seen[1][key] for key in ("start_completed","episode_start","seed","cargo_mass","stage_entry")]==[seen[0][key] for key in ("start_completed","episode_start","seed","cargo_mass","stage_entry")]
    assert seen[1]["start_completed"]==0 and read_json(curriculum_path(tmp_path))["committed_by"]==after["consumed_by"]

def test_n1_a_control_file_stop_on_the_stage_run_is_honored_the_same_way(workflow,tmp_path,monkeypatch,capsys):
    run=promoted_run(tmp_path);teacher_file(workflow,tmp_path,monkeypatch);starts=[]
    def first(a,f,s,pretrained=False):  # the process died before it could stamp the stop: only control.json carries it
        starts.append(f);write_json(f/"state.json",{"status":"starting","completed_updates":0,"level":1,"checkpoint":str(s)});write_control(f,"stop");return s,0
    monkeypatch.setattr(workflow,"train",first)
    run_cli(workflow,monkeypatch,"resume","--run",str(run));time.sleep(.01);capsys.readouterr()
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(run))
    assert str(starts[0]) in capsys.readouterr().err and len(starts)==1
    run_cli(workflow,monkeypatch,"resume","--run",str(run),"--resume-user-stop")
    assert len(starts)==2 and read_json(run/"stage-handoff.json")["previous_consumers"]==[str(starts[0])]

def test_n1_a_start_that_failed_without_any_stop_may_still_be_retried(workflow,tmp_path,monkeypatch):
    run=promoted_run(tmp_path);teacher_file(workflow,tmp_path,monkeypatch);starts=[]
    def failed_start(a,f,s,pretrained=False):  # a bootstrap failure: awaiting_correction, nobody stopped anything
        starts.append(f);write_json(f/"state.json",{"status":"awaiting_correction","bootstrap_failed":True,"user_stopped":False,"completed_updates":0,"level":1,"checkpoint":str(s)})
        return s,0
    monkeypatch.setattr(workflow,"train",failed_start)
    run_cli(workflow,monkeypatch,"resume","--run",str(run));time.sleep(.01)
    run_cli(workflow,monkeypatch,"resume","--run",str(run))  # no flag needed: the retry is the documented recovery of a failed start
    handoff=read_json(run/"stage-handoff.json")
    assert len(starts)==2 and handoff["consumed_by"]==str(starts[1]) and handoff["previous_consumers"]==[str(starts[0])]
    assert read_json(curriculum_path(tmp_path))["committed_by"]==str(starts[1])

def test_n1_progress_of_a_stopped_stage_run_is_never_hidden_by_an_explicit_resume(workflow,tmp_path,monkeypatch,capsys):
    run=promoted_run(tmp_path);teacher_file(workflow,tmp_path,monkeypatch);starts=[]
    def stopped_after_progress(a,f,s,pretrained=False):
        starts.append(f);write_json(f/"state.json",{"status":"stopped","user_stopped":True,"completed_updates":7,"level":1,"checkpoint":str(s)});return s,7
    monkeypatch.setattr(workflow,"train",stopped_after_progress)
    run_cli(workflow,monkeypatch,"resume","--run",str(run));time.sleep(.01);capsys.readouterr()
    for extra in ((),("--resume-user-stop",)):
        with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(run),*extra)
        err=capsys.readouterr().err;assert "already resumed into" in err and str(starts[0]) in err
    assert len(starts)==1 and "previous_consumers" not in read_json(run/"stage-handoff.json")  # it is continued, never replaced

# ---- Stand-ins for the native modules, so the REAL EpisodeEnv.open/close/suspend/resume, make_cfg and step run on CPU --------------

class StandIn:
    """A config object: any attribute reads as another StandIn until it is assigned. Dunder names stay real, so copy.deepcopy works."""
    missing=()
    def __getattr__(self,name):
        if name.startswith("__") or name in self.missing:raise AttributeError(name)
        child=StandIn();setattr(self,name,child);return child
    def __getitem__(self,key):return self.__dict__.setdefault("_items",{}).setdefault(key,StandIn())

class Settings:
    """A terrain/video/visualizer config class that keeps whatever keywords it is given."""
    def __init__(self,**fields):self.__dict__.update(fields)

def delivery_cfg_class(contract=True):
    """DeliveryCfg stand-in. contract=False models a physics env that predates DeliveryCfg.defer_rough_reset."""
    class Cfg(StandIn):
        missing=() if contract else ("defer_rough_reset",)
        def __init__(self):
            self.scene=StandIn();self.scene.terrain.terrain_generator=None;self.goal_heading=None
    if contract:Cfg.defer_rough_reset=False
    return Cfg

def fake_module(name,**attrs):
    made=types.ModuleType(name);made.__dict__.update(attrs);return made

class FakeTerrains(types.ModuleType):
    def __getattr__(self,name):
        if name.startswith("__"):raise AttributeError(name)
        made=type(name,(Settings,),{"ObjectCfg":Settings});setattr(self,name,made);return made

def native_standins(workflow,monkeypatch,tmp_path,contract=True):
    """Every module open()/make_cfg() import is replaced. Nothing simulates physics: the environment holds only the flags and tensors the workflow reads."""
    monkeypatch.setattr(workflow,"_shared_visualizer",None)
    native=SimpleNamespace(log=[],envs=[],cfgs=[],script=[],fail={},visualizers=[])
    asset=tmp_path/"vendor/assets/robot";asset.mkdir(parents=True,exist_ok=True);(asset/"anymal_c.usd").write_bytes(b"")  # the baseline robot make_cfg looks up
    class Context:
        def __enter__(self):
            if native.fail.get("enter"):raise RuntimeError("context enter failed")
            native.log.append("enter");return self
        def __exit__(self,*exc):native.log.append("exit");return False
    def launch_simulation(cfg,options):
        native.cfgs.append(cfg);return Context()
    class Env:
        def __init__(self,cfg):
            if native.fail.get("env"):raise RuntimeError("environment build failed")
            n=cfg.scene.num_envs;self.cfg=cfg;self.device="cpu";self.closed=0
            self.sim=SimpleNamespace(visualizers=list(native.visualizers),cfg=SimpleNamespace(visualizer_cfgs=[]),is_rendering=False,
                stage=SimpleNamespace(GetPrimAtPath=lambda path:path),get_scene_data_provider=lambda:None)
            self.goal=torch.zeros(n,3);self.rough_waiting=torch.zeros(n,dtype=torch.bool);self.last_episodes=[];self.last_episode=None
            self.episode_distance=torch.zeros(n);self.restart_grounds=[]
            self.stop_requested=False;self.camera_mode="overview";self.completed_updates=0;self.heights=[]
            self.scene={"terrain":SimpleNamespace(env_origins=torch.zeros(n,3),terrain_origins=torch.zeros(n,1,3))}
            self._show_goal=lambda:None
            if native.fail.get("contract"):del self.rough_waiting
            native.envs.append(self)
        def set_goal_ground_height(self,index,height):self.heights.append((index,height))
        def set_restart_ground(self,full,practice):self.restart_grounds.append((full,practice))
        def close(self):
            self.closed+=1;native.log.append("env-close")
            if native.fail.get("close"):raise RuntimeError("environment close failed")
        def _ui(self,*args):pass
    class Wrapper:
        def __init__(self,env):
            if native.fail.get("wrapper"):raise RuntimeError("wrapper failed")
            self.physics=env;self.num_envs=env.cfg.scene.num_envs;self.num_actions=12;self.device="cpu";self.max_episode_length=1200
            self.episode_length_buf=torch.zeros(self.num_envs)
        def get_observations(self):
            from tensordict import TensorDict
            return TensorDict({"policy":torch.zeros(self.num_envs,2)},batch_size=[self.num_envs])
        def step(self,actions):
            from tensordict import TensorDict
            done,reward,obs,timeouts,terminals=native.script.pop(0)
            self.physics.last_episodes=[dict(t) for t in terminals]
            return (TensorDict({"policy":torch.tensor(obs,dtype=torch.float32)},batch_size=[len(done)]),torch.tensor(reward,dtype=torch.float32),
                torch.tensor(done,dtype=torch.long),{"log":{},"time_outs":torch.tensor(timeouts,dtype=torch.bool)})
    class Mesh:  # a big flat mesh whose height depends on the batch seed, so every rebuilt map hashes differently
        def __init__(self,prim):pass
        def GetPointsAttr(self):
            z=(native.cfgs[-1].seed%1000)*1.e-3
            return SimpleNamespace(Get=lambda:[(-500.,-500.,z),(500.,-500.,z),(500.,500.,z),(-500.,500.,z)])
        def GetFaceVertexIndicesAttr(self):return SimpleNamespace(Get=lambda:[0,1,2,0,2,3])
    terrains=FakeTerrains("isaaclab.terrains");utils=fake_module("isaaclab.utils",configclass=lambda cls:cls)
    mods={"isaaclab":fake_module("isaaclab",terrains=terrains,utils=utils),"isaaclab.app":fake_module("isaaclab.app",launch_simulation=launch_simulation),
        "isaaclab.terrains":terrains,"isaaclab.utils":utils,"isaaclab.terrains.trimesh.utils":fake_module("isaaclab.terrains.trimesh.utils",make_box=lambda *a,**k:None),
        "isaaclab.envs.utils.video_recorder_cfg":fake_module("isaaclab.envs.utils.video_recorder_cfg",VideoRecorderCfg=Settings),
        "isaaclab_rl.rsl_rl":fake_module("isaaclab_rl.rsl_rl",RslRlVecEnvWrapper=Wrapper),
        "isaaclab_visualizers.newton":fake_module("isaaclab_visualizers.newton",NewtonGLVisualizerCfg=Settings),
        "loadshift_q.isaac.delivery":fake_module("loadshift_q.isaac.delivery",DeliveryCfg=delivery_cfg_class(contract),DeliveryEnv=Env),
        "pxr":fake_module("pxr",UsdGeom=SimpleNamespace(Mesh=Mesh))}
    for name,made in mods.items():monkeypatch.setitem(sys.modules,name,made)
    return native

def batch_args(level,seed=7,**changes):
    values=dict(seed=seed,level=level,gui=False,cargo_mass=8.,distance=2.,episode_start=0,num_envs=4);values.update(changes);return SimpleNamespace(**values)

def replay_seed(level,replays,to=None):
    """A batch seed whose 20 % replay draw is forced (or not) and, when `to` is given, lands on that earlier stage."""
    for seed in range(100000):
        draw=random.Random(seed)
        if (draw.random()<.2)==replays and (not replays or to is None or draw.randrange(level)==to):return seed
    raise AssertionError("no such seed")

def test_n2_make_cfg_defers_by_the_requested_stage_so_a_flat_replay_batch_waits_too(workflow,tmp_path,monkeypatch):
    native_standins(workflow,monkeypatch,tmp_path)
    flat_replay=workflow.make_cfg(batch_args(1),replay_seed(1,True),0)  # stage 2, and its 20 % replay draw picked stage 1
    assert (flat_replay.level,flat_replay.defer_rough_reset)==(0,True)  # the defect: this batch used to keep native per-world resets forever
    rough=workflow.make_cfg(batch_args(1),replay_seed(1,False),0)
    assert (rough.level,rough.defer_rough_reset)==(1,True) and rough.scene.terrain.terrain_generator is not None
    for to in (0,1):  # stage 3 replays either earlier stage; flat or rough, the batch is a synchronized one
        cfg=workflow.make_cfg(batch_args(2),replay_seed(2,True,to),0);assert (cfg.level,cfg.defer_rough_reset)==(to,True)
    for seed in (0,1,replay_seed(1,True),replay_seed(1,False)):  # stage 1 never replays and never defers
        cfg=workflow.make_cfg(batch_args(0),seed,0);assert (cfg.level,cfg.defer_rough_reset)==(0,True)
    for baseline in (False,True):  # evidence and baseline worlds are single native worlds, whatever the stage
        cfg=workflow.make_cfg(batch_args(1),replay_seed(1,True),0,record_dir=tmp_path/"clip",baseline=baseline)
        assert (cfg.level,cfg.defer_rough_reset,cfg.evaluation)==(1,False,True)
    assert workflow.make_cfg(batch_args(1),replay_seed(1,True),0,baseline=True).defer_rough_reset is False
    native_standins(workflow,monkeypatch,tmp_path,contract=False)  # a physics env without the contract is refused for a rough stage, never worked around
    with pytest.raises(RuntimeError,match="defer_rough_reset is missing"):workflow.make_cfg(batch_args(1),replay_seed(1,True),0)
    with pytest.raises(RuntimeError,match="defer_rough_reset is missing"):workflow.make_cfg(batch_args(0),3,0)

def test_n2_a_flat_replay_batch_waits_for_every_world_and_the_rebuild_redraws_seed_and_stage_mix(workflow,tmp_path,monkeypatch):
    native=native_standins(workflow,monkeypatch,tmp_path)
    master=next(m for m in range(5000) if random.Random(scenario_seed(m,0,"train")).random()<.2 and not random.Random(scenario_seed(m,4,"train")).random()<.2)
    folder=tmp_path/"batch";folder.mkdir();native.script[:]=list(RESTART_SCRIPT)  # the physics restarts a finished world on its tile
    env=workflow.EpisodeEnv(batch_args(1,master),folder)
    first=native.cfgs[0]
    assert (first.level,first.defer_rough_reset,env.deferred,env.scenario["family"])==(0,True,True,"mixed")
    assert (first.restart_finished_worlds,env.restart_finished)==(True,True)
    assert first.seed==scenario_seed(master,0,"train") and env.scenario["terrain_sha256"]!="flat-plane"
    ones=torch.ones(4,3)
    for _ in range(3):obs,reward,dones,extras=env.step(ones.clone())  # world 2 falls at step 1 and runs again; worlds 0 and 1 finish at step 3
    assert native.log==["enter"] and env.episode==3 and dones.tolist()==[1,1,0,0]  # no rebuild, and world 3's first episode was never cut short
    assert env.env.rough_waiting.tolist()==[False]*4
    obs,reward,dones,extras=env.step(ones.clone())  # the last healthy world finishes: now, and only now, a new batch
    assert native.log==["enter","env-close","exit","enter"] and native.envs[0].closed==1 and native.envs[1].closed==0
    second=native.cfgs[1]
    assert second.seed==scenario_seed(master,4,"train")!=first.seed and env.episode==4  # a fresh seed from the advanced episode counter
    assert (second.level,second.defer_rough_reset,env.deferred)==(1,True,True)  # the stage mix was drawn again: this batch is rough, and synchronized as well
    assert env.scenario["level"]==1 and env.scenario["family"]=="mixed" and env.scenario["terrain_sha256"]!="flat-plane"
    assert native.envs[1].heights and obs["policy"].tolist()==[[0.,0.]]*4 and env.fresh.tolist()==[False,False,False,True]
    obs,reward,dones,extras=env.step(ones.clone())  # the rebuilt batch runs on, with nobody waiting
    assert dones.tolist()==[0,0,0,0] and env.env.rough_waiting.tolist()==[False]*4
    levels=[json.loads(line)["level"] for line in (folder/"episodes.jsonl").read_text().splitlines()]
    assert levels==[0,1]

def test_n2_stage_one_rebuilds_while_evidence_and_baseline_worlds_stay_native(workflow,tmp_path,monkeypatch):
    native=native_standins(workflow,monkeypatch,tmp_path);folder=tmp_path/"native";folder.mkdir()
    env=workflow.EpisodeEnv(batch_args(0),folder)
    assert env.deferred is True and native.cfgs[0].defer_rough_reset is True
    native.script[:]=[([1,1,1,1],[1,1,1,1],batch_rows(i),[0,0,0,0],[{"world":w,"arrived":False,"cargo_lost":False} for w in range(4)]) for i in range(6)]
    for _ in range(6):env.step(torch.ones(4,3))
    assert native.log.count("env-close")==6 and env.episode==24 and len(env.history)==24
    for baseline in (False,True):
        evidence=workflow.EpisodeEnv(batch_args(1),folder,baseline=baseline,record_dir=tmp_path/"clip")
        assert evidence.deferred is False and native.cfgs[-1].defer_rough_reset is False and native.cfgs[-1].level==1
        assert (native.cfgs[-1].scene.terrain.terrain_generator is None)==baseline
        evidence.close()

def test_a_profile_change_resumes_only_when_the_user_change_maps_the_saved_profile_to_the_current_one(workflow):
    change={"from_profile_sha256":"A","to_profile_sha256":"B"}
    assert workflow.profile_matches(None,"B") and workflow.profile_matches("B","B")  # unrecorded (old) or unchanged
    assert not workflow.profile_matches("A","B") and workflow.profile_matches("A","B",change)
    assert not workflow.profile_matches("C","B",change) and not workflow.profile_matches("A","D",change)  # a record for another pair grants nothing

def test_continue_records_the_users_profile_change_with_both_hashes(workflow,tmp_path,monkeypatch):
    stubbed_native(workflow,monkeypatch)
    source=tmp_path/"runs/delivery/old/model_500.pt";source.parent.mkdir(parents=True)
    torch.save({"iter":500,"infos":dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=500,level=0,cargo_mass=8.,mission_distance=2.,
        next_episode=900,master_seed=7,profile_sha256="0"*64,frozen_profile={"num_envs":8192})},source)
    folder=tmp_path/"runs/delivery/failed";folder.mkdir()
    args=native_args(start_completed=500,episode_start=900,recovery_attempts=1,mode="continue")
    with pytest.raises(ValueError,match="Frozen training profile changed"):workflow.train(args,folder,source,False)
    teacher_file(workflow,tmp_path,monkeypatch);seen=[];recording_train(workflow,monkeypatch,seen)
    run_cli(workflow,monkeypatch,"continue","--run",str(folder),"--profile-change","use the free VRAM")
    change=seen[0]["profile_change"];current=workflow.provenance()
    assert (change["kind"],change["requested_by"],change["instruction"])==("profile-change","user","use the free VRAM")
    assert (change["from_profile_sha256"],change["to_profile_sha256"],change["from_profile"])==("0"*64,current["profile_sha256"],{"num_envs":8192})
    assert workflow.profile_matches("0"*64,current["profile_sha256"],change)
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"fresh"),"--profile-change","x")  # continue/correct only

def test_n3_a_failure_before_the_durable_record_keeps_the_rollback_in_state_and_in_the_next_recovery(workflow,tmp_path,monkeypatch):
    stubbed_native(workflow,monkeypatch)
    source=tmp_path/"runs/delivery/old/model_500.pt";source.parent.mkdir(parents=True)
    torch.save({"iter":500,"infos":dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=500,level=0,cargo_mass=8.,mission_distance=2.,
        next_episode=900,master_seed=7,profile_sha256="0"*64)},source)  # saved under another frozen profile: prepare() refuses it before it records anything
    rollback={"kind":"crash-rollback","actual_count":523,"restored_policy_count":500,"lost_policy_updates":23,"checkpoint":str(source)}
    folder=tmp_path/"runs/delivery/failed";folder.mkdir()
    args=native_args(start_completed=523,episode_start=900,recovery_attempts=1,mode="continue",rollback=rollback)
    with pytest.raises(ValueError,match="Frozen training profile changed"):workflow.train(args,folder,source,False)
    state=read_json(folder/"state.json")
    assert (state["bootstrap_failed"],state["completed_updates"],state["restored_policy_count"],state["rollback"])==(True,523,500,rollback)  # not restored 523
    assert state["checkpoint"]==str(source.resolve()) and state["lineage"]["rollback"]==rollback
    teacher_file(workflow,tmp_path,monkeypatch);seen=[];recording_train(workflow,monkeypatch,seen)
    run_cli(workflow,monkeypatch,"continue","--run",str(folder))  # the next recovery still knows 23 updates are missing from the weights
    (again,)=seen
    assert again["start_completed"]==523 and again["episode_start"]==900
    assert (again["rollback"]["kind"],again["rollback"]["actual_count"],again["rollback"]["restored_policy_count"],again["rollback"]["lost_policy_updates"])==("bootstrap-rollback",523,500,23)

@pytest.mark.parametrize("stage,failure,message,log",[
    (0,"enter","context enter failed",[]),  # nothing was entered: nothing to exit
    (0,"env","environment build failed",["enter","exit"]),  # the environment never existed: only the context is exited
    (1,"contract","rough_waiting is missing",["enter","env-close","exit"]),  # the audit refuses an env that cannot defer
    (0,"wrapper","wrapper failed",["enter","env-close","exit"]),
    (1,"pin","Cannot pin the native framebuffer",["enter","env-close","exit"])])
def test_a_failed_open_closes_what_it_created_and_exits_the_context_once(workflow,tmp_path,monkeypatch,stage,failure,message,log):
    native=native_standins(workflow,monkeypatch,tmp_path);folder=tmp_path/"failing";folder.mkdir()
    record=None
    if failure=="pin":
        native.visualizers=[SimpleNamespace(_viewer=SimpleNamespace(gui=None))];record=tmp_path/"clip"
        monkeypatch.setattr(workflow,"pin_recording_window",lambda viz:(_ for _ in ()).throw(RuntimeError("Cannot pin the native framebuffer to 1280x720")))
    else:native.fail[failure]=True
    with pytest.raises(RuntimeError,match=message):workflow.EpisodeEnv(batch_args(stage),folder,record_dir=record)  # the original error, not a cleanup error
    assert native.log==log and sum(env.closed for env in native.envs)==(1 if "env-close" in log else 0)

def test_a_failing_cleanup_never_masks_the_original_error_and_the_context_still_exits_once(workflow,tmp_path,monkeypatch,capsys):
    native=native_standins(workflow,monkeypatch,tmp_path);native.fail.update(wrapper=True,close=True);folder=tmp_path/"failing";folder.mkdir()
    with pytest.raises(RuntimeError,match="wrapper failed"):workflow.EpisodeEnv(batch_args(0),folder)
    assert native.log==["enter","env-close","exit"]  # env.close() raised, the context was exited anyway, exactly once
    assert "Cleanup after a failed open also failed: RuntimeError: environment close failed" in capsys.readouterr().err

def test_close_is_unchanged_on_success_idempotent_and_safe_after_a_failed_resume(workflow,tmp_path,monkeypatch):
    native=native_standins(workflow,monkeypatch,tmp_path);folder=tmp_path/"cycle";folder.mkdir()
    env=workflow.EpisodeEnv(batch_args(0),folder)
    assert native.log==["enter"] and env.is_open and env.entered
    state=env.suspend()
    assert native.log==["enter","env-close","exit"] and not env.is_open and not env.entered  # environment first, then the context, as before
    env.close();env.close()
    assert native.log==["enter","env-close","exit"]  # idempotent
    env.resume(state);assert native.log[-1]=="enter" and env.is_open and native.envs[1].closed==0
    env.close();env.close()
    assert native.log==["enter","env-close","exit"]*2 and [e.closed for e in native.envs]==[1,1]
    state=env.suspend() if env.entered else {"stop":False}
    native.fail["env"]=True
    with pytest.raises(RuntimeError,match="environment build failed"):env.resume(state)  # the rebuild fails after the context was entered
    assert native.log==["enter","env-close","exit"]*2+["enter","exit"] and [e.closed for e in native.envs]==[1,1]  # the first environment is not closed again
    assert env.env is None and not env.entered and not env.is_open
    env.close()  # nothing left: still fine
    assert native.log[-1]=="exit" and native.log.count("exit")==3

# ---- The capture buffer follows the framebuffer for every owned frame reader --------------------------------------------------

class CaptureViewer:
    """ViewerGL's lazy capture buffer: sized at the first get_frame, freed only by _invalidate_pbo(), and a read past it fails."""
    def __init__(self,width,height):
        self.renderer=SimpleNamespace(_screen_width=width,_screen_height=height,_make_current=lambda:self.log.append("context"))
        self._pbo=None;self.allocated=0;self.log=[]
    def _invalidate_pbo(self):
        self.log.append("free");self._pbo=None;self.allocated=0
    def resize(self,width,height):  # a size change the window's resize callback did not report
        self.renderer._screen_width,self.renderer._screen_height=width,height
    def get_frame(self):
        w,h=self.renderer._screen_width,self.renderer._screen_height
        if self._pbo is None:self._pbo=object();self.allocated=w*h*3;self.log.append(("allocate",w,h))
        if w*h*3>self.allocated:raise RuntimeError("PBO overrun")  # the real failure is a GL error or a CUDA fault
        return SimpleNamespace(numpy=lambda:np.zeros((h,w,3),np.uint8))

def test_the_capture_guard_frees_the_buffer_when_the_framebuffer_size_changed_and_only_then(workflow):
    unguarded=CaptureViewer(1280,720);unguarded.get_frame();unguarded.resize(2880,1659)
    with pytest.raises(RuntimeError,match="overrun"):unguarded.get_frame()  # what the guard prevents: small -> large without the resize callback
    viewer=CaptureViewer(1280,720)
    assert workflow.guard_capture(viewer) is False and viewer.log==[]  # nothing allocated yet: the first capture sizes it
    viewer.get_frame()
    assert workflow.guard_capture(viewer) is False and viewer.log==[("allocate",1280,720)]  # same size: kept
    viewer.resize(2880,1659)  # small -> large
    assert workflow.guard_capture(viewer) is True and viewer.log[-2:]==["context","free"]  # freed with the GL context current, before the read
    viewer.get_frame();assert viewer.log[-1]==("allocate",2880,1659)
    before=len(viewer.log)
    assert workflow.guard_capture(viewer) is False and len(viewer.log)==before  # large -> same: kept
    viewer.resize(1280,720)
    assert workflow.guard_capture(viewer) is True  # large -> small is a change too: the buffer always matches exactly
    viewer.get_frame();viewer.resize(1280,720)
    assert workflow.guard_capture(viewer) is False
    stranger=CaptureViewer(640,360);stranger.get_frame()  # a buffer allocated before the guard ever saw this viewer: its size is unknown, so it is renewed once
    assert workflow.guard_capture(stranger) is True and workflow.guard_capture(stranger) is False

def test_the_video_and_gui_preview_readers_both_guard_the_shared_viewer_before_reading(workflow,tmp_path,monkeypatch):
    viewer=CaptureViewer(1280,720);monkeypatch.setattr(workflow,"_shared_visualizer",SimpleNamespace(_viewer=viewer))
    recorder=SimpleNamespace(_get_frame=lambda:viewer.get_frame().numpy());audit=workflow.install_canonical_frames(SimpleNamespace(video_recorders=[recorder]))
    preview=lambda:workflow.preview_frame(tmp_path)  # the CPU viewer's startup frame reads the same shared window through the same guard
    import imageio.v2 as imageio
    def preview_size():return imageio.imread(tmp_path/"gui-preview.png").shape[:2]
    recorder._get_frame();assert viewer.log==[("allocate",1280,720)]  # evidence at the pinned size
    viewer.resize(2880,1659);preview()  # the window is back at the user's size (small -> large)
    assert viewer.log[-3:]==["context","free",("allocate",2880,1659)] and preview_size()==(1659,2880)
    n=len(viewer.log);preview();assert len(viewer.log)==n  # large -> same
    viewer.resize(1280,720);recorder._get_frame()  # the next mission pins it again: the video reader frees it too, before reading
    assert viewer.log[-3:]==["context","free",("allocate",1280,720)] and audit.captured==2 and audit.resized==0
    viewer.resize(2880,1659);recorder._get_frame()  # an unpinned size mid-clip: still no overrun, and still counted as resized (the audit stays fail-closed)
    assert audit.resized==1 and audit.summary(8,2,1200,4,(720,1280,3))["complete"] is False
    # a viewer that cannot be guarded is an error for the clip (fail closed) and for the preview frame (the CPU viewer reports it), never a silent unguarded read
    broken=SimpleNamespace(renderer=None);monkeypatch.setattr(workflow,"_shared_visualizer",SimpleNamespace(_viewer=broken))
    with pytest.raises(AttributeError):recorder._get_frame()
    (tmp_path/"gui-preview.png").unlink()
    with pytest.raises(AttributeError):preview()
    assert not (tmp_path/"gui-preview.png").exists()

def test_commit_publishes_the_live_policy_every_25_updates_only_for_a_viewer_run(workflow,monkeypatch):
    monkeypatch.setattr(torch.cuda,"max_memory_reserved",lambda:0);taken=[]
    runner=SimpleNamespace(logger=SimpleNamespace(log=lambda **fields:None),alg=SimpleNamespace(learning_rate=.0001,get_policy=lambda:SimpleNamespace(output_std=0.)),
        cfg={"num_steps_per_env":2},current_learning_iteration=0)
    trainer=SimpleNamespace(args=SimpleNamespace(viewer=True,start_completed=0),schedule=Schedule(),runner=runner,completed=0,
        env=SimpleNamespace(env=SimpleNamespace(completed_updates=0),completed_updates=0,num_envs=4),publish_live=lambda:taken.append(trainer.completed))
    for completed in (1,2,24,25,26,49,50,75):
        trainer.completed=completed;workflow.Trainer.commit(trainer,{"loss":1.},.1,.1)
    assert taken==[25,50,75]
    trainer.args.viewer=False;trainer.completed=100;workflow.Trainer.commit(trainer,{"loss":1.},.1,.1)
    assert taken==[25,50,75]  # no viewer asked for: nothing is published

# ---- Live CPU preview: a headless GPU learner, one independent viewer, explicit artifact paths, speed fields ------------------------

@pytest.fixture
def viewer(workflow):
    import live_viewer
    return live_viewer

class Ticker:
    """A clock that only moves when something sleeps or works: no test of pacing or waiting ever waits."""
    def __init__(self):self.now=0.;self.slept=[]
    def __call__(self):return self.now
    def sleep(self,seconds):self.slept.append(seconds);self.now+=seconds

def test_gui_keeps_the_learner_headless_and_asks_for_the_one_cpu_viewer(workflow,tmp_path,monkeypatch):
    teacher_file(workflow,tmp_path,monkeypatch);seen=[];recording_train(workflow,monkeypatch,seen)
    run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"shown"),"--gui")
    run_cli(workflow,monkeypatch,"train","--run",str(tmp_path/"plain"))
    assert [(s["gui"],s["viewer"]) for s in seen]==[(False,True),(False,False)]  # the GPU job never owns a window; --gui only adds the viewer

def test_a_frozen_evaluation_creates_no_default_run_folder_and_a_diagnostic_one_creates_its_own(workflow,tmp_path,monkeypatch):
    monkeypatch.setattr(workflow,"run_trial",fake_trial_factory(workflow));teacher_file(workflow,tmp_path,monkeypatch)
    run,pt,freeze_path=frozen_checkpoint(tmp_path,500,0);before=sorted(os.listdir(tmp_path/"runs/delivery"))
    run_cli(workflow,monkeypatch,"evaluate","--checkpoint",str(pt),"--scope",CURRENT_STAGE,"--gui")  # no --run: boundary evidence has one home, beside its freeze record
    assert (run/"model_500"/CURRENT_STAGE/"READY.json").is_file() and sorted(os.listdir(tmp_path/"runs/delivery"))==before
    copy=run/"copy.pt";shutil.copy(pt,copy);diagnostic=tmp_path/"runs/delivery/diagnostic"
    run_cli(workflow,monkeypatch,"evaluate","--checkpoint",str(copy),"--run",str(diagnostic),"--scope",CURRENT_STAGE,"--gui")
    assert read_json(diagnostic/CURRENT_STAGE/"evaluation.json")["gate_scope"]=="diagnostic"  # created on demand, and only for diagnostics

def test_the_preview_world_is_one_cpu_evidence_style_world_and_a_batch_is_unchanged(workflow,tmp_path,monkeypatch):
    native_standins(workflow,monkeypatch,tmp_path)
    shown=workflow.make_cfg(batch_args(1,gui=True,preview=True,device="cpu",num_envs=1),replay_seed(1,True),0)  # a seed whose replay draw would have picked stage 1
    assert (shown.level,shown.evaluation,shown.defer_rough_reset,shown.scene.num_envs,shown.gui_training)==(1,True,False,1,True)  # no replay, no near-goal sample, no deferral
    assert shown.sim.device=="cpu" and shown.sim.physics.solver_cfg.use_mujoco_cpu is True
    assert (shown.sim.physics.solver_cfg.nconmax,shown.sim.physics.solver_cfg.njmax,shown.sim.render_interval)==(64,256,8)  # frozen contact limits; 25 fps nominal
    batch=workflow.make_cfg(batch_args(1),replay_seed(1,False),0)
    assert (batch.evaluation,batch.defer_rough_reset,batch.scene.num_envs)==(False,True,4)
    assert "device" not in vars(batch.sim) and "use_mujoco_cpu" not in vars(batch.sim.physics.solver_cfg)  # the GPU learner keeps its defaults untouched

def test_a_preview_world_draws_evaluation_seeds_on_the_cpu_and_a_batch_keeps_the_gpu_and_the_train_split(workflow,tmp_path,monkeypatch):
    native=native_standins(workflow,monkeypatch,tmp_path);options=[];folder=tmp_path/"worlds";folder.mkdir()
    module=sys.modules["isaaclab.app"];original=module.launch_simulation
    module.launch_simulation=lambda cfg,opts:(options.append(opts),original(cfg,opts))[1]
    workflow.EpisodeEnv(batch_args(0,preview=True,device="cpu",num_envs=1),folder).close()
    workflow.EpisodeEnv(batch_args(0),folder).close()
    assert [o["device"] for o in options]==["cpu","cuda:0"]
    assert [c.seed for c in native.cfgs]==[scenario_seed(7,0,"evaluation"),scenario_seed(7,0,"train")]  # preview maps never repeat a training batch's

def test_the_glass_helper_is_attached_after_every_bind_of_a_recorded_world_and_never_blocks_one(workflow,tmp_path,monkeypatch,capsys):
    native=native_standins(workflow,monkeypatch,tmp_path);calls=[];folder=tmp_path/"glass";folder.mkdir()
    monkeypatch.setitem(sys.modules,"loadshift_q.glass_visual",fake_module("loadshift_q.glass_visual",attach_glass=lambda viewer,env:calls.append((viewer,env))))
    training=workflow.EpisodeEnv(batch_args(0),folder)  # no window: nothing to dress
    assert calls==[] and training.glass is None and "glass" not in training.scenario
    training.close()
    window=SimpleNamespace(_viewer=SimpleNamespace(gui=None,set_model=lambda m:None,set_visible_worlds=lambda w:None,register_ui_callback=lambda cb,position=None:None),
        _set_scene_data_provider=lambda p:None,_apply_model_visualization_options=lambda:None,cfg=object())
    native.visualizers=[window];monkeypatch.setattr(workflow,"pin_recording_window",lambda viz:{"framebuffer":[1280,720]})
    monkeypatch.setitem(sys.modules,"isaaclab_newton.physics.newton_manager",fake_module("isaaclab_newton.physics.newton_manager",
        NewtonManager=SimpleNamespace(get_model=lambda:"model",get_state_0=lambda:"state")))
    recorded=workflow.EpisodeEnv(batch_args(0),folder,record_dir=tmp_path/"clip")
    assert len(calls)==1 and calls[0][0] is window._viewer and calls[0][1] is recorded.env and recorded.scenario["glass"]=="attached"
    recorded.resume(recorded.suspend())  # the same window is rebound to a new model: dressed again, after the model is ready
    assert len(calls)==2 and calls[1][1] is recorded.env and calls[1][1] is not calls[0][1]
    native.visualizers=[];later=workflow.EpisodeEnv(batch_args(0),folder)  # the headless learner is rebuilt after evidence created the window: never bound to it
    assert later.env.sim.visualizers==[] and later.env.sim.cfg.visualizer_cfgs==[] and len(calls)==2 and later.glass is None
    later.close()
    monkeypatch.setitem(sys.modules,"loadshift_q.glass_visual",None)  # a helper that is not there yet: plain view, named, mission unharmed
    recorded.resume(recorded.suspend());assert recorded.scenario["glass"].startswith("skipped: ") and "loadshift_q.glass_visual" in recorded.scenario["glass"]
    def broken(viewer,env):raise RuntimeError("no material")
    monkeypatch.setitem(sys.modules,"loadshift_q.glass_visual",fake_module("loadshift_q.glass_visual",attach_glass=broken))
    recorded.resume(recorded.suspend())
    assert "skipped: RuntimeError: no material" in recorded.scenario["glass"] and "Glass visual skipped" in capsys.readouterr().err

def test_artifact_paths_name_every_generation_path_absolutely_and_the_manifest_links_them(workflow,tmp_path,monkeypatch):
    stubbed_native(workflow,monkeypatch);source=saved_policy(tmp_path)
    run=tmp_path/"runs/delivery/pathrun";run.mkdir()
    workflow.Trainer(native_args(start_completed=1500,episode_start=215955,mode="continue"),run,source).prepare()  # written at startup, before the environment exists
    paths=read_json(run/"artifact-paths.json");root=run.resolve()
    assert paths["run"]==str(root) and Path(paths["run"]).is_absolute() and paths["run_name"]=="pathrun" and (paths["stage"],paths["start_completed"])==(1,1500)
    assert paths["frozen_checkpoint"]==str(root/"model_{N}.pt") and paths["freeze_record"]==str(root/"model_{N}"/"freeze.json")  # the frozen layout, unchanged
    for scope in (CURRENT_STAGE,FULL_SWEEP):
        base=root/"model_{N}"/FULL_SWEEP  # the current-stage missions are included in the one sweep
        assert (paths[scope]["dir"],paths[scope]["ready"],paths[scope]["evaluation"])==(str(base),str(base/"READY.json"),str(base/"evaluation.json"))
        assert paths[scope]["video"]==str(base/"trial-{i}"/"mission-labeled.mp4") and paths[scope]["timeseries"]==str(base/"trial-{i}"/"timeseries.json")
        assert paths[scope]["raw_video"]==str(base/"trial-{i}"/"mission_0000.mp4")
    assert (paths[CURRENT_STAGE]["trials"],paths[FULL_SWEEP]["trials"])==(2,2)
    nxt=paths["next_boundary"];assert (nxt["stage_updates"],nxt["checkpoint"],nxt["full_sweep_dir"])==(2000,str(root/"model_2000.pt"),str(root/"model_2000"/FULL_SWEEP))
    gui=paths["gui"];assert gui["source"]=='actual GPU batch' and gui["policy_replay"] is False and gui["first_frame"]==str(root/"gui-preview.png")
    assert gui["viewer_status"]==str(root/"viewer-status.json") and paths["interrupt_checkpoint"]==str(root/"interrupt_{N}.pt")
    assert paths["git_archive_relative"]=="training/pathrun/stage1/u<NNNN>-v<trainlog>/" and "git_archive" not in paths  # people read training/ (2026-10-11)
    manifest=read_json(run/"manifest.json");assert manifest["artifact_paths"]==str(root/"artifact-paths.json") and manifest["evidence_index"]==str(root/"evidence-index.json")
    assert manifest["live_gui"]["gpu_jobs"]==1 and manifest["live_gui"]["policy_replay"] is False and manifest["retry_episode"] is None
    stage3=SimpleNamespace(folder=run,args=SimpleNamespace(level=2,start_completed=0),schedule=Schedule())  # a full sweep covers stages 1..current twice
    deep=workflow.Trainer.artifact_paths(stage3);assert (deep["stage"],deep[CURRENT_STAGE]["trials"],deep[FULL_SWEEP]["trials"])==(3,6,6)

def test_the_live_policy_is_a_nonboundary_pair_the_viewer_can_verify_and_recovery_cannot_see(workflow,viewer,tmp_path,capsys):
    trainer,folder,log=fake_trainer(workflow,tmp_path,Schedule(2,4),start=4);trainer.prepare();trainer.completed=4
    trainer.publish_live_policy();trainer.completed=6;trainer.publish_live_policy()
    gui=folder/"gui";record=read_json(gui/"live-policy.json")
    assert (record["version"],record["completed_updates"],record["nonboundary"],record["recovery_source"])==(2,6,True,False)
    assert record["sha256"]==digest(gui/"live-policy.pt") and (record["level"],record["master_seed"],record["stage"])==(0,7,1)
    saved=torch.load(gui/"live-policy.pt",weights_only=True)["infos"]
    assert saved["live_preview"] is True and saved["nonboundary"] is True and saved["completed_updates"]==6
    assert sorted(p.name for p in gui.iterdir())==["live-policy.json","live-policy.pt"]  # no temporary file is left behind
    assert not list(folder.glob("model_*")) and trainer.durable["path"]==trainer.checkpoint and scan_evidence(folder)["checkpoints"]==[]  # recovery and review cannot see it
    found,data=viewer.read_live_policy(folder);assert found==record and hashlib.sha256(data).hexdigest()==record["sha256"]
    (gui/"live-policy.pt").write_bytes(b"replaced after its record was written")  # caught between the file and its record: skipped, never mixed
    assert viewer.read_live_policy(folder) is None
    trainer.save_checkpoint=lambda path,infos:(_ for _ in ()).throw(OSError("disk full"))
    trainer.publish_live();assert "Live policy not published: OSError: disk full" in capsys.readouterr().err  # a view of the learner, never part of it

def test_recovery_refuses_a_live_preview_snapshot(workflow,tmp_path,monkeypatch,capsys):
    run=tmp_path/"runs/delivery/failed";(run/"gui").mkdir(parents=True)
    def save(path,count,**extra):
        torch.save({"iter":count,"infos":dict(schema=SCHEMA,pipeline=PIPELINE,counter_scope="stage",completed_updates=count,level=0,cargo_mass=8.,mission_distance=2.,
            next_episode=9,master_seed=7,**extra)},path);return path
    failed=save(run/"interrupt_320.pt",320);live=save(run/"gui"/"live-policy.pt",320,live_preview=True,nonboundary=True)
    write_json(run/"state.json",{"status":"awaiting_correction","completed_updates":320,"level":0,"checkpoint":str(failed)})
    teacher_file(workflow,tmp_path,monkeypatch);seen=[];recording_train(workflow,monkeypatch,seen)
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"correct","--run",str(run),"--checkpoint",str(live))
    assert "never a recovery source" in capsys.readouterr().err
    write_json(run/"state.json",{"status":"awaiting_correction","completed_updates":320,"level":0,"checkpoint":str(live)})  # a state that named it durable would be refused too
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"continue","--run",str(run))
    assert "never a recovery source" in capsys.readouterr().err and seen==[]

def test_a_viewer_run_publishes_the_first_snapshot_launches_one_viewer_and_closing_ends_it_without_a_stop(workflow,viewer,tmp_path,monkeypatch,capsys):
    stubbed_native(workflow,monkeypatch);source=saved_policy(tmp_path);launched=[];exits=[]
    monkeypatch.setattr(viewer,"launch",lambda run,**kw:(launched.append(Path(run)),{"status":"running","pid":4242})[1])
    monkeypatch.setattr(viewer,"request_exit",lambda run,**kw:exits.append(Path(run)))
    run=tmp_path/"runs/delivery/viewed";run.mkdir()
    trainer=workflow.Trainer(native_args(start_completed=1500,episode_start=215955,mode="continue",viewer=True),run,source);trainer.prepare()
    assert launched==[run] and read_json(run/"gui/live-policy.json")["completed_updates"]==1500  # the viewer starts after its first snapshot exists
    assert read_json(run/"manifest.json")["live_preview"]["requested"] is True and trainer.viewer["pid"]==4242
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])=={"live_preview":"running","pid":4242,"policy_version":1}
    trainer.close()
    assert exits==[run] and not (run/"control.json").exists()  # the learner ending closes the viewer; no stop is ever written for it
    plain=tmp_path/"runs/delivery/plain";plain.mkdir();quiet=workflow.Trainer(native_args(start_completed=1500,episode_start=215955,mode="continue"),plain,source)
    quiet.prepare();quiet.close()
    assert launched==[run] and exits==[run] and not (plain/"gui").exists()  # no --gui: no snapshot, no viewer, nothing to close
    monkeypatch.setattr(viewer,"launch",lambda run,**kw:(_ for _ in ()).throw(RuntimeError("viewer exited at once (code 1): ImportError")))
    failing=tmp_path/"runs/delivery/failing";failing.mkdir()
    survivor=workflow.Trainer(native_args(start_completed=1500,episode_start=215955,mode="continue",viewer=True),failing,source);survivor.prepare()  # learning does not depend on its view
    assert "Live preview not started: RuntimeError: viewer exited at once" in capsys.readouterr().err and survivor.viewer is None and survivor.completed==1500

def test_the_viewer_is_launched_once_through_the_native_launcher_and_closed_without_a_stop(workflow,viewer,tmp_path,monkeypatch):
    run=tmp_path/"run";run.mkdir()
    command=viewer.launcher_command(run,4321,1790000000.5,python="C:/py thon/python.exe")
    script=command[-1]
    assert command[1:5]==["-NoProfile","-ExecutionPolicy","Bypass","-Command"] and viewer.quote("it's")=="'it''s'"
    assert "gui_learning.ps1" in script and "-Mode Detach" in script and "-Program 'C:/py thon/python.exe'" in script  # quoting survives a space
    assert "'--parent-pid','4321'" in script and "'--parent-created','1790000000.5'" in script and "live_viewer.py" in script
    assert str(run/"gui"/"viewer.stdout.log") in script and str(run/"gui"/"viewer.stderr.log") in script and "-StartupSeconds 3" in script
    gui=viewer.gui_dir(run);gui.mkdir();write_json(gui/viewer.EXIT,{"stale":True});calls=[]
    def started(cmd,**kw):calls.append(cmd);return SimpleNamespace(returncode=0,stdout='noise\n{"status":"running","pid":777}\n',stderr="")
    assert viewer.launch(run,parent_pid=os.getpid(),runner=started)["pid"]==777 and len(calls)==1 and not (gui/viewer.EXIT).exists()  # a stale exit request is cleared
    import psutil
    me=psutil.Process();write_json(run/"viewer-status.json",{"pid":me.pid,"created":me.create_time()})
    assert viewer.launch(run,runner=started)["status"]=="already-running" and len(calls)==1  # one viewer per run
    write_json(run/"viewer-status.json",{"pid":me.pid,"created":me.create_time()-500})  # a recycled pid is not our viewer
    viewer.launch(run,parent_pid=os.getpid(),runner=started);assert len(calls)==2
    died=lambda cmd,**kw:SimpleNamespace(returncode=2,stdout=json.dumps({"status":"exited_early","exit_code":1,"stderr_tail":"ImportError: x"}),stderr="")
    with pytest.raises(RuntimeError,match="exited at once"):viewer.launch(tmp_path/"other",parent_pid=os.getpid(),runner=died)
    nothing=lambda cmd,**kw:SimpleNamespace(returncode=1,stdout="",stderr="boom")
    with pytest.raises(RuntimeError,match="no result"):viewer.launch(tmp_path/"third",parent_pid=os.getpid(),runner=nothing)
    clean=tmp_path/"clean";clean.mkdir();assert viewer.request_exit(clean) is True and not (clean/"gui").exists()  # no viewer was ever started here
    states=iter([True,True,False]);monkeypatch.setattr(viewer,"alive",lambda pid,created=None:next(states));clock=Ticker()
    write_json(run/"viewer-status.json",{"pid":99,"created":1.})
    assert viewer.request_exit(run,sleep=clock.sleep,clock=clock) is True  # it closes by itself after two polls
    assert read_json(gui/viewer.EXIT)["human_stop"] is False and not (run/"control.json").exists()
    terminated=[];monkeypatch.setattr(viewer,"alive",lambda pid,created=None:True);monkeypatch.setattr(psutil,"Process",lambda pid:SimpleNamespace(terminate=lambda:terminated.append(pid)))
    assert viewer.request_exit(run,wait=1.,sleep=clock.sleep,clock=clock) is False and terminated==[99]  # stuck: terminated after the grace, only that pid
    assert read_json(run/"viewer-status.json")["state"]=="terminated" and not (run/"control.json").exists()

def test_a_second_viewer_for_the_same_run_exits_without_touching_the_first_ones_status(viewer,tmp_path):
    from filelock import FileLock
    run=tmp_path/"run";gui=viewer.gui_dir(run);gui.mkdir(parents=True);write_json(run/"viewer-status.json",{"pid":1,"state":"running"})
    with FileLock(str(gui/viewer.LOCK)):
        assert viewer.execute(run,os.getpid(),None)==3
    assert read_json(run/"viewer-status.json")=={"pid":1,"state":"running"}

def test_the_pacer_keeps_a_monotonic_fixed_rate_and_resynchronizes_instead_of_bursting(viewer):
    clock=Ticker();pacer=viewer.Pacer(clock=clock,sleep=clock.sleep);times=[];dues=[]
    for _ in range(50):
        clock.now+=.004;pacer.wait();times.append(clock.now);dues.append(pacer.due)  # each step does 4 ms of work
    assert all(abs(b-a-viewer.CONTROL_DT)<1e-9 for a,b in zip(times,times[1:])) and pacer.late==0  # 50 Hz however fast the steps are
    assert dues==sorted(dues)
    clock.now+=1.;pacer.wait()  # a one second stall (a map rebuild)
    assert pacer.late==1 and pacer.due==clock.now and len(clock.slept)==50  # resynchronized: no burst of catch-up steps, nothing slept
    clock.now+=.004;pacer.wait();assert abs(clock.slept[-1]-.016)<1e-9  # and the fixed rate resumes from the new origin
    pacer.reset();clock.now+=3.;pacer.wait();assert pacer.late==1  # reset starts a new origin without counting a late step

def test_the_panel_states_the_learner_count_and_the_shown_snapshot_separately(viewer):
    lines=viewer.hud_lines({"worlds":8192,"stage":2,"learner_updates":1537,"policy_version":3,"policy_updates":1500,"seed":991,"family":"slope"})
    assert lines[0]=="Learner (GPU, 8192 worlds): stage 2, update 1537 of this stage"
    assert lines[1]=="Shown policy: snapshot v3 from update 1500 (37 updates behind)"  # two different numbers, never merged
    assert lines[2]=="This world: CPU physics, 1 fresh full 2 m mission, slope, seed 991" and lines[3]=="A preview: not a training world, not evidence"
    assert all("\u2014" not in line for line in lines)
    assert "behind" not in viewer.hud_lines({"learner_updates":1500,"policy_updates":1500})[1]
    assert viewer.hud_lines({})[0]=="Learner (GPU, n/a worlds): stage n/a, update n/a of this stage"  # nothing known yet: stated, not invented

class ViewerWindow:
    def __init__(self):self.open=True
    def is_running(self):return self.open

class ViewerEnv:
    """EpisodeEnv stand-in: scripted missions, a GL window that can be closed, the panel's save-stop flag. A runaway loop fails the test."""
    def __init__(self,native,args,folder):
        self.native=native;self.args=args;self.folder=folder;self.device="cpu";self.episode=args.episode_start;self.window=ViewerWindow();self.closed=0;self.mission_steps=0
        self.env=SimpleNamespace(stop_requested=False,sim=SimpleNamespace(visualizers=[self.window],render=lambda:native.log.append("render")))
        self.scenario={"seed":scenario_seed(args.seed,self.episode,"evaluation"),"family":"flat"};native.seeds.append(self.scenario["seed"])
    def get_observations(self):return {}
    def step(self,actions):
        self.native.total+=1;self.mission_steps+=1
        assert self.native.total<400,"the viewer loop never ended"
        if self.native.on_step:self.native.on_step(self)
        done=self.mission_steps>=self.native.length
        if done:self.episode+=1
        return {},torch.zeros(1),torch.tensor([done]),{}
    def suspend(self):self.native.log.append("suspend");return {"stop":False}
    def resume(self,state):
        self.native.log.append("resume");self.mission_steps=0
        self.scenario={"seed":scenario_seed(self.args.seed,self.episode,"evaluation"),"family":"flat"};self.native.seeds.append(self.scenario["seed"]);return {}
    def close(self):self.closed+=1

class ViewerNative:
    """scripts/delivery_workflow.py as the preview loop uses it."""
    MISSION_STEPS=50
    def __init__(self,length=4,on_step=None):
        self.length=length;self.on_step=on_step;self.log=[];self.total=0;self.seeds=[];self.loaded=[];self.frames=[];self.panels=[];self.viewer_closed=0;self.env=None
        self._shared_visualizer=SimpleNamespace(_viewer=SimpleNamespace(register_ui_callback=lambda callback,position=None:self.panels.append(callback)))
    def EpisodeEnv(self,args,folder):self.env=ViewerEnv(self,args,folder);return self.env
    def runner_for(self,env):return SimpleNamespace(get_inference_policy=lambda device:(lambda obs:None))
    def load_policy(self,runner,path):self.loaded.append(Path(path).read_bytes())
    def preview_frame(self,run):(Path(run)/"gui-preview.png").write_bytes(b"png");self.frames.append(self.total)
    def close_shared_viewer(self):self.viewer_closed+=1

def publish_snapshot(viewer,run,version,updates,level=0):
    gui=viewer.gui_dir(run);gui.mkdir(parents=True,exist_ok=True);data=f"weights v{version}".encode();(gui/viewer.POLICY).write_bytes(data)
    write_json(gui/viewer.VERSION,{"version":version,"completed_updates":updates,"stage":level+1,"level":level,"cargo_mass":8.,"mission_distance":2.,"master_seed":7,
        "sha256":hashlib.sha256(data).hexdigest()})

def make_preview(viewer,folder,monkeypatch,native,learner="training"):
    run=Path(folder);run.mkdir(parents=True,exist_ok=True);publish_snapshot(viewer,run,1,1500)
    write_json(run/"state.json",{"status":learner,"completed_updates":1537,"stage":1});write_json(run/"manifest.json",{"num_envs":8192})
    for name,value in (("POLL_STEPS",3),("FRAME_AFTER",2),("HOLD_S",.08)):monkeypatch.setattr(viewer,name,value)
    clock=Ticker();status=viewer.Status(run,os.getpid(),clock=clock)
    return run,viewer.Preview(native,run,(os.getpid(),None),status,pacer=viewer.Pacer(clock=clock,sleep=clock.sleep),sleep=clock.sleep,clock=clock)

def test_the_preview_shows_fresh_missions_adopts_newer_snapshots_between_them_and_ends_with_its_learner_without_a_stop(viewer,tmp_path,monkeypatch):
    def hook(env):
        if native.total==2:publish_snapshot(viewer,run,2,1525)  # a newer snapshot appears in the middle of mission 1: it must wait for mission 2
        if native.total==10:write_json(viewer.gui_dir(run)/viewer.EXIT,{"human_stop":False})  # the learner ends normally
    native=ViewerNative(4,hook);run,preview=make_preview(viewer,tmp_path/"run",monkeypatch,native)
    assert preview.start() is None and native.loaded==[b"weights v1"] and len(native.panels)==1
    args=preview.env.args
    assert (args.device,args.preview,args.num_envs,args.episode_start)==("cpu",True,1,viewer.EPISODE_BASE) and args.gui is True
    assert preview.run()=="exit-requested"
    assert native.loaded==[b"weights v1",b"weights v2"] and preview.version["version"]==2 and native.log.count("resume")==2  # adopted between missions only
    assert native.seeds==[scenario_seed(7,viewer.EPISODE_BASE+k,"evaluation") for k in range(3)] and len(set(native.seeds))==3  # a fresh map every mission
    assert native.frames==[2] and read_json(run/"viewer-status.json")["first_frame"]=="gui-preview.png"  # one startup frame, not one per mission
    shown=preview.shown();assert (shown["learner_updates"],shown["policy_version"],shown["policy_updates"],shown["worlds"])==(1537,2,1525,8192)
    assert not (run/"control.json").exists()  # the learner ending is never a stop request
    preview.close();assert preview.env.closed==1 and native.viewer_closed==1

@pytest.mark.parametrize("how,act",[("window-closed",lambda env:setattr(env.window,"open",False)),("save-stop",lambda env:setattr(env.env,"stop_requested",True))])
def test_closing_the_window_or_pressing_save_stop_is_forwarded_as_the_human_stop(viewer,tmp_path,monkeypatch,how,act):
    native=ViewerNative(4,lambda env:act(env) if native.total==2 else None);run,preview=make_preview(viewer,tmp_path/"run",monkeypatch,native)
    preview.start();assert preview.run()==how
    control=read_json(run/"control.json");assert (control["action"],control["source"],control["reason"])==("stop","live-preview",how)

def test_a_closed_window_reported_by_the_environment_is_a_human_stop_too(viewer,tmp_path,monkeypatch):
    def hook(env):
        if native.total==3:raise KeyboardInterrupt("GUI window closed; preserve last completed PPO update")  # what EpisodeEnv.step raises
    native=ViewerNative(4,hook);run,preview=make_preview(viewer,tmp_path/"run",monkeypatch,native)
    preview.start();assert preview.run()=="window-closed" and read_json(run/"control.json")["action"]=="stop"

def test_the_learner_ending_never_becomes_a_human_stop_even_when_the_window_closes_with_it(viewer,tmp_path,monkeypatch):
    native=ViewerNative(4);run,preview=make_preview(viewer,tmp_path/"one",monkeypatch,native,learner="awaiting_stage_change")  # a promotion ended the learner
    preview.start();preview.env.window.open=False
    assert preview.run()=="producer-finished" and not (run/"control.json").exists()  # its end is checked before the window
    monkeypatch.setattr(viewer,"alive",lambda pid,created=None:False)
    run2,second=make_preview(viewer,tmp_path/"two",monkeypatch,ViewerNative(4))
    second.start();second.env.window.open=False;assert second.run()=="parent-exited" and not (run2/"control.json").exists()  # a crashed learner: the same
    monkeypatch.setattr(viewer,"alive",lambda pid,created=None:True)
    def late(env):  # the learner finishes between two file checks and the user closes the window right then
        if racing.total==2:write_json(run3/"state.json",{"status":"stopped","completed_updates":9});env.window.open=False
    racing=ViewerNative(4,late);run3,third=make_preview(viewer,tmp_path/"three",monkeypatch,racing);monkeypatch.setattr(viewer,"POLL_STEPS",1000)
    third.start();assert third.run()=="window-closed" and not (run3/"control.json").exists()  # a stop on a finished run would only block its restart

def test_the_preview_waits_for_the_first_snapshot_and_gives_up_cleanly(viewer,tmp_path,monkeypatch):
    run=tmp_path/"run";run.mkdir();clock=Ticker();native=ViewerNative()
    preview=viewer.Preview(native,run,(os.getpid(),None),viewer.Status(run,os.getpid(),clock=clock),pacer=viewer.Pacer(clock=clock,sleep=clock.sleep),sleep=clock.sleep,clock=clock)
    monkeypatch.setattr(viewer,"START_WAIT_S",1.)
    with pytest.raises(TimeoutError,match="no live policy"):preview.start()
    assert native.env is None  # no world was built for a policy that never came
    monkeypatch.setattr(viewer,"alive",lambda pid,created=None:False)
    assert preview.start()=="parent-exited" and native.env is None  # the learner ended before its first snapshot: nothing to show
    preview.close();assert native.viewer_closed==1  # nothing built: still safe

def test_a_retried_zero_update_child_never_replays_the_episodes_its_predecessor_used(workflow,tmp_path,monkeypatch):
    run=promoted_run(tmp_path);teacher_file(workflow,tmp_path,monkeypatch);children=[]
    plan=[{"status":"awaiting_correction","bootstrap_failed":True,"user_stopped":False,"completed_updates":0,"level":1,"lineage":{"next_episode":50},"next_episode":49},  # bootstrap failure
        {"status":"training","completed_updates":0,"level":1,"next_episode":61},  # a hard crash: only the top-level number survives
        {"status":"awaiting_correction","completed_updates":0,"level":1,"lineage":{"next_episode":10},"next_episode":10},  # behind the handoff: its own number stays
        {"status":"stopped","user_stopped":True,"completed_updates":0,"level":1,"lineage":{"next_episode":70}}]  # a human stop
    def fake_train(args,folder,source,pretrained=False):
        children.append((folder,dict(vars(args))))
        if len(children)<=len(plan):write_json(folder/"state.json",plan[len(children)-1])
        return source,0
    monkeypatch.setattr(workflow,"train",fake_train)
    for _ in range(4):run_cli(workflow,monkeypatch,"resume","--run",str(run));time.sleep(.01)
    with pytest.raises(SystemExit):run_cli(workflow,monkeypatch,"resume","--run",str(run))  # the human stop is not retried implicitly
    assert len(children)==4
    run_cli(workflow,monkeypatch,"resume","--run",str(run),"--resume-user-stop")
    assert [args["episode_start"] for _,args in children]==[28,50,61,28,70]  # max(handoff, predecessor), whatever ended the predecessor
    sources=[(args["retry_episode"] or {}).get("source") for _,args in children]
    assert sources==[None,"consumer state.lineage.next_episode","consumer state.next_episode","handoff lineage.next_episode","consumer state.lineage.next_episode"]
    second=children[1][1]["retry_episode"];assert (second["consumer"],second["consumer_next_episode"],second["handoff_next_episode"])==(str(children[0][0]),50,28)
    assert all(args["stage_entry"]==children[0][1]["stage_entry"] and args["start_completed"]==0 for _,args in children)  # only the episode moves, never the counter

def test_speed_fields_reach_the_trial_metrics_the_hud_and_the_success_verdict(workflow,tmp_path,monkeypatch):
    local=SimpleNamespace(gui=True,level=0,seed=7,cargo_mass=8.,distance=2.,schedule=Schedule());(tmp_path/"x.pt").write_bytes(b"frozen policy")
    def trial(name,final):
        recorded_mission(workflow,monkeypatch,final=final)
        return workflow.run_trial(local,tmp_path/name,tmp_path/"x.pt",False,False,0)
    ok=trial("ok",FINAL)
    assert (ok["approach_time_s"],ok["approach_deadline_s"],ok["speed_verified"],ok["success"])==(4.2,8.,True,True)
    slow=trial("slow",{**FINAL,"approach_time_s":9.5,"speed_verified":False})
    assert (slow["approach_time_s"],slow["speed_verified"],slow["success"])==(9.5,False,False)  # it arrived, but past the stage budget
    with pytest.raises(KeyError,match="approach_time_s"):trial("lacking",{k:v for k,v in FINAL.items() if k not in workflow.SPEED_KEYS})  # fails loudly, not as unusable READY evidence
    assert workflow.speed_ok({"arrived":True}) and workflow.speed_ok({"speed_verified":None}) and not workflow.speed_ok({"speed_verified":False})
    lines=workflow.hud_lines(Path("model_500.pt"),0,7,1.5,FINAL)
    assert len(lines)==6 and lines[3]=="Approach 4.2s of 8.0s allowed | speed verified" and "Stage 1" in lines[0]  # + stop and foot lines
    assert workflow.approach_line(ROW)=="Approach 3.0s of 8.0s allowed | speed pending"
    assert workflow.approach_line({**FINAL,"speed_verified":False}).endswith("NOT verified")
    assert workflow.approach_line({**ROW,"approach_time_s":None,"speed_verified":False})=="Approach n/a of 8.0s allowed | speed pending"  # still walking: not a verdict
    assert workflow.approach_line({})=="Approach speed: no stage budget reported" and all("\u2014" not in line for line in lines)


def test_goal_reach_trial_separates_transport_from_docking_and_keeps_policy_io_of_failures(workflow,tmp_path,monkeypatch):
    """P0-A and P0-C (2026-10-11): a scripted-docking fall after a valid arrival is recorded apart and does not cancel the delivery;
    every mission, a failure too, keeps its actual policy inputs, actions and final termination terms; only a pass gets a teacher manifest."""
    from loadshift_q import goal_reach
    local=SimpleNamespace(gui=True,level=0,seed=7,cargo_mass=8.,distance=2.,schedule=Schedule(),task=goal_reach.TASK);(tmp_path/"x.pt").write_bytes(b"frozen policy")
    walk=[{**ROW,"time_s":.02*(i+1),"time_limit_s":24.,"arrival_time_s":None,"speed":.5,"distance":.6} for i in range(8)]
    arrive={**walk[0],"arrived":True,"arrival_time_s":.08,"time_s":.08,"distance":.2,"speed":.1}
    dock=[{**arrive,"time_s":.02*(i+5),"unsafe_body_contact":True,"roll_deg":50.} for i in range(4)]
    script=walk[:3]+[arrive]+dock
    recorded_mission(workflow,monkeypatch,final=script[-1],script=script)
    delivered=workflow.run_trial(local,tmp_path/"delivered",tmp_path/"x.pt",False,False,0)
    assert delivered["success"] and not delivered["fall"] and not delivered["cargo_loss"] and delivered["max_tilt_deg"]<45
    post=delivered["docking_diagnostic"]["post_arrival"]
    assert (post["rows"],post["fall"])==(4,True) and post["max_tilt_deg"]==pytest.approx(50.,abs=.1)  # the docking fall stays on record (body tilt: roll 50 and the arrival pitch)
    assert read_json(tmp_path/"delivered"/"teacher-trajectory.json")["dataset"]=="policy-io.npz"
    recorded_mission(workflow,monkeypatch,final=walk[-1],script=walk)
    failed=workflow.run_trial(local,tmp_path/"failed",tmp_path/"x.pt",False,False,0)
    assert not failed["success"] and not (tmp_path/"failed"/"teacher-trajectory.json").exists()
    io=np.load(tmp_path/"failed"/"policy-io.npz");meta=read_json(tmp_path/"failed"/"policy-io.json")
    assert io["actor_observation"].shape==(8,2) and io["raw_policy_action"].shape==io["applied_normalized_action"].shape==(8,12)
    assert np.isnan(io["actor_observation"][:,1]).all() and io["actor_observation"][-1,0]==7.  # NaN and the last pre-step input kept
    assert io["measured_time_s"].tolist()==pytest.approx([r["time_s"] for r in walk])
    assert meta["samples"]==meta["control_steps"]==8 and meta["numeric_success"] is False and "not teacher data" in meta["purpose"]
    assert meta["termination"]=={"ended_by_termination":True,"terms":{"time_out":False,"base_contact":True}}
    assert failed["policy_io"]["sha256"]==workflow.digest(tmp_path/"failed"/"policy-io.npz")


def test_absorbing_world_keeps_terminal_joint_target_against_new_policy_actions(workflow):
    env=rough_batch(workflow,ROUGH_SCRIPT)
    folded=torch.full((4,3),3.)
    env.step(folded)
    env.step(torch.full((4,3),-2.))
    assert env.wrapped.actions[1][2].tolist()==[3.,3.,3.]
    assert env.wrapped.actions[1][0].tolist()==[-2.,-2.,-2.]


@pytest.mark.parametrize('already_terminal',[False,True])
def test_nonfinite_active_world_fails_once_without_poisoning_healthy_rollouts(workflow,already_terminal):
    rows=batch_rows(10);rows[1][0]=float('nan');rows[2][0]=float('inf')
    terminals=[{'env_index':1,'arrived':True,'cargo_lost':False}] if already_terminal else []
    env=rough_batch(workflow,[([0,int(already_terminal),0,0],[1,1,1,1],rows,[0,1,1,0],terminals),
        ([0,0,0,0],[1,float('nan'),float('inf'),1],rows,[0,1,1,0],[])])
    ones=torch.ones(4,3)
    obs,reward,dones,extras=env.step(ones)
    assert obs['policy'].tolist()==[[10,10],[0,0],[0,0],[13,13]]
    assert reward.tolist()==[1,-4,-4,1] and dones.tolist()==[0,1,1,0]
    assert extras['time_outs'].tolist()==[False]*4 and env.episode==2
    assert [t['numerical_failure']['observation_components']['policy'] for t in env.history]==[[[0]],[[0]]]
    assert all(not t['arrived'] and not t['docking_verified'] for t in env.history)
    obs,reward,dones,extras=env.step(ones)
    assert torch.isfinite(obs['policy']).all() and reward.tolist()==[1,0,0,1]
    assert env.episode==2 and len(env.history)==2  # no duplicate numerical terminals
