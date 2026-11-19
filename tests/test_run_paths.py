"""CPU-only routing: logical runs, immutable relocation and exact boundary ownership."""
import json
from pathlib import Path
from types import SimpleNamespace

from loadshift_q import run_paths
from loadshift_q.training_gate import (Schedule, FULL_SWEEP, digest, write_json, read_json, write_ready,
    verify_frozen_evidence, scan_evidence, pending_evidence, descends, lineage_runs, mark_consumed, handoff_consumer)


def execution(root,name,source=None,operation="continue"):
    folder=root/"runtime"/name;folder.mkdir(parents=True)
    write_json(folder/"run-link.json",dict(logical_run=str(root),session_id=root.name,source_run=str(source) if source else None,operation=operation,level=0))
    write_json(folder/"manifest.json",dict(operation=operation,level=0))
    return folder


def test_flat_execution_lineage_does_not_certify_corrected_policy(tmp_path):
    root=tmp_path/"session"
    first=execution(root,"train-1",operation="train")
    second=execution(root,"continue-2",first)
    corrected=execution(root,"correct-3",second,operation="correct")
    write_json(root/"run.json",dict(active_execution=str(corrected)))
    assert run_paths.execution_path(root)==corrected
    assert lineage_runs(corrected)==[corrected,second,first]
    assert descends(first,second,"continue") and not descends(first,corrected,"correct")
    assert run_paths.boundary_root(corrected,0,500)==root/"stage_1/model_500"
    stage=execution(root,"stage-2",corrected,operation="resume")
    record=mark_consumed(corrected,dict(kind="stage-handoff"),stage)
    assert handoff_consumer(corrected,record)==stage


def test_initial_run_prefix_redirect_does_not_redirect_canonical_trees(tmp_path,monkeypatch):
    delivery=tmp_path/"delivery";delivery.mkdir()
    monkeypatch.setattr(run_paths,"DELIVERY",delivery)
    root=delivery/"session";owner=execution(root,"train-1",operation="train")
    write_json(root/"run.json",dict(active_execution=str(owner)))
    (delivery/"path-redirects.json").write_text(json.dumps({"redirects":[{"from":str(root),"to":str(owner)}]}))
    assert run_paths.resolve_path(root/"state.json")==owner/"state.json"
    assert run_paths.execution_path(root)==owner
    for relative in ("runtime/train-1/state.json","stage_1/model_500/model_500.pt","diagnostics/clip.mp4","migration-journal.json"):
        assert run_paths.resolve_path(root/relative)==root/relative
    (root/"run.json").unlink()  # registry written before the root pointer during an interrupted migration
    assert run_paths.resolve_path(owner)==owner
    assert run_paths.resolve_path(root/"stage_1/model_500")==root/"stage_1/model_500"


def test_relocated_immutable_freeze_and_ready_verify_old_paths(tmp_path,monkeypatch):
    delivery=tmp_path/"delivery";delivery.mkdir()
    monkeypatch.setattr(run_paths,"DELIVERY",delivery)
    old=delivery/"legacy/continue-500-2";root=delivery/"session"
    owner=execution(root,"continue-500-2")
    boundary=root/"stage_1/model_500";boundary.mkdir(parents=True)
    checkpoint=boundary/"model_500.pt";checkpoint.write_bytes(b"frozen policy")
    freeze=boundary/"freeze.json"
    write_json(freeze,dict(run=str(old),checkpoint_name=checkpoint.name,checkpoint_sha256=digest(checkpoint),completed_updates=500,
        level=0,scopes_due=[FULL_SWEEP]))
    original=freeze.read_bytes()
    scope=boundary/FULL_SWEEP
    report=dict(checkpoint=str(old/"model_500.pt"),checkpoint_name=checkpoint.name,checkpoint_sha256=digest(checkpoint),
        freeze_sha256=digest(freeze),completed_updates=500,level=0)
    write_json(scope/"evaluation.json",report);write_ready(scope)
    write_json(delivery/"path-redirects.json",{"redirects":[dict(old=str(old),new=str(owner)),
        dict(old=str(old/"model_500.pt"),new=str(checkpoint)),dict(old=str(old/"model_500"),new=str(boundary))]})
    assert run_paths.resolve_path(old/"model_500/full-sweep")==scope
    assert run_paths.resolve_path(old/"model_500.pt")==checkpoint
    assert verify_frozen_evidence(old/"model_500/full-sweep",report)==(True,"")
    assert freeze.read_bytes()==original
    assert scan_evidence(owner,True)["latest_complete"][FULL_SWEEP]["completed_updates"]==500
    assert pending_evidence([owner],0)==[]
    (scope/"READY.json").unlink()
    assert pending_evidence([owner],0)[0][2]==checkpoint


def test_trainer_freezes_checkpoint_inside_shared_boundary(tmp_path,monkeypatch):
    import sys,torch
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import delivery_workflow as workflow
    root=tmp_path/"session";owner=execution(root,"continue-1")
    trainer=workflow.Trainer.__new__(workflow.Trainer)
    trainer.folder=owner;trainer.args=SimpleNamespace(level=0,session_id=root.name,recovery_attempts=0,seed=7,cargo_mass=8.,distance=2.)
    trainer.schedule=Schedule();trainer.source_hash="source"
    trainer.infos=lambda n:dict(completed_updates=n,level=0)
    trainer.save_checkpoint=lambda path,infos:torch.save(dict(iter=400,infos=infos),path)
    trainer.episode=lambda:5;trainer.snapshot_window=lambda n:{}
    trainer.set_durable=lambda *args:None;trainer.publish_state=lambda:None
    monkeypatch.setattr(workflow,"provenance",lambda:dict(profile_sha256="P",asset_sha256="A",code={}))
    monkeypatch.setattr(workflow,"provenance_drift",lambda:{})
    path,freeze=trainer.freeze(400)  # a 200n boundary since 2026-10-12
    assert path==root/"stage_1/model_400/model_400.pt"
    assert freeze==path.parent/"freeze.json"
    record=read_json(freeze)
    assert record["run"]==str(owner) and record["checkpoint_path"]==str(path)
    assert record["scopes_due"]==[FULL_SWEEP]
    assert run_paths.checkpoint_file(freeze,record)==path
    assert pending_evidence([owner],0)[0][2]==path
    assert not (owner/"model_400.pt").exists()


def test_redirect_keeps_longest_prefix_first_and_follows_the_chain(tmp_path):
    registry=tmp_path/"redirects.json"
    old=tmp_path/"legacy"
    middle=tmp_path/"middle"
    final=tmp_path/"final"
    write_json(registry,{"redirects":[
        {"from":str(old),"to":str(tmp_path/"generic")},
        {"from":str(old/"exam"),"to":str(middle)},
        {"from":str(old/"exam"),"to":str(tmp_path/"ignored")},
        {"from":str(middle),"to":str(final)},
    ]})
    assert run_paths.resolve_path(old/"exam"/"READY.json",registry)==final/"READY.json"
    assert run_paths.resolve_path(old/"state.json",registry)==tmp_path/"generic"/"state.json"
