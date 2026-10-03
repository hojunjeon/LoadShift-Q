"""Standing authorization, no solo fallback, exact-evidence receipts and human stop."""
import importlib.util
import json
from pathlib import Path
import sys
import pytest
from loadshift_q.training_gate import read_json,write_json,digest

path=Path(__file__).resolve().parents[1]/'.agents/skills/opus-counter/scripts/review_mode.py'
spec=importlib.util.spec_from_file_location('counter_mode',path);mode=importlib.util.module_from_spec(spec);spec.loader.exec_module(mode)


def test_persistent_authorization_is_required_and_solo_is_default():
    assert mode.selected({})=='codex-solo'
    assert mode.selected(dict(review_mode='opus-counter',counter_authorization={'status':'active'}))=='opus-counter'
    with pytest.raises(ValueError):mode.selected(dict(review_mode='opus-counter'))


def test_counter_receipt_cannot_reuse_solo_wrong_model_or_another_ready(tmp_path):
    base=tmp_path/'model_2500/full-sweep';folder=base.parent/'operator-review/opus-counter/review';folder.mkdir(parents=True)
    opus=folder/'opus-review.json';execution=folder/'execution.json';synthesis=folder/'synthesis.json'
    write_json(opus,{'advisory_decision':'correct'})
    ex=dict(status='complete',actual_models=['claude-opus-5-5'],requested_effort='high',ready_sha256='ready2500',result_sha256=digest(opus))
    write_json(execution,ex);write_json(synthesis,dict(ready_sha256='ready2500',decision='correct'))
    event=dict(evidence=str(base),ready_sha256='ready2500')
    receipt=dict(review_mode='opus-counter',decision='correct',opus_execution_path=str(execution),opus_review_path=str(opus),synthesis_path=str(synthesis))
    verify=lambda r:mode.verify(event,r,'opus-counter',read_json,digest,lambda p:Path(p).resolve())
    verify(receipt)
    with pytest.raises(ValueError):verify({**receipt,'review_mode':'codex-solo'})
    write_json(execution,{**ex,'actual_models':['claude-sonnet-5-5']})
    with pytest.raises(ValueError):verify(receipt)
    write_json(execution,ex);write_json(synthesis,dict(ready_sha256='ready2000',decision='correct'))
    with pytest.raises(ValueError):verify(receipt)


def test_human_stop_ends_authorization_but_repair_does_not(tmp_path,monkeypatch):
    delivery=tmp_path/'runs/delivery';run=delivery/'session/runtime/execution';run.mkdir(parents=True)
    config=delivery/'review-dispatch.json';active=delivery/'active-run.json'
    write_json(config,dict(review_mode='opus-counter',counter_authorization={'status':'active'}));write_json(active,dict(run=str(run)))
    monkeypatch.setattr(sys,'argv',['review_mode.py','--project',str(tmp_path),'end-on-user-stop','--run',str(delivery/'session')])
    write_json(run/'state.json',dict(status='awaiting_correction',user_stopped=False))
    mode.main();assert read_json(config)['review_mode']=='opus-counter'
    write_json(run/'control.json',dict(action='stop'))
    mode.main();assert read_json(config)['review_mode']=='codex-solo' and read_json(config)['counter_authorization']['status']=='ended'
