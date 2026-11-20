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


def test_effort_is_pinned_per_event_and_max_cannot_accept_a_high_receipt(tmp_path):
    config={'counter_authorization':{'effort':'max'}}
    assert mode.effort(config)=='max'
    assert mode.effort(config,{})=='high'  # immutable historical queue
    assert mode.effort(config,{'required_counter_effort':'max'})=='max'
    with pytest.raises(ValueError):mode.effort({'counter_authorization':{'effort':'low'}})
    base=tmp_path/'model_5500/full-sweep';folder=base.parent/'operator-review/opus-counter/review';folder.mkdir(parents=True)
    opus=folder/'opus-review.json';execution=folder/'execution.json';synthesis=folder/'synthesis.json'
    write_json(opus,{'advisory_decision':'maintain'});write_json(synthesis,dict(ready_sha256='new-ready',decision='maintain'))
    ex=dict(status='complete',actual_models=['claude-opus-5-5'],requested_effort='high',ready_sha256='new-ready',result_sha256=digest(opus))
    write_json(execution,ex)
    event=dict(evidence=str(base),ready_sha256='new-ready',required_counter_effort='max')
    receipt=dict(review_mode='opus-counter',decision='maintain',opus_execution_path=str(execution),opus_review_path=str(opus),synthesis_path=str(synthesis))
    with pytest.raises(ValueError):mode.verify(event,receipt,'opus-counter',read_json,digest,lambda p:Path(p).resolve())
    write_json(execution,{**ex,'requested_effort':'max'})
    mode.verify(event,receipt,'opus-counter',read_json,digest,lambda p:Path(p).resolve())


def test_stream_requires_terminal_result_and_never_uses_partial_output(tmp_path):
    script=path.parent/'run_counter.py';spec=importlib.util.spec_from_file_location('counter_run',script)
    counter=importlib.util.module_from_spec(spec);spec.loader.exec_module(counter)
    stream=tmp_path/'stream.jsonl';stream.write_text('{"type":"stream_event","event":{"type":"content_block_delta"}}\n',encoding='utf-8')
    with pytest.raises(ValueError):counter.stream_result(stream)
    with stream.open('a',encoding='utf-8') as f:f.write(json.dumps({'type':'result','result':'final','modelUsage':{'claude-opus-5-5':{}}})+'\n')
    assert counter.stream_result(stream)['result']=='final'


def test_ready_effort_snapshot_survives_later_config_changes(tmp_path,monkeypatch):
    from loadshift_q import review_events as events
    from loadshift_q.training_gate import SWEEP_INTERVAL
    boundary=14*SWEEP_INTERVAL
    delivery=tmp_path/'runs/delivery';base=delivery/f'session/stage_2/model_{boundary}/full-sweep';base.mkdir(parents=True)
    config=delivery/'review-dispatch.json';outbox=delivery/'review-events'
    monkeypatch.setattr(events,'DELIVERY',delivery);monkeypatch.setattr(events,'CONFIG',config);monkeypatch.setattr(events,'OUTBOX',outbox)
    monkeypatch.setattr(events,'verify_frozen_evidence',lambda *_:(True,''))
    write_json(base/'READY.json',{'complete':True});write_json(base/'evaluation.json',dict(evidence_scope='full-sweep',completed_updates=boundary,level=1))
    cfg=dict(enabled=False,thread_id='01a0fef5-fe7b-7ad0-a2d3-59f4b66ae07c',counter_authorization={'effort':'max'})
    write_json(config,cfg);event_path=events.enqueue(base)
    assert read_json(event_path)['required_counter_effort']=='max'
    write_json(config,{**cfg,'counter_authorization':{'effort':'high'}});events.enqueue(base)
    assert mode.effort(read_json(config),read_json(event_path))=='max'


def test_dispatch_hold_is_respected_between_already_selected_events(tmp_path,monkeypatch):
    from loadshift_q import review_events as events
    from types import SimpleNamespace
    delivery=tmp_path/'runs/delivery';outbox=delivery/'review-events';outbox.mkdir(parents=True)
    config=delivery/'review-dispatch.json';thread='01a0fef5-fe7b-7ad0-a2d3-59f4b66ae07c'
    monkeypatch.setattr(events,'ROOT',tmp_path);monkeypatch.setattr(events,'DELIVERY',delivery)
    monkeypatch.setattr(events,'CONFIG',config);monkeypatch.setattr(events,'OUTBOX',outbox)
    monkeypatch.setattr(events,'verify_frozen_evidence',lambda *_:(True,''))
    write_json(config,{'enabled':True,'thread_id':thread});paths=[]
    for n in (500,1000):
        base=delivery/f'session/stage_1/model_{n}/full-sweep';base.mkdir(parents=True)
        write_json(base/'READY.json',{'n':n});write_json(base/'evaluation.json',{})
        event=dict(kind='ready-review',event_id=str(n),thread_id=thread,evidence=str(base),ready_sha256=digest(base/'READY.json'),status='queued',result_path=str(outbox/f'{n}.result.json'))
        path=outbox/f'{n}.json';write_json(path,event);write_json(event['result_path'],dict(event_id=str(n),ready_sha256=event['ready_sha256'],decision='maintain'));paths.append(path)
    calls=[]
    def controller(cmd,**_):
        calls.append(cmd);write_json(config,{'enabled':False})
        write_json(delivery/'controller-state.json',dict(actual_thread_id='ephemeral',review_thread=thread,turn_event='turn.completed',output='unused'))
        return SimpleNamespace(returncode=0,stderr='')
    monkeypatch.setattr(events.subprocess,'run',controller)
    events.process(paths[0])
    assert len(calls)==1
    assert sorted(read_json(p)['status'] for p in paths)==['processed','queued']
