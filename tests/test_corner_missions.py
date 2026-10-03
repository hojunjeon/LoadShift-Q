"""Route feasibility, real terrain origin, distance-based budget and event deduplication."""
import math
import numpy as np
from loadshift_q.goals import corner_mission
from loadshift_q.mixed_terrain import build_scene
from loadshift_q.mission_speed import approach_deadline
from loadshift_q.training_gate import write_json,read_json


def test_corner_routes_and_native_geometry():
    routes=[corner_mission(seed) for seed in range(100)]
    assert {r['corner'] for r in routes}=={0,1,2,3}
    assert min(r['distance'] for r in routes)<5.2 and max(r['distance'] for r in routes)>7.8
    for seed,r in enumerate(routes):
        assert r==corner_mission(seed)
        assert set(r['start_xy'])<={.8,7.2}
        assert all(.8-1e-9<=x<=7.2+1e-9 for x in r['goal_xy'])
        assert math.isclose(np.linalg.norm(np.array(r['goal_xy'])-r['start_xy']),r['distance'])
    for stage in (2,9):
        r=routes[stage]
        _,origin,meta=build_scene(stage,44,r['heading'],r['distance'],start_xy=r['start_xy'])
        assert np.allclose(origin[:2],r['start_xy'])
        assert np.allclose(meta['goal_xy'],r['goal_xy'])
    assert approach_deadline(1,5)==23.75 and approach_deadline(1,8)==38.


def test_ready_events_are_durable_and_deduplicated(tmp_path,monkeypatch):
    from loadshift_q import review_events as events
    root=tmp_path/'delivery';root.mkdir()
    monkeypatch.setattr(events,'DELIVERY',root)
    monkeypatch.setattr(events,'CONFIG',root/'config.json')
    monkeypatch.setattr(events,'OUTBOX',root/'events')
    write_json(events.CONFIG,dict(enabled=True,thread_id='01a0fef5-fe7b-7ad0-a2d3-59f4b66ae07c'))
    base=root/'full-sweep';base.mkdir()
    report=dict(level=1,completed_updates=2000,evidence_scope='full-sweep',smoke=False)
    write_json(base/'evaluation.json',report);write_json(base/'READY.json',dict(mock=True))
    calls=[]
    monkeypatch.setattr(events,'launch',lambda p:calls.append(p))
    monkeypatch.setattr(events,'verify_frozen_evidence',lambda *_:(False,'incomplete'))
    import pytest
    with pytest.raises(ValueError,match='incomplete'):events.enqueue(base)
    assert not calls
    monkeypatch.setattr(events,'verify_frozen_evidence',lambda *_:(True,''))
    first=events.enqueue(base);second=events.enqueue(base)
    assert first==second and len(list(events.OUTBOX.glob('*.json')))==1
    write_json(first,{**read_json(first), 'status':'processed'})
    events.enqueue(base)
    assert read_json(first)['status']=='processed'
    write_json(base/'evaluation.json',{**report,'completed_updates':0})
    assert events.enqueue(base) is None


def test_failure_artifacts_wake_only_their_own_nonhuman_handoff(tmp_path,monkeypatch):
    from loadshift_q import review_events as events
    root=tmp_path/'delivery';root.mkdir();run=root/'runtime';run.mkdir()
    monkeypatch.setattr(events,'DELIVERY',root)
    monkeypatch.setattr(events,'CONFIG',root/'config.json')
    monkeypatch.setattr(events,'OUTBOX',root/'events')
    write_json(events.CONFIG,dict(enabled=False,thread_id='01a0fef5-fe7b-7ad0-a2d3-59f4b66ae07c'))
    write_json(root/'active-run.json',dict(run=str(run),pid=events.os.getpid()))
    write_json(run/'state.json',dict(status='stopped',user_stopped=True))
    assert events.enqueue_recovery() is None
    write_json(run/'state.json',dict(status='awaiting_correction',user_stopped=False))
    event=events.enqueue_recovery()
    assert read_json(event)['kind']=='recovery-handoff' and read_json(event)['status']=='queued'
    write_json(root/'active-run.json',dict(run=str(run),pid=-1))
    assert events.enqueue_recovery() is None


def test_native_destination_is_one_closed_selected_world_ring():
    import torch
    from types import SimpleNamespace as NS
    from loadshift_q.isaac.delivery import DeliveryEnv
    calls=[]
    viewer=NS(renderer=NS(line_width=1.),log_lines=lambda name,a,b,c:calls.append((a.numpy(),b.numpy(),c)))
    env=NS(sim=NS(visualizers=[NS(_viewer=viewer)]),goal=torch.tensor([[0.,0.,0.],[5.,6.,.08]]),gui_env_index=1,device='cpu')
    DeliveryEnv._show_goal(env)
    starts,ends,color=calls[0]
    assert starts.shape==ends.shape==(72,3) and color==(1.,1.,0.) and viewer.renderer.line_width==4.
    assert np.allclose(ends,np.roll(starts,-1,axis=0))
    assert np.allclose(np.linalg.norm(starts[:,:2]-[5,6],axis=1),.25,atol=1e-6)
    assert np.allclose(starts[:,2],.08)


def test_os_exit_handoff_keeps_actual_count_and_honors_user_stop(tmp_path,monkeypatch):
    from loadshift_q import review_events as events
    root=tmp_path/'delivery';run=root/'session/runtime/crashed';run.mkdir(parents=True)
    monkeypatch.setattr(events,'DELIVERY',root);monkeypatch.setattr(events,'CONFIG',root/'config.json');monkeypatch.setattr(events,'OUTBOX',root/'events')
    write_json(events.CONFIG,dict(enabled=False,thread_id='01a0fef5-fe7b-7ad0-a2d3-59f4b66ae07c'))
    started='2026-10-03T11:57:00+09:00'
    write_json(root/'active-run.json',dict(run=str(run),pid=1234,started_at=started))
    state=dict(status='training',completed_updates=2104,checkpoint_completed_updates=2000,user_stopped=False)
    write_json(run/'state.json',state)
    events.process_exit(root/'session',started,-1073741819)
    saved=read_json(run/'state.json')
    assert saved['completed_updates']==2104 and saved['checkpoint_completed_updates']==2000 and saved['bootstrap_failed']
    assert len(list(events.OUTBOX.glob('*.json')))==1
    write_json(run/'state.json',state);write_json(run/'control.json',dict(action='stop'))
    events.process_exit(root/'session',started,0)
    assert read_json(run/'state.json')==state
