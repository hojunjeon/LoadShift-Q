"""A wrong-policy receipt cannot alert; a delivered receipt cannot alert twice."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import codex_event_notify as notify
from loadshift_q.training_gate import SWEEP_INTERVAL, digest, write_json


def test_exact_receipt_and_single_delivery(tmp_path, monkeypatch):
    monkeypatch.setattr(notify, 'ROOT', tmp_path)
    delivery = tmp_path / 'runs/delivery'
    event_path = delivery / 'review-events/test.json'
    receipt_path = delivery / 'review-events/test.result.json'
    boundary = 3 * SWEEP_INTERVAL
    base = delivery / f'session/stage_3/model_{boundary}/full-sweep'
    write_json(base / 'READY.json', {'complete': True})
    target = '01a1144c-1d4e-7dd3-8385-8cc571196293'
    write_json(delivery / 'review-dispatch.json', {'thread_id': target, 'notification': {
        'target_thread_id': target, 'human_authorized_at': '2026-10-07'}})
    event = {'kind': 'ready-review', 'event_id': 'test', 'thread_id': target, 'stage': 3, 'completed_updates': boundary,
             'evidence': str(base), 'ready_sha256': digest(base / 'READY.json'), 'result_path': str(receipt_path)}
    write_json(event_path, event)
    receipt = {'event_id': 'test', 'ready_sha256': 'wrong-policy', 'decision': 'maintain', 'status': 'complete'}
    write_json(receipt_path, receipt)
    calls = []
    monkeypatch.setattr(notify, 'send', lambda *args: calls.append(args) or {'isError': False})
    monkeypatch.setattr(notify, 'verify_frozen_evidence', lambda *args: (True, ''))
    # READY must notify before a final receipt exists, and cannot consume the result notification.
    receipt_path.unlink()
    assert notify.notify(event_path, phase='ready')['status'] == 'delivered'
    assert notify.notify(event_path, phase='ready')['status'] == 'delivered'
    assert len(calls) == 1 and not receipt_path.exists()
    write_json(receipt_path, receipt)
    with pytest.raises(ValueError, match='exact completed manager receipt'):
        notify.notify(event_path)
    assert len(calls) == 1
    receipt['ready_sha256'] = event['ready_sha256']
    write_json(receipt_path, receipt)
    assert notify.notify(event_path)['status'] == 'delivered'
    assert notify.notify(event_path)['status'] == 'delivered'
    assert len(calls) == 2 and all(call[1] == target for call in calls)
    event['thread_id'] = 'another-chat'
    write_json(event_path, event)
    with pytest.raises(ValueError, match='Notification target'):
        notify.notify(event_path)
    event['thread_id'] = target
    write_json(event_path, event)
    config_path = delivery / 'review-dispatch.json'
    config = notify.read_json(config_path)
    config.update(transport='desktop-session', operation_hold={'status': 'released'})
    write_json(config_path, config)
    assert notify.notify(event_path, phase='session')['status'] == 'delivered'
    assert '이 세션의 Codex' in calls[-1][2]
    assert len(calls) == 3


def test_desktop_worker_delivers_without_starting_a_model(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from loadshift_q import review_events as events
    delivery = tmp_path / 'runs/delivery'
    outbox = delivery / 'review-events'
    for name, value in {'ROOT': tmp_path, 'DELIVERY': delivery, 'CONFIG': delivery / 'review-dispatch.json', 'OUTBOX': outbox}.items():
        monkeypatch.setattr(events, name, value)
    target = '01a1144c-1d4e-7dd3-8385-8cc571196293'
    write_json(events.CONFIG, {'enabled': True, 'transport': 'desktop-session', 'thread_id': target})
    base = delivery / 'session/stage_3/model_1500/full-sweep'
    write_json(base / 'READY.json', {'complete': True})
    write_json(base / 'evaluation.json', {})
    event_path = outbox / 'test.json'
    write_json(event_path, {'kind': 'ready-review', 'event_id': 'test', 'thread_id': target, 'status': 'queued',
                           'evidence': str(base), 'ready_sha256': digest(base / 'READY.json'),
                           'result_path': str(outbox / 'test.result.json')})
    stale_path=outbox/'aaa-old-chat.json'
    stale=events.read_json(event_path) | {'event_id': 'old-chat', 'thread_id': '01a0fef5-fe7b-7ad0-a2d3-59f4b66ae07c'}
    write_json(stale_path, stale)
    monkeypatch.setattr(events, 'verify_frozen_evidence', lambda *args: (True, ''))
    calls = []

    def deliver(command, **kwargs):
        assert command[3] == str(tmp_path / 'scripts/codex_event_notify.py')
        assert command[-2:] == ['--phase', 'session']
        assert command[-3] == str(event_path)
        calls.append(command)
        write_json(event_path.with_suffix('.session-request.json'), {'status': 'delivered'})
        return SimpleNamespace(returncode=0, stderr='')

    monkeypatch.setattr(events.subprocess, 'run', deliver)
    events.process(event_path)
    assert events.read_json(event_path)['status'] == 'awaiting_session_review'
    events.process(event_path)
    assert len(calls) == 1 and not (outbox / 'test.result.json').exists()
    assert events.read_json(stale_path) == stale


def test_restart_falls_back_to_a_unique_live_app_pipe(monkeypatch):
    monkeypatch.setattr(notify.Path, 'exists', lambda path: False)
    monkeypatch.setattr(notify.os, 'listdir', lambda path: ['codex-app-tools-live', 'codex-browser-use-old'])
    assert notify.notification_pipe('superseded').endswith('codex-app-tools-live')
    monkeypatch.setattr(notify.os, 'listdir', lambda path: ['codex-app-tools-one', 'codex-app-tools-two'])
    with pytest.raises(RuntimeError, match='ambiguous'):
        notify.notification_pipe('superseded')
