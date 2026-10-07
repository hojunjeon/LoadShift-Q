"""A wrong-policy receipt cannot alert; a delivered receipt cannot alert twice."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import codex_event_notify as notify
from loadshift_q.training_gate import digest, write_json


def test_exact_receipt_and_single_delivery(tmp_path, monkeypatch):
    monkeypatch.setattr(notify, 'ROOT', tmp_path)
    delivery = tmp_path / 'runs/delivery'
    event_path = delivery / 'review-events/test.json'
    receipt_path = delivery / 'review-events/test.result.json'
    base = delivery / 'session/stage_3/model_1000/full-sweep'
    write_json(base / 'READY.json', {'complete': True})
    target = '01a1144c-1d4e-7dd3-8385-8cc571196293'
    write_json(delivery / 'review-dispatch.json', {'thread_id': target, 'notification': {
        'target_thread_id': target, 'human_authorized_at': '2026-10-07'}})
    event = {'kind': 'ready-review', 'event_id': 'test', 'thread_id': target, 'completed_updates': 1000,
             'evidence': str(base), 'ready_sha256': digest(base / 'READY.json'), 'result_path': str(receipt_path)}
    write_json(event_path, event)
    receipt = {'event_id': 'test', 'ready_sha256': 'wrong-policy', 'decision': 'maintain', 'status': 'complete'}
    write_json(receipt_path, receipt)
    calls = []
    monkeypatch.setattr(notify, 'send', lambda *args: calls.append(args) or {'isError': False})
    with pytest.raises(ValueError, match='exact completed manager receipt'):
        notify.notify(event_path)
    assert not calls
    receipt['ready_sha256'] = event['ready_sha256']
    write_json(receipt_path, receipt)
    assert notify.notify(event_path)['status'] == 'delivered'
    assert notify.notify(event_path)['status'] == 'delivered'
    assert len(calls) == 1 and calls[0][1] == target
    event['thread_id'] = 'another-chat'
    write_json(event_path, event)
    with pytest.raises(ValueError, match='Notification target'):
        notify.notify(event_path)
