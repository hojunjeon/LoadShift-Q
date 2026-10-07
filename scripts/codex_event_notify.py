"""Deliver one verified training event through the installed Codex app MCP server."""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from loadshift_q.training_gate import read_json, write_json, digest, stamp
from loadshift_q.run_paths import resolve_path


def send(transport, thread, prompt):
    env = dict(os.environ, CODEX_APP_TOOLS_PIPE_PATH=transport['pipe'])
    child = subprocess.Popen([transport['node'], transport['server']], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             text=True, encoding='utf-8', env=env)
    responses = queue.Queue()

    def read():
        for line in child.stdout:
            try: responses.put(json.loads(line))
            except ValueError: pass

    threading.Thread(target=read, daemon=True).start()

    def call(number, method, params):
        child.stdin.write(json.dumps(dict(jsonrpc='2.0', id=number, method=method, params=params)) + '\n')
        child.stdin.flush()
        while True:
            row = responses.get(timeout=20)
            if row.get('id') == number:
                if 'error' in row: raise RuntimeError(row['error'])
                return row['result']

    try:
        call(1, 'initialize', dict(protocolVersion='2025-06-18', capabilities={},
                                  clientInfo=dict(name='loadshift-event-notification', version='1')))
        result = call(2, 'tools/call', dict(name='send_message_to_thread',
                      arguments=dict(threadId=thread, prompt=prompt),
                      _meta={'codex_thread_id': thread}))
        if result.get('isError'): raise RuntimeError(result)
        return result
    finally:
        child.stdin.close()
        try: child.wait(timeout=3)
        except subprocess.TimeoutExpired: child.terminate()


def notify(event_path, probe=False):
    event_path = resolve_path(event_path)
    event_path.relative_to(ROOT / 'runs/delivery/review-events')
    event = read_json(event_path) or {}
    config = read_json(ROOT / 'runs/delivery/review-dispatch.json') or {}
    transport = config.get('notification') or {}
    target = transport['target_thread_id']
    if target != config['thread_id'] or event['thread_id'] != target:
        raise ValueError('Notification target differs from the human-assigned manager chat')
    if not transport.get('human_authorized_at'):
        raise ValueError('Notification has no direct human authorization')
    output = event_path.with_suffix('.notification.json')
    prior = read_json(output) or {}
    if prior.get('status') in ('delivered', 'delivery_unknown'):
        return prior
    if probe:
        if event.get('kind') != 'transport-probe': raise ValueError('Not a transport probe')
        identity = event['nonce']
        prompt = ('[LoadShift-Q 500n 알림 전달 시험] 완료 이벤트의 데스크톱 채팅 전달 경로를 시험했습니다. '
                  '이 메시지는 연결 확인만을 위한 알림입니다. 학습·설정·심사·GPU 작업을 변경하거나 '
                  '컨트롤러를 추가하지 마세요. 현재 인계 작업을 계속하세요. nonce=' + identity)
    else:
        receipt_path = resolve_path(event['result_path'])
        receipt_path.relative_to(ROOT / 'runs/delivery/review-events')
        receipt = read_json(receipt_path) or {}
        key = 'ready_sha256' if event.get('kind') == 'ready-review' else 'state_sha256'
        if (event.get('kind') not in ('ready-review', 'recovery-handoff') or
                not isinstance(event.get(key), str) or len(event[key]) != 64 or
                receipt.get('event_id') != event['event_id'] or receipt.get(key) != event.get(key) or
                receipt.get('decision') not in ('maintain', 'correct', 'promote') or
                (receipt.get('status') and not str(receipt['status']).startswith(('complete', 'processed')))):
            raise ValueError('No exact completed manager receipt; notification is not a review')
        if key == 'ready_sha256':
            if event['completed_updates'] <= 0 or event['completed_updates'] % 500:
                raise ValueError('Not a completed 500n boundary')
            if digest(resolve_path(event['evidence']) / 'READY.json') != event[key]:
                raise ValueError('READY changed')
        identity = digest(receipt_path)
        prompt = ('[LoadShift-Q 500n 운영 결과] 사용자가 승인한 완료 이벤트 알림입니다. '
                  '아래의 기존 운영 결과를 확인하여 사용자에게 한국어로 보고하세요. '
                  '이 알림 자체로 재심사·학습 재시작·새 컨트롤러·GPU 작업을 만들지 마세요. '
                  '별도의 진행 중 작업이 있으면 그 작업을 유지하세요. 결과: ' +
                  json.dumps(receipt, ensure_ascii=False) + '\n원본 영수증: ' + str(receipt_path))
    record = dict(event_id=event['event_id'], identity=identity, target_thread_id=target,
                  transport='codex-app-tools-mcp', attempted_at=stamp())
    try:
        record.update(tool_result=send(transport, target, prompt), status='delivered', delivered_at=stamp())
    except Exception as error:
        # An ambiguous reply cannot justify duplicate messages. Keep it for the foreground manager.
        record.update(status='delivery_unknown' if isinstance(error, queue.Empty) else 'failed', error=str(error) or type(error).__name__)
        write_json(output, record)
        raise
    write_json(output, record)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--event', type=Path, required=True)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    result = notify(args.event, args.probe)
    print(json.dumps({k: result.get(k) for k in ('event_id', 'status', 'target_thread_id')}))
