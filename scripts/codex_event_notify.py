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
from loadshift_q.training_gate import SWEEP_INTERVAL, read_json, write_json, digest, stamp, verify_frozen_evidence
from loadshift_q.run_paths import resolve_path


def notification_pipe(configured):
    if Path(configured).exists():return configured
    namespace = '\\\\.\\pipe\\'
    candidates = [namespace + name for name in os.listdir(namespace) if name.startswith('codex-app-tools-')]
    if len(candidates) != 1:raise RuntimeError('Current Codex app connection is missing or ambiguous')
    return candidates[0]


def send(transport, thread, prompt):
    env = dict(os.environ, CODEX_APP_TOOLS_PIPE_PATH=notification_pipe(transport['pipe']))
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


def notify(event_path, probe=False, phase='result'):
    if phase not in ('ready', 'session', 'result') or (probe and phase != 'result'):
        raise ValueError('Unknown notification phase')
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
    output = event_path.with_suffix({'ready': '.ready-notification.json', 'session': '.session-request.json', 'result': '.notification.json'}[phase])
    prior = read_json(output) or {}
    if prior.get('status') in ('delivered', 'delivery_unknown'):
        return prior
    if phase == 'session' and (config.get('transport') != 'desktop-session' or (config.get('operation_hold') or {}).get('status') == 'active'):
        raise ValueError('This desktop session is not authorized for event work now')
    if phase == 'session' and event.get('kind') == 'recovery-handoff':
        base = resolve_path(event['evidence'])
        base.relative_to(ROOT / 'runs/delivery')
        state = read_json(base / 'state.json') or {}
        active = read_json(ROOT / 'runs/delivery/active-run.json') or {}
        if (resolve_path(active.get('run', '.')) != base or state.get('status') != 'awaiting_correction' or
                state.get('user_stopped') or digest(base / 'state.json') != event.get('state_sha256')):
            raise ValueError('Not a current nonhuman recovery event')
        identity = event['state_sha256']
        prompt = ('[LoadShift-Q 이 세션 복구 요청] 사용자가 학습 재개와 이 세션의 직접 지휘를 승인했습니다. '
                  '백그라운드 모델 운영자는 실행하지 않습니다. 이 세션에서 현재 실행·인간 중단·GPU 잠금·'
                  '저장 정책을 검증하고 승인된 복구를 수행하세요. 승급 심사가 아닙니다. '
                  '새 사용자 중단이 있으면 재개하지 마세요. 정확한 이벤트: ' + str(event_path))
    elif phase in ('ready', 'session'):
        if (event.get('kind') != 'ready-review' or not isinstance(event.get('ready_sha256'), str) or
                len(event['ready_sha256']) != 64 or not isinstance(event.get('completed_updates'), int) or
                event['completed_updates'] <= 0 or event['completed_updates'] % SWEEP_INTERVAL):
            raise ValueError('Not an exact READY boundary event')
        base = resolve_path(event['evidence'])
        base.relative_to(ROOT / 'runs/delivery')
        valid, reason = verify_frozen_evidence(base, read_json(base / 'evaluation.json'))
        if not valid or digest(base / 'READY.json') != event['ready_sha256']:
            raise ValueError(reason or 'READY changed')
        identity = event['ready_sha256']
        controller = read_json(ROOT / 'runs/delivery/controller-state.json') or {}
        progress = {}
        if controller.get('event_path') and resolve_path(controller['event_path']) == event_path:
            progress = {k: controller.get(k) for k in ('status', 'started_at', 'codex_pid')}
        prompt = (f"[LoadShift-Q 심사 자료 완료] {event.get('stage')}단계 {event['completed_updates']} READY가 "
                  '완성됐고 동결 정책·전체 증거 SHA를 확인했습니다. 이 도착 사실과 아래 운영 상태를 '
                  '사용자에게 즉시 한국어로 보고하세요. 최종 판정은 아직 별도입니다. '
                  '심사·교정·재개를 중복 실행하거나 새 컨트롤러/GPU 작업을 만들지 마세요. '
                  '진행 중인 별도 작업은 유지하세요. 운영 상태: ' + json.dumps(progress, ensure_ascii=False))
        if phase == 'session':
            prompt = (f"[LoadShift-Q 이 세션 심사 요청] {event.get('stage')}단계 {event['completed_updates']} READY가 완성됐습니다. "
                      '사용자는 매 완료 경계의 자동 알림과 이 채팅에서의 직접 심사를 승인했습니다. '
                      '이 세션의 Codex가 .claude/skills/q-harness/SKILL.md에 따라 즉시 수치·영상을 독립 평가하고 '
                      '직전 완료 심사와 안전·지지 정지·화물 결과를 비교하세요. 6,400은 6,000과 비교합니다. '
                      'AGENTS.md 및 최신 사용자 지시에 따라 유지·교정·승급을 판단하고 검증·게시·보고하세요. '
                      '작성 중 자료나 완료된 같은 READY/계약 심사를 반복하지 마세요. 기존 완료 영수증이 있으면 '
                      '그 결과를 전달하고 종료하세요. 지정된 Q-Harness 평가 역할을 사용하고 기존 학습과 심사를 중복하지 마세요. '
                      '활성 심사 잠금을 빼앗지 말고 새 인간 중단을 존중하세요. 정확한 이벤트: ' + str(event_path) +
                      '\nREADY SHA: ' + identity + '\n동결 증거: ' + str(base))
    elif probe:
        if event.get('kind') != 'transport-probe': raise ValueError('Not a transport probe')
        identity = event['nonce']
        prompt = ('[LoadShift-Q 자동 심사 알림 연결 시험] 완료 이벤트의 데스크톱 채팅 전달 경로를 시험했습니다. '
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
            if event['completed_updates'] <= 0 or event['completed_updates'] % SWEEP_INTERVAL:
                raise ValueError('Not a completed boundary')
            if digest(resolve_path(event['evidence']) / 'READY.json') != event[key]:
                raise ValueError('READY changed')
        identity = digest(receipt_path)
        prompt = ('[LoadShift-Q 경계 심사 결과] 사용자가 승인한 완료 이벤트 알림입니다. '
                  '아래의 기존 운영 결과를 확인하여 사용자에게 한국어로 보고하세요. '
                  '이 알림 자체로 재심사·학습 재시작·새 컨트롤러·GPU 작업을 만들지 마세요. '
                  '별도의 진행 중 작업이 있으면 그 작업을 유지하세요. 결과: ' +
                  json.dumps(receipt, ensure_ascii=False) + '\n원본 영수증: ' + str(receipt_path))
    record = dict(event_id=event['event_id'], phase=phase, identity=identity, target_thread_id=target,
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
    parser.add_argument('--phase', choices=('ready', 'session', 'result'), default='result')
    args = parser.parse_args()
    result = notify(args.event, args.probe, args.phase)
    print(json.dumps({k: result.get(k) for k in ('event_id', 'status', 'target_thread_id')}))
