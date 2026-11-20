"""Durable READY outbox; a transient worker runs the single Codex controller on events."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from filelock import FileLock
from loadshift_q.run_paths import resolve_path
from loadshift_q.training_gate import read_json,write_json,digest,verify_frozen_evidence

ROOT=Path(__file__).resolve().parents[2]
DELIVERY=ROOT/'runs/delivery'
CONFIG=DELIVERY/'review-dispatch.json'
OUTBOX=DELIVERY/'review-events'


def enqueue(base):
    config=read_json(CONFIG) or {}
    if not config.get('thread_id'):return None
    uuid.UUID(config['thread_id'])
    base=resolve_path(base)
    base.relative_to(DELIVERY)
    report=read_json(base/'evaluation.json') or {}
    count=report.get('completed_updates',0)
    from loadshift_q.training_gate import SWEEP_INTERVAL
    if report.get('smoke') or report.get('evidence_scope')!='full-sweep' or count<=0 or count%SWEEP_INTERVAL:return None
    valid,reason=verify_frozen_evidence(base,report)
    if not valid:raise ValueError(reason)
    ready_sha=digest(base/'READY.json')
    event_id=f"s{report['level']+1}-u{report['completed_updates']}-{ready_sha[:16]}"
    OUTBOX.mkdir(parents=True,exist_ok=True)
    path=OUTBOX/f'{event_id}.json'
    if not path.exists():
        write_json(path,dict(kind='ready-review',event_id=event_id,thread_id=config['thread_id'],
                            ready_sha256=ready_sha,evidence=str(base),stage=report['level']+1,
                            completed_updates=report['completed_updates'],status='queued',
                            required_counter_effort=(config.get('counter_authorization') or {}).get('effort','high'),
                            result_path=str(OUTBOX/f'{event_id}.result.json')))
    if config.get('enabled'):launch(path)
    return path


def launch(path):
    """Native detached process, file stdio; no learner pipe inherited or monitoring loop."""
    logs=ROOT/'logs/controllers';logs.mkdir(parents=True,exist_ok=True)
    token=f"dispatch-{time.time_ns()}"
    # PowerShell array arguments are passed through an encoded literal script, never shell-built JSON.
    quote=lambda s:"'"+str(s).replace("'","''")+"'"
    args=','.join(quote(s) for s in ('-m','loadshift_q.review_events','--process',str(path)))
    script=f"& {quote(ROOT/'scripts/gui_learning.ps1')} -Mode Detach -Program {quote(sys.executable)} -ProgramArguments @({args}) -StdoutLog {quote(logs/(token+'.stdout'))} -StderrLog {quote(logs/(token+'.stderr'))} -StartupSeconds 0"
    import base64
    encoded=base64.b64encode(script.encode('utf-16le')).decode()
    result=subprocess.run(['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand',encoded],capture_output=True,text=True)
    if result.returncode:raise RuntimeError(result.stderr[-1500:])


def enqueue_recovery(expected_pid=None):
    """Terminal failure artifact only; no periodic liveness check or human-stop recovery."""
    config=read_json(CONFIG) or {};active=read_json(DELIVERY/'active-run.json') or {}
    if not config.get('thread_id') or active.get('pid')!=(os.getpid() if expected_pid is None else expected_pid):return None
    base=resolve_path(active['run']);base.relative_to(DELIVERY)
    state=read_json(base/'state.json') or {}
    if state.get('status')!='awaiting_correction' or state.get('user_stopped') or state.get('smoke'):return None
    sha=digest(base/'state.json');event_id=f'recovery-{base.name}-{sha[:16]}'
    OUTBOX.mkdir(parents=True,exist_ok=True);path=OUTBOX/f'{event_id}.json'
    if not path.exists():
        write_json(path,dict(kind='recovery-handoff',event_id=event_id,thread_id=config['thread_id'],
                            evidence=str(base),state_sha256=sha,status='queued',
                            result_path=str(OUTBOX/f'{event_id}.result.json')))
    if config.get('enabled'):launch(path)
    return path


def process_exit(logical,started_at,exit_code):
    """Called once by an OS exit wait, including native crashes that bypass Python finally."""
    from datetime import datetime
    from filelock import Timeout
    from loadshift_q.run_paths import run_root
    from loadshift_q.training_gate import human_stop
    active=read_json(DELIVERY/'active-run.json') or {}
    if not active.get('run') or run_root(active['run'])!=run_root(resolve_path(logical)):return
    if datetime.fromisoformat(active['started_at']).timestamp()<datetime.fromisoformat(started_at).timestamp()-2:return
    try:
        with FileLock(str(DELIVERY/'gpu.lock'),timeout=0):pass
    except Timeout:return  # another execution is already active
    base=resolve_path(active['run']);state=read_json(base/'state.json') or {}
    if human_stop(state,read_json(base/'control.json')):return
    if state.get('status') in ('training','starting'):
        state.update(status_before_exit=state['status'],status='awaiting_correction',bootstrap_failed=True,
                     native_exit_code=exit_code,stop_reason='Unexpected process exit; OS exit event requires recovery')
        write_json(base/'state.json',state)
    enqueue_recovery(expected_pid=active['pid'])


def process(path):
    path=resolve_path(path);path.relative_to(OUTBOX)
    with FileLock(str(DELIVERY/'review-dispatch.lock'),timeout=-1):
        while True:
            config=read_json(CONFIG) or {}
            pending=[]
            for p in sorted(OUTBOX.glob('*.json')):
                event=read_json(p) or {}
                if (event.get('status')=='queued' and event.get('thread_id')==config.get('thread_id') and
                        (config.get('enabled') or event.get('kind')=='transport-probe')):
                    pending.append(p)
            if not pending:return
            for event_path in pending:
                # The operator may pause dispatch during an authorized repair/benchmark after this batch was selected.
                config=read_json(CONFIG) or {}
                if not config.get('enabled') and (read_json(event_path) or {}).get('kind')!='transport-probe':return
                event=read_json(event_path) or {}
                if event.get('status')!='queued' or event.get('thread_id')!=config.get('thread_id'):continue
                uuid.UUID(event['thread_id'])
                if event['kind'] not in ('transport-probe','ready-review','recovery-handoff'):raise ValueError('Unknown event kind')
                if event['kind']!='transport-probe':resolve_path(event['result_path']).relative_to(OUTBOX)
                if event['kind']=='recovery-handoff':
                    active=read_json(DELIVERY/'active-run.json') or {}
                    if active.get('run')!=event['evidence']:
                        event.update(status='superseded',reason='A newer execution already handled recovery');write_json(event_path,event);continue
                    base=resolve_path(event['evidence']);base.relative_to(DELIVERY)
                    if digest(base/'state.json')!=event['state_sha256']:raise ValueError('Recovery state changed')
                if event['kind']=='ready-review':
                    base=resolve_path(event['evidence']);base.relative_to(DELIVERY)
                    ok,reason=verify_frozen_evidence(base,read_json(base/'evaluation.json'))
                    if not ok or digest(base/'READY.json')!=event['ready_sha256']:raise ValueError(reason or 'READY changed')
                config=read_json(CONFIG) or {}
                if config.get('transport')=='desktop-session' and event['kind']!='transport-probe':
                    if (config.get('operation_hold') or {}).get('status')=='active':return
                    result=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts/codex_event_notify.py'),
                                           '--event',str(event_path),'--phase','session'],capture_output=True,text=True)
                    notice=read_json(event_path.with_suffix('.session-request.json')) or {}
                    if result.returncode or notice.get('status')!='delivered':
                        event['last_error']=result.stderr[-1500:] or 'Desktop session request was not delivered'
                        write_json(event_path,event);return
                    event.update(status='awaiting_session_review',delivered_at=time.time(),
                                 session_request=str(event_path.with_suffix('.session-request.json')))
                    write_json(event_path,event);continue
                delay=max(0.,config.get('not_before',0.)-time.time())
                if delay:time.sleep(delay)
                # Wait only for another controller's lock after an event, never poll training.
                with FileLock(str(DELIVERY/'controller.lock'),timeout=-1):pass
                cmd=['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'scripts/gui_learning.ps1'),
                     '-Mode','Artifact','-ReviewThread',event['thread_id'],'-EventPath',str(event_path)]
                result=subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
                state=read_json(DELIVERY/'controller-state.json') or {}
                if result.returncode or not state.get('actual_thread_id') or state.get('review_thread')!=event['thread_id'] or state.get('turn_event')!='turn.completed':
                    event['last_error']=result.stderr[-2000:] or 'Missing matching thread completion'
                    write_json(event_path,event);time.sleep(30);continue
                if event['kind']=='transport-probe':
                    rows=[json.loads(s) for s in Path(state['output']).read_text(encoding='utf-8').splitlines() if s.startswith('{')]
                    replies=[r['item'].get('text','') for r in rows if r.get('type')=='item.completed' and r.get('item',{}).get('type')=='agent_message']
                    valid=any('EVENT_REVIEW_TRANSPORT_OK' in s and event['nonce'] in s for s in replies)
                else:
                    receipt=read_json(event['result_path']) or {}
                    key='state_sha256' if event['kind']=='recovery-handoff' else 'ready_sha256'
                    valid=receipt.get('event_id')==event['event_id'] and receipt.get(key)==event[key] and receipt.get('decision') in ('maintain','correct','promote')
                if not valid:
                    event['last_error']='No verified review receipt';write_json(event_path,event);time.sleep(30);continue
                event.update(status='processed',controller_output=state['output'],processed_at=time.time())
                write_json(event_path,event)


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--process',type=Path);group.add_argument('--process-exit',type=Path)
    parser.add_argument('--started-at');parser.add_argument('--exit-code',type=int,default=0)
    args=parser.parse_args()
    if args.process:process(args.process)
    else:process_exit(args.process_exit,args.started_at,args.exit_code)
