"""Persistent human opt-in and verified counter receipts; no training modifications."""
import argparse
import datetime
import json
from pathlib import Path
import sys


def selected(config):
    mode=config.get('review_mode','codex-solo')
    if mode not in ('codex-solo','opus-counter'):raise ValueError('Unknown review mode')
    if mode=='opus-counter' and (config.get('counter_authorization') or {}).get('status')!='active':
        raise ValueError('Counter mode lacks active human authorization')
    return mode


def effort(config,event=None):
    # Legacy queued events keep their original high contract. New READY events pin the human's current choice.
    value=(event.get('required_counter_effort','high') if event is not None else
           (config.get('counter_authorization') or {}).get('effort','high'))
    if value not in ('high','max'):raise ValueError('Unsupported Opus counter effort')
    return value


def verify(event,receipt,required_mode,read,digest,resolve,required_effort=None):
    if required_mode!='opus-counter':return
    if receipt.get('review_mode')!='opus-counter':raise ValueError('Solo receipt is not a counter review')
    base=resolve(event['evidence']);folder=base.parent/'operator-review/opus-counter'
    paths={key:resolve(receipt[key]) for key in ('opus_execution_path','opus_review_path','synthesis_path')}
    for path in paths.values():path.relative_to(folder)
    execution=read(paths['opus_execution_path']);synthesis=read(paths['synthesis_path'])
    required_effort=required_effort or effort({},event)
    if execution.get('status')!='complete' or execution.get('actual_models')!=['claude-opus-5-5'] or execution.get('requested_effort')!=required_effort:
        raise ValueError(f'Exact Opus5.5 {required_effort} completion is missing')
    if execution.get('ready_sha256')!=event['ready_sha256'] or synthesis.get('ready_sha256')!=event['ready_sha256']:
        raise ValueError('Counter reviewed another READY')
    if execution.get('result_sha256')!=digest(paths['opus_review_path']):raise ValueError('Counter result changed')
    if synthesis.get('decision')!=receipt.get('decision'):raise ValueError('Synthesis and final decision disagree')


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True)
    sub=p.add_subparsers(dest='mode',required=True);selection=sub.add_parser('select');selection.add_argument('--event',type=Path)
    v=sub.add_parser('verify');v.add_argument('--event',type=Path,required=True);v.add_argument('--required-mode',required=True)
    v.add_argument('--required-effort',choices=('high','max'))
    stop=sub.add_parser('end-on-user-stop');stop.add_argument('--run',type=Path,required=True)
    watch=sub.add_parser('watch-user-stop');watch.add_argument('--run',type=Path,required=True);watch.add_argument('--pid',type=int,required=True)
    a=p.parse_args();root=a.project.resolve();sys.path.insert(0,str(root/'src'))
    from loadshift_q.training_gate import read_json,write_json,digest,human_stop
    from loadshift_q.run_paths import resolve_path,run_root
    config_path=root/'runs/delivery/review-dispatch.json';config=read_json(config_path) or {}
    if a.mode=='select':print(json.dumps({'review_mode':selected(config),'counter_effort':effort(config,read_json(a.event) if a.event else None)}));return
    if a.mode=='verify':
        event=read_json(a.event);verify(event,read_json(event['result_path']) or {},a.required_mode,read_json,digest,resolve_path,a.required_effort)
        print('Counter receipt verified');return
    if a.mode=='watch-user-stop':
        import ctypes
        from ctypes import wintypes as w
        kernel=ctypes.windll.kernel32;kernel.OpenProcess.restype=w.HANDLE
        kernel.WaitForSingleObject.argtypes=[w.HANDLE,w.DWORD];kernel.CloseHandle.argtypes=[w.HANDLE]
        handle=kernel.OpenProcess(0x00100000,False,a.pid)
        if handle:
            try:kernel.WaitForSingleObject(handle,0xFFFFFFFF)  # one OS exit event; no status polling/model work
            finally:kernel.CloseHandle(handle)
    config=read_json(config_path) or {}
    active=read_json(root/'runs/delivery/active-run.json') or {}
    if not active.get('run') or run_root(active['run'])!=run_root(a.run):return
    state=read_json(resolve_path(active['run'])/'state.json') or {}
    control=read_json(resolve_path(active['run'])/'control.json')
    if human_stop(state,control) and config.get('review_mode')=='opus-counter':
        config['review_mode']='codex-solo';config['counter_authorization'].update(status='ended',
            ended_at=datetime.datetime.now().astimezone().isoformat(),reason='Human stopped learning')
        write_json(config_path,config);print('Counter authorization ended at human stop')


if __name__=='__main__':main()
