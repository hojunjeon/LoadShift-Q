"""Explicit, read-only Claude Opus counter-agent for one immutable 500n evidence set."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

MODEL='claude-opus-5-5'
AGENT_PROMPT='''You are opus-counter, one independent adversarial reviewer for LoadShift-Q. The human explicitly authorized this agent. Read only; never edit files, run code/GPU jobs, delegate, change settings, message other chats or promote. Challenge weak evidence and seek concrete elimination of verified failure mechanisms. Propose narrow before/after changes to control, observations, rewards, generation defects or learning strategy that prevent the actual failure. Do not remove failed seeds/trials/videos, lower difficulty, relax success criteria, fake physics or erase learned crouching. The frozen checkpoint profile is the baseline. Only the manager may apply explicitly human-authorized measured hardware profile changes. Preserve rollout32/epochs4/LR.0001fixed/clip.1/entropy.001,nconmax64/njmax256,5ms/20ms,49actor inputs,8kg and exact learned policy/optimizer lineage. Read raw full timeseries and relevant code. Compare the previous correction's actual application count and strategy to this frozen evidence before attributing its effects. Use docs/legacy/LEARNING_DESIGN_OPUS_20261004.md and any completed learning_diagnostics. Separate full5..8m missions from goal0m and near-transition practice. For every proposed learning change give one causal hypothesis, expected measurable change, falsifier, minimum evaluation evidence, risks and rollback criteria. Do not invent joint-angle teacher labels or automatically apply a portfolio of changes. Consider hardware only from measured collect/learn/rebuild/video phase costs, NVIDIA total VRAM and RAM, not Torch-only VRAM or GPU utilization alone. Distinguish observed from inferred and sampled frames from continuous playback; cannot certify promotion without complete video, numeric and integrity checks. Return a concise evidence-backed Korean JSON object: advisory_decision(maintain/correct/promote), findings[{id,severity,claim,evidence,confidence,failure_mechanism,elimination_fix,before_after,validation,tradeoffs}], promotion_blockers, visual_review_method, continuous_playback_completed, uncertainties. You have no authority to apply proposals.'''


AGENT_PROMPT+='''\nFor this boundary, do not read its codex-initial.json, synthesis.json or other current manager opinions before completing your advisory. Older boundaries may be read as historical opinions. Use current raw evidence and neutral diagnostics for your own conclusion.'''
AGENT_PROMPT+='''\nLatest human policy: the numeric and visual gates are neither fixed AND nor automatic OR. Preserve both original judgments. If they disagree, inspect the opposing measurement, criterion and interpretation, and whether the passing assessment missed an actual failure. Distinguish actual task failure, measurement error, invalid proxy criterion, visual interpretation error and insufficient evidence. Challenge evaluator criteria against the actual human task; correcting an invalid proxy is different from concealing failure or weakening the task. Recommend an evidence-backed final judgment and correction of the faulty evaluator or learner as appropriate. A HUD or numeric pass is not an independent visual assessment. Do not reject the task merely because a playback tool is unavailable if actual reviewed visual evidence supports a justified assessment; state the real observation method and limits, never invent viewing. Read docs/GATE_ADJUDICATION.md.'''


def stream_result(path):
    """Read only the terminal result. Partial/private thinking is never a review or printed as output."""
    result=None
    with path.open(encoding='utf-8') as lines:
        for line in lines:
            if not line.startswith('{'):continue
            try:row=json.loads(line)
            except json.JSONDecodeError:continue
            if row.get('type')=='result':result=row
    if result is None:raise ValueError('CLI produced no terminal result')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--effort',choices=('high','max'),default='high',help='Pinned event effort; high for legacy events, max for the current human-authorized mode')
    a=p.parse_args();root=a.project.resolve();base=a.evidence.resolve();sys.path.insert(0,str(root/'src'))
    from loadshift_q.training_gate import read_json,write_json,digest,verify_frozen_evidence
    from loadshift_q.run_paths import run_root
    report=read_json(base/'evaluation.json');ok,reason=verify_frozen_evidence(base,report)
    if not ok:raise ValueError(reason)
    count=report['completed_updates']
    if report.get('smoke') or report.get('evidence_scope')!='full-sweep' or count<=0 or count%500:raise ValueError('Not complete500 full-sweep')
    stamp=datetime.datetime.now().astimezone().strftime('%Y%m%d-%H%M%S');token=f'{stamp}-{time.time_ns()}'
    out=base.parent/'operator-review/opus-counter'/token;out.mkdir(parents=True)
    logs=root/'logs/operator/opus-counter'/token;logs.mkdir(parents=True)
    trials=[]
    for i,t in enumerate(report['trials']):
        rows=read_json(base/t['timeseries'])
        unsafe=next((r for r in rows if r.get('unsafe_body_contact')),None)
        sampled=[r for j,r in enumerate(rows) if j%50==0 or j==len(rows)-1]
        fields=('time_s','distance','speed','roll_deg','pitch_deg','belly_clearance_m','feet_supported','dock_phase','unsafe_body_contact','policy_command_b','goal_heading_error_rad','linear_velocity_b')
        trials.append(dict(index=i,stage=t['scenario']['level']+1,seed=t['seed'],success=t['success'],fall=t['fall'],
            first_unsafe=unsafe,samples=len(rows),timeseries_path=str(base/t['timeseries']),
            scenario=t['scenario'],timeline=[{k:r.get(k) for k in fields} for r in sampled]))
    packet=dict(evidence=str(base),ready_sha256=digest(base/'READY.json'),freeze_sha256=report['freeze_sha256'],
                checkpoint_sha256=report['checkpoint_sha256'],report=report,trials=trials,
                relevant_code=[str(root/x) for x in ('src/loadshift_q/isaac/delivery.py','src/loadshift_q/mixed_terrain.py','src/loadshift_q/goals.py','src/loadshift_q/mission_speed.py','src/loadshift_q/docking.py','scripts/delivery_workflow.py')])
    write_json(out/'evidence-packet.json',packet)
    agents={'opus-counter':dict(description='Human-requested adversarial failure-elimination review',prompt=AGENT_PROMPT,model='inherit',tools=['Read','Grep','Glob'])}
    write_json(logs/'agents.json',agents);write_json(logs/'mcp.json',{'mcpServers':{}})
    prompt=f'Read {out / "evidence-packet.json"}, then raw timeseries and the relevant code. This is the authorized one-shot Opus counter review of exact frozen stage{report["level"]+1} update{count}. Read the project docking contract. Existing reviews are prior opinions, not authoritative conclusions. Do not assume they are correct. Examine failures independently and propose concrete causal fixes. Final answer only the specified Korean JSON. Current learning continues independently.'
    (logs/'prompt.txt').write_text(prompt,encoding='utf-8')
    command=[shutil.which('claude') or 'claude.exe','--print','--model',MODEL,'--effort',a.effort,'--agent','opus-counter','--agents',str(logs/'agents.json'),
        '--restricted','--permission-mode','dontAsk','--allowedTools','Read,Grep,Glob','--tools','Read,Grep,Glob',
        '--strict-mcp-config','--mcp-config',str(logs/'mcp.json'),'--disable-slash-commands','--no-session-persistence','--output-format','stream-json','--verbose','--include-partial-messages']
    execution=dict(status='running',requested_model=MODEL,requested_effort=a.effort,response_token_cap=64000,agent='opus-counter',evidence=str(base),ready_sha256=packet['ready_sha256'],logs=str(logs),started_at=stamp)
    write_json(out/'execution.json',execution);write_json(logs/'pointer.json',{'review':str(out)})
    print(json.dumps({'review':str(out),'status':'running'}),flush=True)
    env=os.environ.copy();env['CLAUDE_CODE_MAX_OUTPUT_TOKENS']='64000'
    with (logs/'prompt.txt').open('rb') as stdin,(logs/'claude-stream.jsonl').open('wb') as stdout,(logs/'claude.stderr').open('wb') as stderr:
        result=subprocess.run(command,cwd=root,env=env,stdin=stdin,stdout=stdout,stderr=stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:raw=stream_result(logs/'claude-stream.jsonl')
    except ValueError as exc:
        execution.update(status='failed',exit_code=result.returncode,reason=str(exc));write_json(out/'execution.json',execution);raise
    write_json(logs/'claude.json',raw);models=list((raw.get('modelUsage') or {}).keys())
    execution.update(exit_code=result.returncode,actual_models=models,session_id=raw.get('session_id'),finished_at=datetime.datetime.now().astimezone().isoformat())
    if result.returncode or raw.get('is_error') or models!=[MODEL]:
        execution.update(status='failed',reason='CLI failure or exact model not verified');write_json(out/'execution.json',execution)
        raise RuntimeError(execution['reason'])
    try:
        answer=raw.get('structured_output',raw.get('result',''))
        if isinstance(answer,str):
            answer=answer.strip()
            if answer.startswith('```'):answer=answer.split('\n',1)[1].rsplit('```',1)[0].strip()
            answer=json.loads(answer)
        if not isinstance(answer,dict) or answer.get('advisory_decision') not in ('maintain','correct','promote'):
            raise ValueError('Counter produced no valid advisory decision')
        if digest(base/'READY.json')!=packet['ready_sha256']:raise ValueError('Evidence changed during review')
    except (ValueError,IndexError) as exc:
        execution.update(status='failed',reason=f'Invalid terminal review: {exc}');write_json(out/'execution.json',execution);raise
    write_json(out/'opus-review.json',answer);execution.update(status='complete',result_sha256=digest(out/'opus-review.json'))
    write_json(out/'execution.json',execution);print(json.dumps({'review':str(out),'status':'complete'}),flush=True)


if __name__=='__main__':main()
