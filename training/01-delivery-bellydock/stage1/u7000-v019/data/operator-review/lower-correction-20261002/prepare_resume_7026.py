"""Read-only preflight for the parent-approved current-state continuation."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
from filelock import FileLock
ROOT=Path(r'C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q')
WORK=Path(__file__).parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
expected={
'src/loadshift_q/isaac/delivery.py':'cd1f211fd24ffeb95a75c747a45b422128d8e063bc8affe413f8389856e8a772',
'src/loadshift_q/docking.py':'a3b4b8e55ab8b4eaf3ca58b29c5b2eb5ec19b59cd46911762321f68af0564a5e',
'src/loadshift_q/mission_speed.py':'9e4a447289495813e0f6321748d991b9f8fa3a2fa1a2d2ab1f723b68d5d77ae5',
'src/loadshift_q/training_gate.py':'b05068252d00b76504d28942c67c4b7d99315e9826191d2893723f81d44fd8c0',
'scripts/delivery_workflow.py':'b8476ebb29db3503dee7ee11dd8f807159b9f2e084326cbf1bafe438ebd285bd',
'configs/gui_learning.json':'db55a451212e373ccd59c809be03275b490faa3c1410359123a61f1b724e3a44',
'assets/pretrained/anymal-c-flat-official.pt':'0a390f3cff1691c44d52d3fd78d6e36cad712d39c9c935a205f79173bfbac304'}
with FileLock(str(ROOT/'runs/delivery/gpu.lock'),timeout=0):
    active=read(ROOT/'runs/delivery/active-run.json'); run=Path(active['run'])
    assert run.name=='continue-s1-u6993-1790919537675772500'
    state=read(run/'state.json'); control=read(run/'control.json')
    assert state['completed_updates']==7026 and state['checkpoint_completed_updates']==7026
    assert state['stage']==1 and state['status']=='awaiting_correction'
    assert not state['user_stopped'] and not state['stage_change']
    # Native human-stop semantics are authoritative, never override them.
    import sys
    sys.path.insert(0,str(ROOT/'src'))
    from loadshift_q.training_gate import human_stop
    assert not human_stop(state,control)
    checkpoint=Path(state['checkpoint'])
    assert sha(checkpoint)=='a08ea873a8fd96034055e491a6a4a5f4e74d182e0ec923c4ae2c5b505e86d0c3'
    for path,digest in expected.items():assert sha(ROOT/path)==digest,path
    tests=read(WORK/'lower-production-regression.json')
    assert tests['passed']==136 and tests['failed']==0 and tests['actual_source_sha256']==expected['src/loadshift_q/isaac/delivery.py']
    assert 'status = "PAUSED"' in Path(r'C:\Users\SSAFY\.codex\automations\loadshift-q\automation.toml').read_text(encoding='utf-8')
    identity=read(WORK/'checkpoint7026-identity.json')
    result={
      'preflight_at_utc':datetime.now(timezone.utc).isoformat(),'ready':True,
      'source_run':str(run),'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
      'actual_count':7026,'effective_saved_policy_updates':4672,'lost_policy_updates':2354,
      'recovery_before':19,'expected_recovery_after':20,'next_boundary':7500,
      'stage':1,'next_episode':state['next_episode'],'source_sha256':expected,
      'weights_optimizer_count_preserved':True,'initial_components':{k:v for k,v in identity.items() if k.endswith('_state_dict_sha256')},
      'single_gpu_lock_exclusive_preflight':True,'controller_paused':True,
      'selected_changes':{'lower':'adopted','hold':'existing unchanged','steering_ramp':'off','teacher':'existing unchanged'},
      'next_checks':'First completed actual PPO update, manifest lineage/load_optimizer and same native 8192-batch GUI; full7500 READY/freeze/video/metrics review.'}
    (WORK/'resume7026-preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
