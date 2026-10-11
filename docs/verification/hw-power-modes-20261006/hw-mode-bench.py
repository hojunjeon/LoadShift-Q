"""Power-mode benchmark (2026-10-06): same checkpoint and 8-update smoke as hardware-efficient-20261004. Experiments only."""
from pathlib import Path
import json,sys,subprocess,time,base64,statistics,datetime,psutil
from filelock import FileLock
root=Path.cwd();sys.path.insert(0,str(root/'src'))
from loadshift_q.run_paths import execution_path
from loadshift_q.training_gate import read_json,write_json,digest
mode=sys.argv[1];jobs=[tuple(int(x) for x in v.split('x')) if 'x' in v else (12288,int(v)) for v in sys.argv[2:]]
plan=read_json(root/'runs/experiments/hardware-efficient-20261004/plan.json');source=Path(plan['checkpoint'])
assert source.is_file() and digest(source)==plan['checkpoint_sha256']
out=root/'runs/experiments/hw-power-modes-20261006';out.mkdir(parents=True,exist_ok=True)
def quote(v):return "'"+str(v).replace("'","''")+"'"
results=read_json(out/'results.json') or []
for envs,w in jobs:
 with FileLock(str(root/'runs/delivery/gpu.lock'),timeout=0):pass
 folder=out/(f'{mode}-w{w}' if envs==12288 else f'{mode}-e{envs}-w{w}')
 if folder.exists():raise RuntimeError(f'{folder} exists; keep earlier evidence')
 launch=root/'logs/learning/20261001-143859/launches'/f'{datetime.datetime.now():%Y%m%d-%H%M%S}-hw-{mode}-w{w}';launch.mkdir(parents=True)
 args=['scripts/delivery_workflow.py','train','--run',str(folder),'--benchmark-checkpoint',str(source),'--smoke-updates','8','--num-envs',str(envs),'--learning-strategy','phase-bridge-v1']
 script=(f"$env:PYTHONUTF8='1'; $env:LOADSHIFT_TILE_WORKERS='{w}'; & {quote(root/'scripts/gui_learning.ps1')} -Mode Detach -Program {quote(root/'vendor/IsaacLab/.venv/Scripts/python.exe')} "
        f"-ProgramArguments @({','.join(quote(v) for v in args)}) -StdoutLog {quote(launch/'stdout.log')} -StderrLog {quote(launch/'stderr.log')} -StartupSeconds 2")
 launched=subprocess.run(['powershell.exe','-NoProfile','-EncodedCommand',base64.b64encode(script.encode('utf-16le')).decode()],capture_output=True,text=True)
 if launched.returncode:raise RuntimeError(launched.stderr)
 meta=json.loads(launched.stdout);write_json(folder/'launch.json',meta);proc=psutil.Process(meta['pid']);begin=time.monotonic();samples=[]
 while proc.is_running() and proc.status()!=psutil.STATUS_ZOMBIE:
  nv=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm','--format=csv,noheader,nounits'],text=True).strip().split(',')
  mem=psutil.virtual_memory()
  try:state=read_json(execution_path(folder)/'state.json') or {}
  except Exception:state={}
  samples.append(dict(wall_s=time.monotonic()-begin,vram_mib=float(nv[0]),gpu_pct=float(nv[1]),power_w=float(nv[2]),temp_c=float(nv[3]),sm_mhz=float(nv[4]),
                      cpu_pct=psutil.cpu_percent(),ram_used_mib=mem.used/2**20,ram_available_mib=mem.available/2**20,status=state.get('status')))
  write_json(out/'progress.json',dict(run=folder.name,elapsed_s=time.monotonic()-begin,latest=samples[-1]))
  if time.monotonic()-begin>1500:raise RuntimeError('Probe exceeded bounded runtime; left running for diagnosis')
  time.sleep(3)
 wall=time.monotonic()-begin;run=execution_path(folder);state=read_json(run/'state.json');updates=[]
 for line in (launch/'stdout.log').read_text(encoding='utf-8',errors='replace').splitlines():
  if line.startswith('{"completed_updates"'):updates.append(json.loads(line))
 manifest=read_json(run/'manifest.json');proof=read_json(run/'startup-preservation.json')
 clean=bool(state and manifest['evidence']['smoke'] and manifest['num_envs']==envs and state.get('status')=='smoke_complete' and len(updates)==8
            and proof['source_sha256']==plan['checkpoint_sha256'] and all(proof['exact_tensor_and_optimizer_checks'].values()))
 steady=updates[2:];n=envs*32;busy=[x for x in samples if x['gpu_pct']>50]
 med=lambda xs:statistics.median(xs) if xs else None
 summary=dict(mode=mode,tile_workers=w,envs=envs,run=str(run),clean=clean,end_state=state.get('status') if state else None,completed_updates=len(updates),
  median_transitions_per_s=med([r['transitions_per_s'] for r in steady]),median_collect_s=med([r['collect_s'] for r in steady]),median_learn_s=med([r['learn_s'] for r in steady]),
  end_to_end_transitions_per_s=n*len(updates)/wall,wall_s=wall,gpu_power_busy_median_w=med([x['power_w'] for x in busy]),gpu_power_peak_w=max(x['power_w'] for x in samples),
  sm_mhz_busy_median=med([x['sm_mhz'] for x in busy]),gpu_util_busy_median=med([x['gpu_pct'] for x in busy]),cpu_pct_median=med([x['cpu_pct'] for x in samples]),
  cpu_pct_peak=max(x['cpu_pct'] for x in samples),vram_peak_mib=max(x['vram_mib'] for x in samples),ram_used_peak_mib=max(x['ram_used_mib'] for x in samples),
  ram_available_min_mib=min(x['ram_available_mib'] for x in samples),temperature_peak_c=max(x['temp_c'] for x in samples),
  terrain_prefetch=(read_json(run/'manifest.json') or {}).get('terrain_prefetch'),updates=updates,samples=samples)
 write_json(folder/'measurement.json',summary);results.append({k:v for k,v in summary.items() if k not in ('updates','samples')});write_json(out/'results.json',results)
 print(json.dumps(results[-1]),flush=True)
 if not clean:raise RuntimeError('Incomplete probe; production untouched')
 time.sleep(10)
