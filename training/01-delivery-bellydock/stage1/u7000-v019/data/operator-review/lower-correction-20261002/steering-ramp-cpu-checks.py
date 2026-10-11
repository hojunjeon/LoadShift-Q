"""CPU-only NumPy tensor mock tests; never imports Torch/Warp/Isaac or executes GPU code."""
from pathlib import Path
import ast
import importlib.util
import json
import math
import sys
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = Path(r'C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q')
spec = importlib.util.spec_from_file_location('isolated_ramp', ROOT/'diagnostic_steering_ramp.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Tensor:
    def __init__(self, value): self.a = np.asarray(value)
    def clone(self): return Tensor(self.a.copy())
    def abs(self): return Tensor(np.abs(self.a))
    def clamp(self, min, max): return Tensor(np.clip(self.a, min, max))
    def clamp_min(self, value): return Tensor(np.maximum(self.a, value))
    def detach(self): return self
    def cpu(self): return self
    def tolist(self): return self.a.tolist()
    def __int__(self): return int(self.a)
    def __getitem__(self, key): return Tensor(self.a[key.a if isinstance(key, Tensor) else key])
    def __setitem__(self, key, value): self.a[key.a if isinstance(key, Tensor) else key] = value.a if isinstance(value, Tensor) else value
    def __sub__(self, value): return Tensor(self.a-(value.a if isinstance(value, Tensor) else value))
    def __rsub__(self, value): return Tensor(value-self.a)
    def __mul__(self, value): return Tensor(self.a*(value.a if isinstance(value, Tensor) else value))
    def __rmul__(self, value): return self.__mul__(value)
    def __truediv__(self, value): return Tensor(self.a/(value.a if isinstance(value, Tensor) else value))
    def __gt__(self, value): return Tensor(self.a>value)
    def __lt__(self, value): return Tensor(self.a<value)
    def __and__(self, value): return Tensor(self.a & value.a)


class Ops:
    @staticmethod
    def atan2(y, x): return Tensor(np.arctan2(y.a, x.a))
    @staticmethod
    def where(mask, yes, no): return Tensor(np.where(mask.a, yes.a if isinstance(yes,Tensor) else yes, no.a if isinstance(no,Tensor) else no))
    @staticmethod
    def ones_like(value): return Tensor(np.ones_like(value.a))
    @staticmethod
    def cat(values, dim): return Tensor(np.concatenate([v.a for v in values], axis=dim))


def current_original_goal_velocity():
    # Execute the original arithmetic AST; replace only lazy import resolution with CPU tensor ops.
    tree = ast.parse((REPO/'src/loadshift_q/mission_speed.py').read_text(encoding='utf-8'))
    names = ('speed_for_level','goal_velocity')
    selected = [n for n in tree.body if getattr(n,'name',None) in names]
    for node in selected:
        node.body = [n for n in node.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
    constant = next(n.value.value for n in tree.body if isinstance(n,ast.Assign) and any(getattr(t,'id',None)=='STOP_COMMAND_RADIUS' for t in n.targets))
    dock = ast.parse((REPO/'src/loadshift_q/docking.py').read_text(encoding='utf-8'))
    brake = next(n.value.value for n in dock.body if isinstance(n,ast.Assign) and any(getattr(t,'id',None)=='BRAKE_RADIUS' for t in n.targets))
    scope = dict(torch=Ops, BRAKE_RADIUS=brake, STOP_COMMAND_RADIUS=constant)
    exec(compile(ast.Module(body=selected,type_ignores=[]),'<original-goal_velocity CPU import substitution>','exec'),scope)
    return scope['goal_velocity']


checks=[]
def passed(name): checks.append(name)
angles=np.asarray([-math.pi,-math.pi/2,-.8,-.61,-.6,-.55,-.5,-.3,0,.3,.5,.55,.6,.61,.8,math.pi/2,math.pi])
distances=np.asarray([2.,1.,.31,.3,.25,.075,.049])
pairs=[(d,a) for d in distances for a in angles]
distance=Tensor([d for d,a in pairs])
local=Tensor([[d*math.cos(a),d*math.sin(a)] for d,a in pairs])
unchanged_local=local.a.copy(); unchanged_distance=distance.a.copy()
original=current_original_goal_velocity()
reference=original(local,distance,0).a.copy()
called=[]; returned=[]
def observe_original(*args):
    called.append(1); result=original(*args); returned.append(result); return result
baseline=module.LocalGoalVelocity('baseline',observe_original,Ops)
actual_baseline=baseline(local,distance,0)
assert len(called)==1 and np.array_equal(actual_baseline.a,reference)
assert np.array_equal(returned[-1].a,reference)
passed('119-row baseline preserves exact current original command and calls original once')
ramp=module.LocalGoalVelocity('ramp',observe_original,Ops)
actual=ramp(local,distance,0)
bearing=np.arctan2(local.a[:,1],local.a[:,0])
gain=np.where(distance.a>.3,np.clip((.6-np.abs(bearing))/.1,0.,1.),1.)
expected=reference.copy(); expected[:,:2]*=gain[:,None]
assert len(called)==2 and np.allclose(actual.a,expected,rtol=0.,atol=3e-16)
assert np.array_equal(actual.a[:,2],reference[:,2])
assert np.array_equal(returned[-1].a,reference)
assert np.array_equal(local.a,unchanged_local) and np.array_equal(distance.a,unchanged_distance)
passed('119-row ramp formula, signed bearings, original yaw, near<=.3 commands, input/output immutability')
for angle,want in ((.49,1.),(.5,1.),(.55,.5),(.6,0.),(.61,0.),(-.55,.5)):
    angle_local=Tensor([[2.*math.cos(angle),2.*math.sin(angle)]])
    ramp(angle_local,Tensor([2.]),0)
    assert abs(ramp.last['applied_gain'].a[0]-want)<1e-14
passed('0.50/0.60 transition endpoints and +/-0.55 midpoint verified')
# Actual command may be modified by downstream LOWER masking: context must report the real buffer.
command=Tensor([[.011,-.007,.123]])
native=SimpleNamespace(dock=SimpleNamespace(phase=Tensor([2])),command_manager=SimpleNamespace(get_term=lambda name:SimpleNamespace(vel_command_b=command)))
context=ramp.context(native)
assert context['actual_policy_input_command_b']==[.011,-.007,.123]
assert context['phase']==2 and not context['far_translation_below_0p2_m_s']
passed('context reads actual native policy command buffer, preserves cached base/ramp distinction and phase stall scope')
raw=[0.]*49; raw[9:12]=context['actual_policy_input_command_b']
assert module.actual_input_command(raw,context,dict(command_slice=[9,12]))==context['actual_policy_input_command_b']
bad=raw.copy();bad[10]+=.01
try: module.actual_input_command(bad,context,dict(command_slice=[9,12]))
except RuntimeError: pass
else: raise AssertionError('stale actual policy observation not rejected')
passed('actual49-input command slice agreement and stale-input rejection')
original_physical=module.physical_state;original_sea=module.cached_actuator_state
module.physical_state=lambda env:dict(robot=[0.,0.,.5],cargo=[.02,.01,.8])
module.cached_actuator_state=lambda env:dict(legs=dict(hidden=[.01]))
cfg=SimpleNamespace(eye=(9.,8.,7.),lookat=(6.,5.,4.))
def set_camera_view(eye,target):cfg.eye=tuple(eye);cfg.lookat=tuple(target)
sim=SimpleNamespace(cfg=SimpleNamespace(visualizer_cfgs=[cfg]),set_camera_view=set_camera_view)
camera=module.freeze_initial_camera(SimpleNamespace(env=SimpleNamespace(sim=sim,camera_mode='follow')))
assert camera['contract']['eye']==[4.,-4.,3.] and camera['contract']['lookat']==[1.,0.,.5]
assert camera['contract']['camera_mode']=='free' and camera['physics_steps']==0
module.physical_state=original_physical;module.cached_actuator_state=original_sea
passed('common camera cfg freeze without physical/SEA mutation in mock')
cli=SimpleNamespace(repo=REPO,protected_contract=ROOT/'steering-ramp-protected-contract.json',balance_helper=ROOT/'diagnostic_balance.py')
module.check_protected(cli)
process=module.disk_process_contract(cli)
module.assert_process_contract(process,process.copy())
changed=process.copy(); changed['runtime_sha256']='changed'
try: module.assert_process_contract(changed,process)
except RuntimeError: pass
else: raise AssertionError('mixed runtime not rejected')
passed('protected AST/full-file contract and mixed process runtime rejection')
# The original helper and previous runner files are read-only verified, never imported here.
assert module.digest(ROOT/'diagnostic_lower_and_hold_pair.py')=='db5987738ca925bb8c6c7810077e1f2797960956c7938c36f764e8b939b822e8'
assert module.digest(ROOT/'diagnostic_heading_rollout.py')=='da21214c78b48729a2954b8882de5c6cd1ca59011ba53bc8fd4e7d5e762ce446'
assert module.digest(ROOT/'diagnostic_balance.py')=='5bb7c64b14f60253e7960b82ded829ac7cd4dd863f350d328061b96a6099b85d'
passed('previous paired/heading/helper SHA unchanged')
assert all(name not in sys.modules for name in ('torch','warp','isaaclab','loadshift_q'))
passed('no GPU or repository module import')
result=dict(passed=len(checks),failed=0,checks=checks,rows_per_mode=len(pairs),diagnostic_runner_sha256=module.digest(ROOT/'diagnostic_steering_ramp.py'),protected_contract_sha256=module.digest(cli.protected_contract),gpu_started=False,repository_mutations=False)
(ROOT/'steering-ramp-cpu-checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps(result,indent=2))
