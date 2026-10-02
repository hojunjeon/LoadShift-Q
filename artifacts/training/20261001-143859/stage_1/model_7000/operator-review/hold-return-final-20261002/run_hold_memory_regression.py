"""Test actual imported production dependencies with one memory-only expression change."""
from pathlib import Path
import ast
import inspect
import os
import sys
import textwrap
import json

workspace=Path(__file__).parent
repo=Path(r'C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q')
sys.path.insert(0,str(repo/'src'))
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import warp as wp
wp.config.kernel_cache_dir=str(workspace/'warp-cache')
import torch
import pytest
import analyze_heading_diagnostics as h
from loadshift_q.isaac import delivery as actual

source_path=Path(inspect.getfile(actual));before=h.digest(source_path)
original=textwrap.dedent(inspect.getsource(actual.docking_progress))
old='2.*(env.dock.phase==3)';new='2.*((env.dock.phase==3)|(env.dock.phase==4))'
assert original.count(old)==1
candidate=original.replace(old,new,1);assert candidate.replace(new,old,1)==original
namespace=dict(actual.docking_progress.__globals__)
exec(compile(ast.parse(candidate),'<one-expression-memory-hold-candidate>','exec'),namespace)
actual.docking_progress=namespace['docking_progress']
os.chdir(workspace)
code=pytest.main([str(workspace/'test_completed_hold_reward.py'),str(workspace/'test_hold_reward_reproduction.py'),
    '-q','--disable-warnings','-p','no:cacheprovider',f'--rootdir={workspace}',f'--confcutdir={workspace}',
    f'--junitxml={workspace / "hold-memory-regression.junit.xml"}'])
assert h.digest(source_path)==before and not torch.cuda.is_initialized()
h.write_json(workspace/'hold-memory-regression.json',dict(actual_source_sha256=before,production_source_unchanged=True,
    mode='actual imported dependencies + one in-memory expression; hold not applied',cuda_initialized=False,
    pytest_exit_code=code,actual_function_imported=True,simulator_constructed=False))
print(json.dumps(dict(pytest_exit_code=code,source_sha256=before,source_unchanged=True,cuda_initialized=False)))
raise SystemExit(code)
