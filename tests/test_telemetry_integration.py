"""CPU checks for logging at the native step boundary, without starting physics."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import math
import torch
from loadshift_q.telemetry import navigation_telemetry, TELEMETRY_SCHEMA

SOURCE=Path(__file__).resolve().parents[1]/'src/loadshift_q/isaac/delivery.py'

def delivery_methods(base, names):
    tree=ast.parse(SOURCE.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DeliveryEnv')
    methods=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in names]
    node=ast.ClassDef(name='DeliveryEnv',bases=[ast.Name(id='Base',ctx=ast.Load())],keywords=[],body=methods,decorator_list=[])
    namespace=dict(Base=base,torch=torch,math=math,navigation_telemetry=navigation_telemetry,
                   TELEMETRY_SCHEMA=TELEMETRY_SCHEMA,dock_potential=lambda e:torch.zeros(1))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(SOURCE),'exec'),namespace)
    return namespace['DeliveryEnv']

def test_step_captures_policy_input_before_command_and_keeps_native_call_order():
    calls=[]
    command=torch.tensor([[.4,.1,.7]])
    original=command.clone();action=torch.tensor([[1.,2.]])
    action_copy=action.clone()
    class Native:
        def step(self, incoming):
            calls.append('physics')
            assert incoming is action and torch.equal(incoming,action_copy)
            assert torch.allclose(command,original+.1)
            self.distance-=.02;self.dock.phase+=1
            return ('old_observations',torch.tensor([3.]),torch.tensor([False]),{'sentinel':True})
    Env=delivery_methods(Native,{'step'})
    e=Env();e.command_manager=NS(get_term=lambda _:NS(vel_command_b=command))
    e.distance=torch.tensor([2.]);e.dock=NS(phase=torch.tensor([0]))
    e._telemetry_command_valid=torch.tensor([False]);e.cfg=NS(evaluation=True,gui_training=True);e.path=[]
    def update_command():
        calls.append('command');command.add_(.1)
    def observations():
        calls.append('observations');return command.clone()
    def snapshot():
        calls.append('snapshot');return {'captured_command':e._telemetry_policy_command.clone()}
    e._command=update_command;e.observation_manager=NS(compute=observations)
    e.snapshot=snapshot;e._camera=lambda:calls.append('camera')
    result=e.step(action)
    assert calls==['command','physics','command','observations','snapshot','camera']
    assert torch.equal(action,action_copy)
    assert torch.equal(e._telemetry_policy_command,original)
    assert torch.equal(e._telemetry_previous_phase,torch.tensor([0]))
    assert torch.equal(e._telemetry_previous_distance,torch.tensor([2.]))
    assert e._telemetry_command_valid.item()
    assert torch.allclose(result[0],original+.2)
    assert result[1].item()==3. and result[3]=={'sentinel':True}

def test_navigation_reads_saved_command_and_physics_without_mutation_or_control_calls():
    Env=delivery_methods(object,{'_navigation_telemetry'})
    position=torch.tensor([[0.,0.,.4]])
    quaternion=torch.tensor([[0.,0.,math.sin(math.pi/4),math.cos(math.pi/4)]])
    velocity=torch.tensor([[.2,0.,0.]])
    angular=torch.tensor([[0.,0.,.3]])
    e=Env();e.scene={'robot':NS(data=NS(root_link_pos_w=NS(torch=position),root_link_quat_w=NS(torch=quaternion),
        root_lin_vel_w=NS(torch=velocity),root_ang_vel_w=NS(torch=angular)))}
    e.goal=torch.tensor([[2.,0.,.02]]);e.dock=NS(phase=torch.tensor([1]));e.step_dt=.02
    e._telemetry_policy_command=torch.tensor([[0.,0.,-.8]])
    e._telemetry_previous_distance=torch.tensor([2.02]);e._telemetry_previous_phase=torch.tensor([0])
    e._telemetry_command_valid=torch.tensor([True])
    inputs=[position,quaternion,velocity,angular,e.goal,e.dock.phase,e._telemetry_policy_command,
            e._telemetry_previous_distance,e._telemetry_previous_phase,e._telemetry_command_valid]
    copies=[t.clone() for t in inputs]
    e._command=lambda:(_ for _ in ()).throw(AssertionError('telemetry called control'))
    result=e._navigation_telemetry()
    assert math.isclose(result['base_yaw_rad'].item(),math.pi/2,abs_tol=1e-6)
    assert math.isclose(result['goal_heading_error_rad'].item(),-math.pi/2,abs_tol=1e-6)
    assert math.isclose(result['goal_distance_progress_m_per_s'].item(),1.,abs_tol=1e-5)
    assert result['phase_changed'].item() and result['policy_command_valid'].item()
    assert torch.equal(result['policy_command_b'],e._telemetry_policy_command)
    assert all(torch.equal(a,b) for a,b in zip(inputs,copies))
    result['policy_command_b'].zero_();result['policy_command_valid'].fill_(False)
    assert torch.equal(e._telemetry_policy_command,copies[6]) and e._telemetry_command_valid.item()
