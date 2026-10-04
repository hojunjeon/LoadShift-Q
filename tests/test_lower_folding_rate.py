"""The real shared step preserves raw PPO actions and unaffected control paths."""
from types import SimpleNamespace as NS
import torch
from loadshift_q.isaac.delivery import DeliveryEnv,limit_lower_folding
from isaaclab.managers.action_manager import ActionManager
from isaaclab.envs import ManagerBasedRLEnv


def test_lower_folding_bound_and_unaffected_commands():
    torch.manual_seed(7000)
    action=torch.randn(5,12);previous=torch.randn(5,12);original=action.clone()
    direction=torch.tensor([0.,0.,0.,0.,1.,-1.,1.,-1.,-1.,1.,-1.,1.]).expand_as(action)
    phase=torch.arange(5);limited=limit_lower_folding(action,previous,phase,direction,.5,.02)
    affected=(phase[:,None]>=2)&(direction*(action-previous)>.06)
    assert torch.equal(action,original)
    assert torch.equal(limited[~affected],action[~affected])
    assert torch.all((direction*(limited-previous)*.5)[affected]<=.030001)
    # A sustained large fold reaches its original target over time; no scripted final posture.
    target=torch.full((1,12),4.);prior=torch.zeros_like(target);fold=torch.ones_like(target)
    for _ in range(67):prior=limit_lower_folding(target,prior,torch.tensor([2]),fold,.5,.02)
    assert torch.equal(prior,target)


def test_shared_training_and_evaluation_step_records_applied_action_and_reset(monkeypatch):
    manager=NS(_action=torch.zeros(1,12),_prev_action=torch.zeros(1,12),_terms={})
    manager.process_action=lambda a:ActionManager.process_action(manager,a)
    manager.total_action_dim=12;manager.device='cpu';manager.action=manager._action
    fields=NS(command_manager=NS(get_term=lambda _:NS(vel_command_b=torch.zeros(1,3))),distance=torch.ones(1),
           dock=NS(phase=torch.tensor([2])),_telemetry_command_valid=torch.zeros(1,dtype=torch.bool),
           action_manager=manager,lower_fold_direction=torch.ones(1,12),cfg=NS(actions=NS(joint_pos=NS(scale=.5)),evaluation=False,gui_training=False),
           step_dt=.02,_command=lambda:None,observation_manager=NS(compute=lambda:manager.action.clone()),path=[],snapshot=lambda:'snapshot')
    class StepEnv(DeliveryEnv):step_dt=.02
    env=object.__new__(StepEnv);env.__dict__.update(vars(fields))
    monkeypatch.setattr('loadshift_q.isaac.delivery.dock_potential',lambda _:torch.zeros(1))
    monkeypatch.setattr(ManagerBasedRLEnv,'step',lambda e,a:(manager.process_action(a),0,0,0,{}))
    raw=torch.ones(1,12);before=raw.clone()
    DeliveryEnv.step(env,raw);assert torch.allclose(manager.action,torch.full_like(raw,.06))
    env.cfg.evaluation=True
    DeliveryEnv.step(env,raw);assert torch.allclose(manager.action,torch.full_like(raw,.12)) and env.path==['snapshot']
    assert torch.equal(raw,before)
    ActionManager.reset(manager,torch.tensor([0]));assert torch.equal(manager.action,torch.zeros_like(raw))
    DeliveryEnv.step(env,raw);assert torch.allclose(manager.action,torch.full_like(raw,.06))
    env.dock.phase.fill_(0);DeliveryEnv.step(env,raw);assert torch.equal(manager.action,raw)
