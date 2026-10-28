"""Planned stepping: plan inputs, touchdown score, stride and the 1114 -> 1136 checkpoint widening (2026-10-28)."""
import pytest
import torch
from loadshift_q import goal_reach as gr


def test_plan_inputs_order_scale_and_clip():
    way = torch.tensor([[[.4, 0.], [.8, .1], [3., -3.]]]);tgt = torch.tensor([[[.2, .05, 0.], [-.1, 0., .1], [0., 0., 0.], [0., 0., -.3]]])
    out = gr.plan_inputs(way, tgt, torch.tensor([[True, False, True, True]]))
    assert out.shape == (1, gr.PLAN_INPUTS)
    assert torch.allclose(out[0, :6], torch.tensor([.4, 0., .8, .1, 2., -2.]))  # clipped at +-2 PLAN_SCALE_M
    assert torch.allclose(out[0, 6:9], torch.tensor([.2, .05, 0.])) and torch.allclose(out[0, 18:], torch.tensor([1., 0., 1., 1.]))


def test_touchdown_score_and_stride():
    s = gr.foothold_score(torch.tensor([0., .08, .3]))
    assert abs(float(s[0])-1.) < 1e-6 and abs(float(s[1])-.368) < .01 and 0. <= float(s[2]) < 1e-5
    a = gr.stride_ahead(torch.tensor([0., .5, 2.]))
    assert torch.allclose(a, torch.tensor([gr.STRIDE_MIN_M, .5*gr.STRIDE_TIME_S, gr.STRIDE_MAX_M]))


def _checkpoint(actor_in, critic_in):
    torch.manual_seed(0)
    actor = {'mlp.0.weight': torch.randn(8, actor_in), 'mlp.0.bias': torch.randn(8)}
    critic = {'mlp.0.weight': torch.randn(8, critic_in), 'mlp.0.bias': torch.randn(8)}
    state = {0: {'exp_avg': torch.randn(8, actor_in), 'exp_avg_sq': torch.rand(8, actor_in)},
             2: {'exp_avg': torch.randn(8, critic_in), 'exp_avg_sq': torch.rand(8, critic_in)}}
    return {'actor_state_dict': actor, 'critic_state_dict': critic, 'optimizer_state_dict': {'state': state}, 'infos': {}, 'iter': 7}


def test_expand_plan_keeps_actions_and_values(monkeypatch):
    monkeypatch.setattr(gr, 'PLANNED_STEPPING', True);monkeypatch.setattr(gr, 'LAYOUT', 'goal-reach-1136-plan-v1')
    n, p = gr.INPUTS_1114, gr.PRIVILEGED;saved = _checkpoint(n, n+p);out = gr.expand_plan(saved)
    a, c = out['actor_state_dict']['mlp.0.weight'], out['critic_state_dict']['mlp.0.weight']
    assert a.shape == (8, n+gr.PLAN_INPUTS) and c.shape == (8, n+gr.PLAN_INPUTS+p)
    obs, priv = torch.randn(3, n), torch.randn(3, p);plan = torch.randn(3, gr.PLAN_INPUTS)
    old_a = obs@saved['actor_state_dict']['mlp.0.weight'].T;new_a = torch.cat((obs, plan), 1)@a.T
    old_c = torch.cat((obs, priv), 1)@saved['critic_state_dict']['mlp.0.weight'].T;new_c = torch.cat((obs, plan, priv), 1)@c.T
    assert torch.allclose(old_a, new_a, atol=1e-4) and torch.allclose(old_c, new_c, atol=1e-4)
    sq = out['optimizer_state_dict']['state'][2]['exp_avg_sq']
    assert sq.shape == c.shape and torch.allclose(sq[:, n:n+gr.PLAN_INPUTS], saved['optimizer_state_dict']['state'][2]['exp_avg_sq'].mean(1, keepdim=True).expand(-1, gr.PLAN_INPUTS))
    assert out['infos']['plan_upgrade']['from'] == gr.LAYOUT_1114 and saved['actor_state_dict']['mlp.0.weight'].shape == (8, n)


def test_expand_plan_refuses_without_planned_stepping_or_other_widths(monkeypatch):
    monkeypatch.setattr(gr, 'PLANNED_STEPPING', False)
    with pytest.raises(ValueError):gr.expand_plan(_checkpoint(gr.INPUTS_1114, gr.INPUTS_1114+gr.PRIVILEGED))
    monkeypatch.setattr(gr, 'PLANNED_STEPPING', True)
    with pytest.raises(ValueError):gr.expand_plan(_checkpoint(gr.INPUTS_706, gr.INPUTS_706+gr.PRIVILEGED_706))
