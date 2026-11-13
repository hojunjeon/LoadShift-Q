"""Planned stepping: plan inputs, touchdown score, stride and the 1114 -> 1136 checkpoint widening (2026-10-28)."""
import math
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
    s = gr.foothold_score(torch.tensor([0., gr.FOOTHOLD_PRECISE_SIGMA_M, gr.FOOTHOLD_SIGMA_M, .35, 1.]))
    # 2026-11-09: a broad term (0..1) plus a precise one (0..FOOTHOLD_PRECISE_SHARE, 1 on stone fields: on the hold 2, 6 cm off about 1.3;
    # 0 elsewhere since 2026-11-10: on the hold 1, 6 cm off 0.94); 25 cm off 0.37 either way
    import math
    near = math.exp(-(gr.FOOTHOLD_PRECISE_SIGMA_M/gr.FOOTHOLD_SIGMA_M)**2)+gr.FOOTHOLD_PRECISE_SHARE*math.exp(-1.)
    assert abs(float(s[0])-1.-gr.FOOTHOLD_PRECISE_SHARE) < 1e-6 and abs(float(s[1])-near) < 1e-4 and abs(float(s[2])-.368) < .01
    assert gr.FOOTHOLD_PRECISE_SHARE == (1. if gr.STONES_ACTIVE else 0.) and gr.FOOTHOLD_WEIGHT == (1. if gr.STONES_ACTIVE else 0. if gr.STEPPING_V3 else .25)
    assert gr.MIN_STEP_M == (.08 if gr.STONES_ACTIVE else 0.) and gr.FOOT_SLIP_WEIGHT == (.5 if gr.STONES_ACTIVE else 0.)
    # stepping-v3 (terrain v16, 2026-11-10): the outcome terms replace the planner target; off elsewhere
    assert (gr.TOUCHDOWN_BAD_WEIGHT > 0) == gr.STEPPING_V3 and (gr.STUMBLE_WEIGHT > 0) == gr.STEPPING_V3
    assert gr.STEP_REPLAY_ACTIVE == (gr.STONES_ACTIVE or gr.STEPPING_V3) and not (gr.STONES_ACTIVE and gr.STEPPING_V3)
    assert .05 < float(s[3]) < .3 and 0. <= float(s[4]) < 1e-5
    a = gr.stride_ahead(torch.tensor([0., .5, 2.]))
    assert torch.allclose(a, torch.tensor([gr.STRIDE_MIN_M, .5*gr.STRIDE_TIME_S, gr.STRIDE_MAX_M]))


def test_stepping_replay_mixes_stage_4_5_maps_from_stage_6():
    import random
    draw = random.Random(0);levels = [gr.replay_level(7, draw) for _ in range(4000)]
    share = sum(l != 7 for l in levels)/len(levels)
    assert abs(share-gr.STEP_REPLAY_SHARE) < .03 and set(levels) <= {7}|{s-1 for s in gr.STEP_REPLAY_STAGES}
    assert all(gr.replay_level(4, random.Random(k)) == 4 for k in range(200))  # stage 5 learner: no replay (its own ground carries fields)
    # trainlog 147: with the trainer's map count the band maps are every 4th map, never two in a row
    rotation = [gr.replay_level(7, random.Random(k), k) for k in range(400)]
    assert [l != 7 for l in rotation[:8]] == [False, False, False, True]*2
    assert sum(l != 7 for l in rotation) == 100 and set(rotation) == {7, 3, 4}
    assert gr.replay_level(4, random.Random(0), 3) == 4


def test_route_heading_score_is_zero_on_the_route_and_grows_with_angle_and_speed():
    # s7 3800 review: 0 on the route, about -0.46 x 1.5 at 1 rad above the progress cap, scaled down below it, -2 walking backwards
    h = torch.tensor([.3, .3, .3, .3, .3, -3.])
    v = torch.stack([torch.tensor([math.cos(a), math.sin(a)])*s for a, s in ((.3, 1.6), (1.3, 1.6), (1.3, .3), (.3+math.pi, 1.), (0., 0.), (3.2, 1.))])
    out = gr.route_heading_score(v, h)
    assert abs(float(out[0])) < 1e-6 and abs(float(out[1])-(math.cos(1.)-1.)) < 1e-5
    assert abs(float(out[2])-(math.cos(1.)-1.)*.3/gr.PROGRESS_CAP) < 1e-5 and abs(float(out[3])+2.) < 1e-5
    assert float(out[4]) == 0. and abs(float(out[5])-(math.cos(6.2)-1.)) < 1e-5  # standing still costs nothing; -3 and 3.2 rad are 0.08 rad apart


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


def test_plan_inset_draws_feet_in_the_base_frame_and_skips_rows_without_a_plan():
    import importlib.util, math
    from pathlib import Path
    from PIL import Image, ImageDraw
    spec = importlib.util.spec_from_file_location('wf_inset', Path(__file__).parents[1]/'scripts'/'delivery_workflow.py')
    wf = importlib.util.module_from_spec(spec);spec.loader.exec_module(wf)
    yaw = math.pi/2;base = [3., 4., .6]  # facing +y: a foot 0.45 m forward, 0.3 m left sits at world (+3 - 0.3, +4 + 0.45)
    feet = [[2.7, 4.45, 0.], [2.7, 3.55, 0.], [3.3, 4.45, 0.], [3.3, 3.55, 0.]]
    state = dict(position=base, base_yaw_rad=yaw, feet_xyz=feet, plan_swing_footholds=feet, plan_feasible=[True]*4, plan_waypoints=[], foot_contacts=[True]*4)
    img = Image.new('RGB', (300, 300));assert wf.draw_plan_inset(ImageDraw.Draw(img), state, (0, 0))
    half, k = wf.PLAN_INSET_PX/2, wf.PLAN_INSET_PX/2/wf.PLAN_INSET_M
    lf = img.getpixel((round(half-.3*k), round(half-.45*k)));rh = img.getpixel((round(half+.3*k), round(half+.45*k)))
    assert lf == wf.PLAN_FOOT_COLORS[0] and rh == wf.PLAN_FOOT_COLORS[3]  # LF up-left, RH down-right
    assert not wf.draw_plan_inset(ImageDraw.Draw(img), dict(position=base), (0, 0))


def test_pad_partner_widens_the_frozen_partner_to_the_learner_width_with_the_same_actions():
    # 2026-10-28 s7 3600 crash: the 706-input docking partner must read the 1114 and 1136 layouts through zero columns at the end
    actor = {'mlp.0.weight':torch.randn(8, gr.INPUTS_706), 'mlp.0.bias':torch.randn(8)}
    obs = torch.randn(3, gr.INPUTS_706)
    for width in (gr.INPUTS_1114, gr.INPUTS_1114+gr.PLAN_INPUTS):
        out = gr.pad_partner(actor, width);w = out['mlp.0.weight']
        assert w.shape == (8, width) and out['mlp.0.bias'] is actor['mlp.0.bias'] and actor['mlp.0.weight'].shape == (8, gr.INPUTS_706)
        assert torch.allclose(torch.cat((obs, torch.randn(3, width-gr.INPUTS_706)), 1)@w.T, obs@actor['mlp.0.weight'].T, atol=1e-5)
    plan = gr.pad_partner({'mlp.0.weight':torch.randn(8, gr.INPUTS_1114)}, gr.INPUTS_1114+gr.PLAN_INPUTS)['mlp.0.weight']
    assert plan.shape == (8, gr.INPUTS_1114+gr.PLAN_INPUTS) and not plan[:, gr.INPUTS_1114:].any()
    odd = {'mlp.0.weight':torch.randn(8, 300)}
    assert gr.pad_partner(odd, gr.INPUTS_1114) is odd and gr.pad_partner(actor, gr.INPUTS_706) is actor
