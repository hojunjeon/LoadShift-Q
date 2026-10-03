"""A fall must never be cheaper than walking on: a failure during the approach also pays the approach time left to the horizon."""
from types import SimpleNamespace as NS

import pytest
import torch
from loadshift_q.isaac.delivery import DeliveryCfg


def test_a_fall_pays_the_approach_time_it_would_still_have_paid():
    cfg = DeliveryCfg();term = cfg.rewards.failure_time;dt = .02;horizon = 2150  # stage 2, 7.3 m: 43 s
    env = NS(max_episode_length=horizon, episode_length_buf=torch.tensor([135, 135, 135, horizon]), dock=NS(phase=torch.tensor([0, 2, 0, 0])),
        rough_waiting=torch.tensor([False, False, True, False]), cfg=NS(cargo_enabled=False),
        termination_manager=NS(get_term=lambda name:torch.tensor([True, True, True, True])))
    cost = term.weight*term.func(env, **term.params)*dt
    assert cost[0].item() == pytest.approx(-8.*(horizon-135)*dt)  # fell approaching at 2.7 s: the remaining 40.3 s at 8/s
    assert cost[1:].tolist() == [0., 0., 0.]  # already lowering, already waiting for the rebuild, no time left
    per_step = cfg.rewards.approach_time.weight*dt
    early_fall = cfg.rewards.delivery_failure.weight+cost[0].item()+per_step*135
    walk_to_timeout = per_step*horizon
    assert early_fall < walk_to_timeout  # was -221.6 against -344: falling had been the cheaper way out of a hard start


def test_only_a_failure_is_charged():
    cfg = DeliveryCfg();term = cfg.rewards.failure_time
    env = NS(max_episode_length=100, episode_length_buf=torch.tensor([10, 10]), dock=NS(phase=torch.tensor([0, 0])),
        rough_waiting=torch.tensor([False, False]), cfg=NS(cargo_enabled=False),
        termination_manager=NS(get_term=lambda name:torch.tensor([False, True])))
    assert term.func(env, **term.params).tolist() == [0., 90.]
