"""Left-right mirror of the onboard goal-reach layout (2026-10-26)."""
import numpy as np
import torch
from tensordict import TensorDict
from loadshift_q import goal_reach as task, mirror

JOINTS = ['LF_HAA', 'LH_HAA', 'RF_HAA', 'RH_HAA', 'LF_HFE', 'LH_HFE', 'RF_HFE', 'RH_HFE', 'LF_KFE', 'LH_KFE', 'RF_KFE', 'RH_KFE']
FEET = ['LF_FOOT', 'LH_FOOT', 'RF_FOOT', 'RH_FOOT']


def maps():
    return mirror.build(JOINTS, FEET, task.scan_offsets('cpu').numpy(), task.scan_offsets('cpu', True).numpy())


def test_sizes_match_the_onboard_layout_and_mirroring_twice_is_identity():
    m = maps()
    assert len(m['policy'][0]) == task.INPUTS_706+task.ONBOARD_INPUTS and len(m['privileged'][0]) == task.PRIVILEGED_706+task.ONBOARD_INPUTS
    for perm, sign in m.values():
        assert sorted(perm) == list(range(len(perm))) and (perm[perm] == np.arange(len(perm))).all() and (sign*sign[perm] == 1).all()


def test_scan_points_swap_with_their_mirror_and_legs_swap_sides():
    for coarse in (False, True):
        o = task.scan_offsets('cpu', coarse).numpy();p = mirror.scan_permutation(o)
        assert np.allclose(o[p, 0], o[:, 0]) and np.allclose(o[p, 1], -o[:, 1])
    jp, js = maps()['actions']
    assert [JOINTS[i] for i in jp[:4]] == ['RF_HAA', 'RH_HAA', 'LF_HAA', 'LH_HAA'] and list(js[:4]) == [-1]*4 and (js[4:] == 1).all()


def test_known_columns_mirror_a_goal_on_the_left_to_the_right():
    pp, ps = maps()['policy'];x = torch.zeros(1, len(pp))
    x[0, 236] = .5;x[0, 702] = .7;x[0, 10] = .3;x[0, 4] = .2  # goal y, near-goal y, command y, angular velocity y
    y = mirror.Mirror(maps(), 'cpu').apply('policy', x)
    assert y[0, 236] == -.5 and y[0, 702] == -.7 and y[0, 10] == -.3 and y[0, 4] == .2


def test_augmentation_returns_original_then_mirrored():
    m = mirror.Mirror(maps(), 'cpu');pp, _ = maps()['policy'];qp, _ = maps()['privileged']
    obs = TensorDict({'policy': torch.randn(3, len(pp)), 'privileged': torch.randn(3, len(qp))}, batch_size=[3])
    aug, act = m(obs=obs, actions=torch.randn(3, 12))
    assert aug.batch_size[0] == 6 and act.shape == (6, 12) and torch.equal(aug['policy'][:3], obs['policy'])
    assert torch.allclose(m.apply('policy', aug['policy'][3:]), obs['policy']) and m(obs=None, actions=None) == (None, None)


def test_observed_joints_and_actions_may_use_different_orders():
    # 2026-10-26: the action order [0, 3, 6, 9, 1, ...] differs from the articulation order of the joint observations
    legs = [f'{leg}_{j}' for leg in ('LF', 'LH', 'RF', 'RH') for j in ('HAA', 'HFE', 'KFE')]  # leg-major observation order
    m = mirror.build(JOINTS, FEET, task.scan_offsets('cpu').numpy(), task.scan_offsets('cpu', True).numpy(), observed_joint_names=legs)
    pp, ps = m['policy']
    obs = [legs[i] for i in pp[12:24]-12];act = [JOINTS[i] for i in pp[36:48]-36];hist = [JOINTS[i] for i in pp[467:479]-467]
    swap = lambda n:{'L': 'R', 'R': 'L'}[n[0]]+n[1:]
    assert obs == [swap(n) for n in legs] and act == [swap(n) for n in JOINTS] and hist == [swap(n) for n in JOINTS]
    assert (ps[12:24] == [-1. if n.endswith('HAA') else 1. for n in legs]).all() and (pp[pp] == np.arange(len(pp))).all()


def test_sampled_mirror_loss_is_zero_for_a_symmetric_actor_and_positive_otherwise():
    from types import SimpleNamespace as NS
    m = mirror.Mirror(maps(), 'cpu');pp, _ = maps()['policy']
    loss = mirror.sampled_compute_loss(4)
    batch = NS(observations=TensorDict({'policy': torch.randn(10, len(pp))}, batch_size=[10]))
    owner = NS(data_augmentation_func=m, use_mirror_loss=True)
    symmetric = lambda td:torch.zeros(len(td['policy']), 12)  # zero actions are their own mirror
    handed = lambda td:td['policy'][:, :12]+1.  # depends on unmirrored columns: not symmetric
    assert loss(owner, symmetric, batch, 10).item() == 0. and loss(owner, handed, batch, 10).item() > 0.
