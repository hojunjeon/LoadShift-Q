"""Left-right mirror of the goal-reach observations and actions, for the PPO mirror loss (2026-10-26, stage-7 2200 review).

Every formal mission of 1800 and 2200 bent right of the goal bearing (motion bias 0.77-0.84 rad), also on flat stage-1 tiles, and the routes
and ground are left-right balanced (centre left of the route 50.9 %, stage-1 cross slope +-0.007 m): the policy itself is handed. The
mirror loss of rsl_rl (extensions.symmetry) asks the actor's mean action on a mirrored observation to equal the mirror of its mean action.

Mirror = reflect the world in the body's x-z plane (y -> -y). In the body frame: vectors flip y, angular velocities flip x and z, a yaw
command flips; left and right legs swap and the hip abduction (HAA) angle flips sign (ANYmal C defaults are left-right symmetric with HAA
0); scan points swap with the point at -y; the 4 foot contacts swap. Each observation column i becomes sign[i] * x[perm[i]].
"""
import numpy as np
import torch

VERSION = 'mirror-v1'


def scan_permutation(offsets):
    """Index of the point at (x, -y) for every scan point (offsets [N, 2])."""
    offsets = np.asarray(offsets, float);perm = np.empty(len(offsets), int)
    for i, (x, y) in enumerate(offsets):
        d = np.abs(offsets[:, 0]-x)+np.abs(offsets[:, 1]+y);j = int(d.argmin())
        if d[j] > 1e-6:raise ValueError(f'scan point {i} ({x}, {y}) has no mirror')
        perm[i] = j
    return perm


def side_swap(names):
    """Index of the mirror partner of every name (LF<->RF, LH<->RH by the first letter)."""
    swap = {'L': 'R', 'R': 'L'};names = list(names)
    return np.array([names.index(swap[n[0]]+n[1:]) for n in names])


def _vector(signs):
    return np.arange(len(signs)), np.asarray(signs, float)


def _joints(names):
    return side_swap(names), np.array([-1. if n.endswith('HAA') else 1. for n in names])


def build(joint_names, foot_names, fine_offsets, coarse_offsets, near_inputs=5, privileged_head=17, observed_joint_names=None):
    """(perm, sign) of the onboard policy layout (goal-reach-1114-onboard-v1) and of the privileged group (17 + ground-truth scans).

    joint_names: the action order (actions, last actions, the proprioceptive history); observed_joint_names: the order of the joint_pos and
    joint_vel observations (default the action order); foot_names: the order of the 4 foot contacts."""
    jp, js = _joints(joint_names);op, os_ = _joints(observed_joint_names if observed_joint_names is not None else joint_names)
    fine, coarse = scan_permutation(fine_offsets), scan_permutation(coarse_offsets)
    proprio = [_vector([-1, 1, -1]), _vector([1, -1, 1]), (jp, js), (jp, js)]  # ang vel, gravity, joint pos, joint vel (history step)
    policy = [_vector([1, -1, 1]), _vector([-1, 1, -1]), _vector([1, -1, 1]), _vector([1, -1, -1]),  # lin vel, ang vel, gravity, command
              (op, os_), (op, os_), (jp, js),  # joint pos, joint vel (observed order), last actions (action order)
              (fine, np.ones(len(fine))), _vector([1, -1, 1, 1]), _vector([1]), (coarse, np.ones(len(coarse)))]
    policy += proprio*8  # history: 8 steps of (ang vel, gravity, joint pos, joint vel)
    policy += [_vector([1, -1, 1, 1, 1][:near_inputs]), (fine, np.ones(len(fine))), (coarse, np.ones(len(coarse)))]  # near goal, known flags
    fp = side_swap(foot_names)
    privileged = [_vector([1, -1, 1]), _vector([1, -1, 1]), _vector([1]), _vector([1]), _vector([1, -1, 1]),  # cargo pos, vel, mass, friction, com
                  (fp, np.ones(4)), _vector([1]), _vector([1]), (fine, np.ones(len(fine))), (coarse, np.ones(len(coarse)))]  # contacts, stage, alpha, truth
    def join(parts):
        perm, sign, base = [], [], 0
        for p, s in parts:perm.append(np.asarray(p)+base);sign.append(np.asarray(s, float));base += len(p)
        return np.concatenate(perm), np.concatenate(sign)
    pp, ps = join(policy);qp, qs = join(privileged)
    if privileged_head != 17:raise ValueError('privileged layout changed')
    return dict(policy=(pp, ps), privileged=(qp, qs), actions=(jp, js))


class Mirror:
    """rsl_rl data_augmentation_func: (env, obs, actions) -> (obs + mirrored obs, actions + mirrored actions), each None if given None."""

    def __init__(self, maps, device):
        self.maps = {k: (torch.as_tensor(p, device=device), torch.as_tensor(s, device=device, dtype=torch.float32)) for k, (p, s) in maps.items()}

    def apply(self, key, x):
        perm, sign = self.maps[key]
        if x.shape[-1] != len(perm):raise ValueError(f'{key}: {x.shape[-1]} columns, mirror expects {len(perm)}')
        return x[..., perm]*sign

    def __call__(self, env=None, obs=None, actions=None):
        mirrored_obs = None
        if obs is not None:
            twin = obs.clone()
            for key in ('policy', 'privileged'):
                if key in twin.keys():twin[key] = self.apply(key, obs[key])
            mirrored_obs = torch.cat((obs, twin), 0)
        mirrored_actions = None if actions is None else torch.cat((actions, self.apply('actions', actions)), 0)
        return mirrored_obs, mirrored_actions


def sampled_compute_loss(sample):
    """A memory-light rsl_rl Symmetry.compute_loss (2026-10-26): the stock one mirrors the whole mini-batch, critic inputs included, and runs
    the actor on twice the batch (+1.6 GB, GPU 7.9 of 8.2 GB at 5120 worlds). This one takes the first `sample` rows, mirrors only the
    actor's observations and compares the actor's mean action there with the mirror of its mean action on the originals."""
    from tensordict import TensorDict

    def compute_loss(self, actor, batch, original_batch_size):
        policy = batch.observations['policy'][:min(sample, original_batch_size)].detach()
        mirror = self.data_augmentation_func
        wrap = lambda x:TensorDict({'policy': x}, batch_size=[len(x)])
        target = mirror.apply('actions', actor(wrap(policy))).detach()
        loss = torch.nn.functional.mse_loss(actor(wrap(mirror.apply('policy', policy))), target)
        return loss if self.use_mirror_loss else loss.detach()
    return compute_loss
