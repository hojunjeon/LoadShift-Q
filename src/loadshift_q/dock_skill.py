"""Docking skill (2026-10-14): leg forward kinematics of the ANYmal-C USD and the start states of the docking-skill training.

The joint frames are read from the Isaac Lab ANYmal-C anymal_c.usd (PhysicsRevoluteJoint localPos0/localRot0/localPos1/localRot1, axis X;
the fixed shank-to-foot joints) and match Newton forward kinematics to 4e-7 m on random poses (scripts/render_dock_pose.py renders them).
"""
import torch

FOOT_RADIUS = .03
LEGS = ("LF", "LH", "RF", "RH")
FRAMES = {
    'LF_HAA': {'p0': [0.2999, 0.104, 0.0], 'r0': [0.25881907, 0.96592581, 0.0, 0.0], 'p1': [0.0, 0.0, 0.0], 'r1': [1.0, 0.0, 0.0, 0.0]},
    'LH_HAA': {'p0': [-0.2999, 0.104, 0.0], 'r0': [-0.96592581, 0.25881907, -5e-08, 5e-08], 'p1': [0.0, 0.0, 0.0], 'r1': [-4e-08, 0.0, 1.0, 0.0]},
    'RF_HAA': {'p0': [0.2999, -0.104, 0.0], 'r0': [0.25881907, -0.96592581, 0.0, 0.0], 'p1': [0.0, 0.0, 0.0], 'r1': [1.0, 0.0, 0.0, 0.0]},
    'RH_HAA': {'p0': [-0.2999, -0.104, 0.0], 'r0': [0.96592581, 0.25881907, 3e-08, -3e-08], 'p1': [0.0, 0.0, 0.0], 'r1': [-4e-08, 0.0, 1.0, 0.0]},
    'LF_HFE': {'p0': [0.05989999, -0.07258159, -0.041905], 'r0': [0.18301272, -0.68301266, 0.68301266, 0.18301272], 'p1': [0.0, 0.0, 0.0], 'r1': [1.0, 0.0, 0.0, 0.0]},
    'LF_KFE': {'p0': [0.10029999, -1e-08, -0.28499994], 'r0': [0.99999994, 0.0, 0.0, 0.0], 'p1': [0.0, 0.0, 0.0], 'r1': [1.0, 0.0, 0.0, 0.0]},
    'LF_shank_fixed_LF_FOOT': {'p0': [0.01304999, -0.08795, -0.33796993], 'r0': [0.70710677, 0.0, 0.0, -0.70710677], 'p1': [0.0, 0.0, 0.0], 'r1': [1.0, 0.0, 0.0, 0.0]},
    'LH_HFE': {'p0': [0.05990001, 0.07258159, -0.041905], 'r0': [0.18301271, 0.68301272, 0.6830126, -0.18301274], 'p1': [0.0, 0.0, 0.0], 'r1': [1.0, 0.0, 0.0, 0.0]},
    'LH_KFE': {'p0': [0.10029999, -1e-08, -0.28499994], 'r0': [0.99999994, 0.0, 0.0, 0.0], 'p1': [0.0, 0.0, 0.0], 'r1': [1.0, 0.0, 0.0, 0.0]},
    'LH_shank_fixed_LH_FOOT': {'p0': [0.01305, 0.08795, -0.33796993], 'r0': [0.70710677, 0.0, 0.0, -0.70710677], 'p1': [0.0, 0.0, 0.0], 'r1': [1.0, 0.0, 0.0, 0.0]},
    'RF_HFE': {'p0': [0.05989999, 0.07258159, -0.041905], 'r0': [-0.68301266, 0.18301269, 0.18301269, 0.68301266], 'p1': [0.0, 0.0, 0.0], 'r1': [-4e-08, 0.0, 1.0, 0.0]},
    'RF_KFE': {'p0': [0.10029999, 1e-08, -0.28499994], 'r0': [-4e-08, 0.0, 0.99999994, 0.0], 'p1': [0.0, 0.0, 0.0], 'r1': [-4e-08, 0.0, 1.0, 0.0]},
    'RF_shank_fixed_RF_FOOT': {'p0': [0.01304999, 0.08795, -0.33796993], 'r0': [0.70710677, 0.0, 0.0, 0.70710677], 'p1': [0.0, 0.0, 0.0], 'r1': [1.0, 0.0, 0.0, 0.0]},
    'RH_HFE': {'p0': [0.05989999, -0.07258159, -0.041905], 'r0': [0.68301272, 0.18301268, -0.18301271, 0.6830126], 'p1': [0.0, 0.0, 0.0], 'r1': [-4e-08, 0.0, 1.0, 0.0]},
    'RH_KFE': {'p0': [0.10029999, 1e-08, -0.28499994], 'r0': [-4e-08, 0.0, 0.99999994, 0.0], 'p1': [0.0, 0.0, 0.0], 'r1': [-4e-08, 0.0, 1.0, 0.0]},
    'RH_shank_fixed_RH_FOOT': {'p0': [0.01305, -0.08795, -0.33796993], 'r0': [0.70710677, 0.0, 0.0, 0.70710677], 'p1': [0.0, 0.0, 0.0], 'r1': [1.0, 0.0, 0.0, 0.0]},
}


def _quat_matrix(q, like):
    w, x, y, z = q
    return torch.tensor([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]],
                        dtype=like.dtype, device=like.device)


def _rot_x(angle):
    c, s = angle.cos(), angle.sin();one, zero = torch.ones_like(angle), torch.zeros_like(angle)
    return torch.stack([torch.stack([one, zero, zero], -1), torch.stack([zero, c, -s], -1), torch.stack([zero, s, c], -1)], -2)


def foot_position(leg, haa_hfe_kfe):
    """Foot centre (N, 3) of one leg in the base frame for joint angles (N, 3) = HAA, HFE, KFE."""
    q = haa_hfe_kfe;n = q.shape[0]
    rot = torch.eye(3, dtype=q.dtype, device=q.device).expand(n, 3, 3);pos = torch.zeros(n, 3, dtype=q.dtype, device=q.device)
    vec = lambda v:torch.tensor(v, dtype=q.dtype, device=q.device)
    for k, joint in enumerate(("HAA", "HFE", "KFE")):
        f = FRAMES[f"{leg}_{joint}"]
        pos = pos+rot@vec(f["p0"])
        rot = rot@_quat_matrix(f["r0"], q)@_rot_x(q[:, k])@_quat_matrix(f["r1"], q).T
        pos = pos-rot@vec(f["p1"])
    return pos+rot@vec(FRAMES[f"{leg}_shank_fixed_{leg}_FOOT"]["p0"])


def leg_columns(joint_names):
    """Column indices (4 legs x HAA, HFE, KFE) of the articulation joint order."""
    index = {name:i for i, name in enumerate(joint_names)}
    return [[index[f"{leg}_{joint}"] for joint in ("HAA", "HFE", "KFE")] for leg in LEGS]


def stand_height(joint_pos, joint_names):
    """Base origin height (N,) above flat ground with the lowest foot sphere touching it, for level base orientation."""
    feet = torch.stack([foot_position(leg, joint_pos[:, cols]) for leg, cols in zip(LEGS, leg_columns(joint_names))], 1)
    return FOOT_RADIUS-feet[..., 2].amin(1)


def sample_starts(n, default, bank, fold_mask, reference, mix, generator=None):
    """Start joint angles (n, J), the reference start (n, J) and the seconds already elapsed on the docking reference (n,) for the
    docking-skill training. mix = (bank, reference, noise) shares:
    - bank: a real qualified stop of the locomotion policy (stop-states.pt), splayed braking stops included; reference time 0.
    - reference: a point of the stand-then-fold reference started from a bank stop, at a uniform time on it (reference state initialisation).
    - noise: the default stance plus N(0, 0.1 rad); reference time 0.
    `reference(start, default, fold_mask, elapsed)` is goal_reach.dock_reference; `default` (n, J); `bank` (B, J), or None for noise only."""
    device = default.device
    draw = torch.rand(n, device=device, generator=generator)
    pick = bank[torch.randint(len(bank), (n,), device=device, generator=generator)] if bank is not None and len(bank) else default.clone()
    use_bank = draw < mix[0] if bank is not None and len(bank) else torch.zeros(n, dtype=torch.bool, device=device)
    use_ref = (draw >= mix[0])&(draw < mix[0]+mix[1]) if bank is not None and len(bank) else torch.zeros(n, dtype=torch.bool, device=device)
    elapsed = torch.where(use_ref, torch.rand(n, device=device, generator=generator)*3., torch.zeros(n, device=device))
    start = torch.where((use_bank|use_ref)[:, None], pick, default)
    noise = default+.1*torch.randn(default.shape, device=device, generator=generator)
    joints = torch.where(use_bank[:, None], pick, torch.where(use_ref[:, None], reference(start, default, fold_mask, elapsed), noise))
    start = torch.where(use_ref[:, None]|use_bank[:, None], start, joints)
    return joints, start, elapsed
