"""Versioned, training-only bridge between arrived practice and full missions."""

STRATEGY = "phase-bridge-v1"
ZERO_FRACTION = .25
TRANSITION_FRACTION = .125
TRANSITION_DISTANCES = (.15, .3, .5)
KIND_NAMES = ("goal0m", "full-mission", "transition-practice")


def strategy_metadata(enabled):
    return dict(version=STRATEGY if enabled else "legacy-goal0m-v1",
                goal0m_fraction=ZERO_FRACTION,
                transition_fraction=TRANSITION_FRACTION if enabled else 0.,
                transition_distances=list(TRANSITION_DISTANCES) if enabled else [],
                full_mission_fraction=1-ZERO_FRACTION-(TRANSITION_FRACTION if enabled else 0.))


def sample_distances(env_ids, full_distance, *, evaluation=False, gui_env=None, enabled=False, zero_fraction=None, transition_distances=TRANSITION_DISTANCES):
    """full_distance: one full-mission distance, or one per world of env_ids (per-tile routes)."""
    import torch
    if torch.is_tensor(full_distance):full_distance=full_distance.to(device=env_ids.device,dtype=torch.float32).reshape(len(env_ids))
    distance=full_distance.clone() if torch.is_tensor(full_distance) else torch.full((len(env_ids),),float(full_distance),device=env_ids.device)
    kind=torch.ones(len(env_ids),dtype=torch.long,device=env_ids.device)
    index=torch.full_like(kind,-1)
    if not evaluation:
        draw=torch.rand(len(env_ids),device=env_ids.device)
        zero_share=ZERO_FRACTION if zero_fraction is None else zero_fraction
        zero=draw<zero_share
        distance[zero]=0.;kind[zero]=0
        if enabled:
            near=(draw>=zero_share)&(draw<zero_share+TRANSITION_FRACTION)
            selected=torch.randint(len(transition_distances),(len(env_ids),),device=env_ids.device)
            values=torch.tensor(transition_distances,dtype=distance.dtype,device=distance.device)
            distance[near]=values[selected[near]];kind[near]=2;index[near]=selected[near]
        if gui_env is not None:
            gui=env_ids==gui_env;distance[gui]=full_distance[gui] if torch.is_tensor(full_distance) else full_distance;kind[gui]=1;index[gui]=-1
    return distance,kind,index


def select_ground(env_ids,kind,index,full,zero,transition=None):
    import torch
    ground=torch.where(kind==0,zero[env_ids],full[env_ids])
    near=kind==2
    if transition is None:
        if bool(near.any()):raise ValueError("Transition practice requires its real terrain ground cache")
    else:
        ground=torch.where(near,transition[index.clamp_min(0),env_ids],ground)
    return ground


def transition_offsets(num_envs,seed,device,distances=TRANSITION_DISTANCES):
    """Per-world, per-kind directions fixed for one seeded map batch."""
    import math
    import torch
    generator=torch.Generator(device=device).manual_seed(int(seed)^0x5B71D6)
    angle=torch.rand((len(distances),num_envs),generator=generator,device=device)*(2*math.pi)-math.pi
    radius=torch.tensor(distances,dtype=angle.dtype,device=device)[:,None,None]
    return torch.stack((angle.cos(),angle.sin()),-1)*radius
