"""CPU-testable goal-reach-v1 contracts and policy transfer (2026-10-11)."""
import math
import json
from pathlib import Path
import torch
from loadshift_q.mission_speed import approach_deadline

TASK = CONTRACT = 'goal-reach-v1'
SCHEMA = 'delivery701-goal-v1'
LAYOUT = 'goal-reach-701-v1'
TERRAIN = 'mixed-natural-obstacles-v5'
INPUTS, PRIVILEGED = 701, 17
CRITERIA=json.loads(Path(__file__).with_name('criteria.json').read_text(encoding='utf-8'))['tasks'][CONTRACT]
RADIUS=CRITERIA['gating']['goal_radius_m']
ARRIVAL_SPEED=CRITERIA['gating']['horizontal_speed_mps_below']
TIME_MARGIN=CRITERIA['gating']['time_margin_s']
METRICS = ('geodesic_start_m', 'geodesic_end_m', 'path_length_over_straight', 'arrival_time_s',
           'steps_per_foot_per_s', 'one_or_no_contact_share', 'median_swing_apex_m')


def alpha(completed, evaluation=False, level=0):
    # The design scaffolds only the first stage; stage counts restart at promotion, so later stages would see alpha 1 again (2026-10-11 stage-1 500 review).
    return 0. if evaluation or level>0 else max(0., min(1., (1200-completed)/1000.))


def time_limit(level, distance):
    if torch.is_tensor(distance):return (8.+1.5*level)*(distance/2).clamp_min(1.)+TIME_MARGIN
    return approach_deadline(level, distance)+TIME_MARGIN


def scan_offsets(device='cpu', coarse=False):
    x = torch.arange(17, device=device)*(.25 if coarse else .1)+(-1. if coarse else -.8)
    y = torch.arange(13 if coarse else 11, device=device)*(.25 if coarse else .1)+(-1.5 if coarse else -.5)
    gy, gx = torch.meshgrid(y, x, indexing='ij')
    return torch.stack((gx.flatten(), gy.flatten()), -1)


def observations(official, fine, goal, remaining, coarse, history):
    terms = (official, fine, goal, remaining, coarse, history.flatten(1))
    if [t.shape[1] for t in terms] != [48, 187, 4, 1, 221, 240]:raise ValueError('goal-reach observation order/dimensions mismatch')
    return torch.cat(terms, -1)


def progress(previous, current, dt, arrived):
    return torch.nan_to_num((previous-current)/dt, nan=0., posinf=.6, neginf=-1.).clamp(-1., .6)*(~arrived)


def stall(speed, distance):
    return ((speed<.1)&(distance>.5)).float()


def arrival(distance, speed, elapsed, deadline):
    return (distance<=RADIUS)&(speed<ARRIVAL_SPEED)&(elapsed<=deadline)


def timeout(elapsed, deadline, arrived):
    return (elapsed>=deadline)&~arrived


def expand_rough(saved):
    """RSL-RL 2 rough to RSL-RL 5, with a fresh optimizer and unchanged std (2026-10-11)."""
    model = saved['model_state_dict']
    for kind in ('actor', 'critic'):
        if model[kind+'.0.weight'].shape != (512, 235) or model[kind+'.6.weight'].shape != (12 if kind=='actor' else 1, 128):
            raise ValueError('Expected official 235-input ANYmal C rough 512-256-128 policy')
    result = {'iter': 0, 'infos': None}
    for kind, width in (('actor', INPUTS), ('critic', INPUTS+PRIVILEGED)):
        state = {'mlp.'+k.removeprefix(kind+'.'):v.clone() for k, v in model.items() if k.startswith(kind+'.')}
        w = state['mlp.0.weight'];state['mlp.0.weight'] = torch.cat((w, w.new_zeros(w.shape[0], width-w.shape[1])), 1)
        if kind=='actor':state['distribution.std_param'] = model['std'].clone()
        result[kind+'_state_dict'] = state
    return result


def critic_warmup(algorithm, completed, new_stage=True):
    """Freeze every actor parameter, including std; Adam leaves parameters with no gradient unchanged (2026-10-11)."""
    warm = new_stage and completed<100
    for parameter in algorithm.actor.parameters():
        parameter.requires_grad_(not warm)
        if warm:parameter.grad = None
    return warm


def docking_targets(start, default, fold_ids, elapsed):
    target = default.clone();target[:, fold_ids] *= 3.6
    fraction = (elapsed/1.5).clamp(0., 1.)[:, None]
    return start+(target-start)*fraction


def task_of(infos):
    task = infos.get('task', TASK if infos.get('schema')==SCHEMA else 'delivery')
    if task not in ('delivery', TASK):raise ValueError('Unknown saved task: '+str(task))
    if (task==TASK)!=(infos.get('schema')==SCHEMA):raise ValueError('Checkpoint task/schema mismatch')
    return task


def resolve_task(requested, infos=None):
    saved = task_of(infos) if infos is not None else None
    if requested and saved and requested!=saved:raise ValueError(f'Cannot mix tasks: saved {saved}, requested {requested}')
    return saved or requested or 'delivery'


def numeric_success(trial, rows=()):
    """Arrival is gating; post-arrival scripted docking is diagnostic (2026-10-11)."""
    records = list(rows) or [trial]
    unsafe = trial.get('fall') or trial.get('cargo_loss') or (trial.get('max_tilt_deg') or 0.)>45 or any(r.get('unsafe_body_contact') or r.get('cargo_lost') for r in records)
    reached = any(r.get('arrived') and isinstance(r.get('arrival_time_s'), (int, float)) and
                  isinstance(r.get('time_limit_s'), (int, float)) and math.isfinite(r['arrival_time_s']) and
                  math.isfinite(r['time_limit_s']) and 0<=r['arrival_time_s']<=r['time_limit_s'] and
                  (not rows or (isinstance(r.get('distance'),(int,float)) and 0<=r['distance']<=RADIUS and
                                isinstance(r.get('speed'),(int,float)) and 0<=r['speed']<ARRIVAL_SPEED and
                                isinstance(r.get('time_s'),(int,float)) and
                                math.isclose(r.get('time_s',math.inf),r['arrival_time_s'],rel_tol=1e-6,abs_tol=1e-5))) for r in records)
    return bool(reached and not unsafe)
