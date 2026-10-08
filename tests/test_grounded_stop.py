"""Contract v6: the stop zone follows the user's circle, a touchdown speed alone never fails, and the hold keeps low speed and tilt."""
import torch
from loadshift_q.docking import DOCKING_CONTRACT, STOP_RADIUS, BatchedDockingState, DockingState


def scalar(distance, **changes):
    s = dict(distance=distance, speed=0., linear_speed=0., previous_linear_speed=0., angular_speed=0., roll_deg=0., pitch_deg=0.,
             feet_supported=4, belly_force_n=0., belly_contact_position=None, body_contact=False, min_hfe_abs=.4, min_kfe_abs=.8,
             cargo_lost=False, goal=[0., 0., 0.], belly_bottom_position=[distance, 0., .3], belly_clearance_m=.3)
    s.update(foot_positions_w=[[.1, .1, .03], [-.1, .1, .03], [.1, -.1, .03], [-.1, -.1, .03]], foot_contacts=[True]*4, foot_speeds_mps=[0.]*4)
    s.update(changes)
    return s


def batch(distance, n=1, **changes):
    b = dict(distance=torch.full((n,), distance), speed=torch.zeros(n), linear_speed=torch.zeros(n), previous_linear_speed=torch.zeros(n),
             angular_speed=torch.zeros(n), tilt=torch.zeros(n), feet_supported=torch.full((n,), 4), belly_force_n=torch.zeros(n),
             body_contact=torch.zeros(n, dtype=torch.bool), min_hfe_abs=torch.full((n,), .4), min_kfe_abs=torch.full((n,), .8),
             cargo_lost=torch.zeros(n, dtype=torch.bool), goal=torch.zeros(n, 3), point=torch.full((n, 3), float('nan')),
             recent_point=torch.full((n, 3), float('nan')), recent=torch.zeros(n, dtype=torch.bool),
             belly_clearance_m=torch.full((n,), .3), belly_bottom_position=torch.tensor([[distance, 0., .3]]*n),
             foot_positions_w=torch.tensor([[[.1, .1, .03], [-.1, .1, .03], [.1, -.1, .03], [-.1, -.1, .03]]]*n),
             foot_contacts=torch.ones(n, 4, dtype=torch.bool), foot_speeds_mps=torch.zeros(n, 4))
    b.update(changes)
    return b


def test_contract_and_stop_zone_follow_the_users_circle():
    assert DOCKING_CONTRACT == "belly-near-ground-v7-measured-tilt" and abs(STOP_RADIUS-(.25-.127)) < .005


def test_a_still_stop_ten_centimetres_from_the_centre_starts_lowering():
    near, far = DockingState(), DockingState()
    for _ in range(26):near.update(scalar(.10), .02);far.update(scalar(.13), .02)
    assert near.phase == "lower" and far.phase == "approach"  # 0.075 m blocked the first one in v5
    b = BatchedDockingState(2, 'cpu');s = batch(.10, 2);s['distance'] = torch.tensor([.10, .13])
    for _ in range(26):b.update(s, .02, torch.ones(2, dtype=torch.bool))
    assert b.phase.tolist() == [2, 0]


def lowered(state, update, contact_speed):
    """Stop, fold, touch the pad at `contact_speed` with 7 cm/s horizontal drift, then hold still."""
    for _ in range(26):update(state, dict(distance=.10))
    for _ in range(5):update(state, dict(distance=.10, folded=True, linear_speed=.12))  # still descending: no hold before the touch
    update(state, dict(distance=.10, folded=True, touch=True, previous_linear_speed=contact_speed, speed=.071, linear_speed=.11))
    for _ in range(60):update(state, dict(distance=.10, folded=True, touch=True))
    return state


def scalar_update(state, k):
    s = scalar(k['distance'], speed=k.get('speed', 0.), linear_speed=k.get('linear_speed', 0.), previous_linear_speed=k.get('previous_linear_speed', 0.))
    if k.get('folded'):s.update(min_hfe_abs=1.2, min_kfe_abs=2.4, belly_clearance_m=.03, belly_bottom_position=[k['distance'], 0., .03])
    if k.get('touch'):s.update(belly_force_n=200., body_contact=True, belly_contact_position=[k['distance'], 0., 0.], belly_clearance_m=0.)
    state.update(s, .02)


def batch_update(state, k):
    s = batch(k['distance'], speed=torch.tensor([k.get('speed', 0.)]), linear_speed=torch.tensor([k.get('linear_speed', 0.)]),
              previous_linear_speed=torch.tensor([k.get('previous_linear_speed', 0.)]))
    if k.get('folded'):s.update(min_hfe_abs=torch.tensor([1.2]), min_kfe_abs=torch.tensor([2.4]), belly_clearance_m=torch.tensor([.03]),
                               belly_bottom_position=torch.tensor([[k['distance'], 0., .03]]))
    if k.get('touch'):s.update(belly_force_n=torch.tensor([200.]), body_contact=torch.tensor([True]), belly_clearance_m=torch.tensor([0.]),
                              point=torch.tensor([[k['distance'], 0., 0.]]), recent_point=torch.tensor([[k['distance'], 0., 0.]]), recent=torch.tensor([True]))
    state.update(s, .02, torch.ones(1, dtype=torch.bool))


def test_a_controlled_touchdown_faster_than_the_old_limit_holds_and_succeeds():
    single = lowered(DockingState(), scalar_update, .178)
    assert not single.failed and single.phase == "done" and abs(single.touchdown_speed-.178) < 1e-9  # recorded, not judged
    many = lowered(BatchedDockingState(1, 'cpu'), batch_update, .178)
    assert not bool(many.failed[0]) and int(many.phase[0]) == 4


def test_a_trunk_contact_while_walking_is_still_a_failure():
    walking = DockingState()
    walking.update(scalar(1.5, speed=.5, linear_speed=.5, belly_force_n=200., body_contact=True), .02)
    assert walking.failed
    b = BatchedDockingState(1, 'cpu')
    b.update(batch(1.5, speed=torch.tensor([.5]), body_contact=torch.tensor([True]), belly_force_n=torch.tensor([200.])), .02, torch.ones(1, dtype=torch.bool))
    assert bool(b.failed[0])

def test_a_still_crouch_tilted_eleven_degrees_holds_but_thirteen_does_not():
    def held(roll):
        state = DockingState()
        for _ in range(26):state.update(scalar(.05), .02)
        for _ in range(60):state.update(scalar(.05, roll_deg=roll, min_hfe_abs=1.2, min_kfe_abs=2.4, belly_clearance_m=.05,
                                               belly_bottom_position=[.05, 0., .05]), .02)
        return state.phase
    assert held(11.) == "done" and held(13.) != "done"  # v6 (10 deg) refused the 11 deg crouch seen in stage_4/model_1000 trial 4
