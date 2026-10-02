"""User-authorized lenient promotion: widened magnitudes only, the production docking machine at tolerance 1, safety never relaxed."""
from loadshift_q.docking import DockingState
from loadshift_q.lenient_gate import replay, reproduces

GOAL = [0., 0., .02]


def mission(walk_s=6., roll=4., clearance=.05, fall_at=None, cargo_lost_at=None):
    """A recorded 2 m mission: walk, a supported stop, a 1 s fold down, then a still near-ground hold."""
    series = []
    for i in range(1, 1201):
        t = round(i*.02, 2)
        if t < walk_s:
            d, speed, linear, h, hfe, kfe, tilt = 2.-1.94*t/walk_s, .3, .3, .45, .2, .5, 2.
        else:
            down = min(max((t-walk_s-.6)/1., 0.), 1.)
            d, speed, linear = .06, 0., .1 if 0. < down < 1. else 0.
            h, hfe, kfe, tilt = .45+(clearance-.45)*down, .2+1.*down, .5+1.8*down, 2.+(roll-2.)*down
        if fall_at is not None and t >= fall_at:tilt = 60.
        series.append({"time_s": t, "mission_distance": 2., "distance": d, "speed": speed, "linear_speed": linear, "angular_speed": 0.,
            "roll_deg": tilt, "pitch_deg": 0., "feet_supported": 4., "belly_force_n": 0., "belly_contact_position": None,
            "contact_point_goal_distance_m": None, "goal": GOAL, "min_hfe_abs": hfe, "min_kfe_abs": kfe, "belly_clearance_m": h,
            "belly_bottom_position": [d, 0., h], "body_contact": False, "dock_allowed": False,
            "cargo_lost": cargo_lost_at is not None and t >= cargo_lost_at})
    return series


def production_phases(series):
    """The production machine as the env steps it: exactly one 20 ms control step per sample."""
    state, phases = DockingState(), []
    for s in series:
        state.update(dict(s, previous_linear_speed=0.), .02);phases.append(state.phase)
    return phases


def test_tolerance_one_is_the_production_docking_machine():
    for series in (mission(), mission(roll=11.), mission(clearance=.115), mission(walk_s=9.5)):
        strict = replay(series, 8., 1.)
        phases = production_phases(series)
        first = lambda name:next((s["time_s"] for s, p in zip(series, phases) if p == name), None)
        lower = next((s["time_s"] for s, p in zip(series, phases) if p in ("lower", "hold", "done")), None)
        assert strict["approach_time_s"] == lower
        assert strict["done_at_s"] == first("done")


def test_near_misses_pass_only_when_widened():
    late_and_tilted = mission(walk_s=8.6, roll=11.5, clearance=.11)
    strict, widened = replay(late_and_tilted, 8., 1.), replay(late_and_tilted, 8.)
    assert not strict["passed"] and widened["passed"]
    assert widened["approach_time_s"] <= widened["approach_limit_s"] == 10.
    assert reproduces({"approach_time_s": strict["approach_time_s"], "docking_verified": False}, strict)


def test_a_clean_mission_passes_both():
    clean = mission()
    assert replay(clean, 8., 1.)["passed"] and replay(clean, 8.)["passed"]


def test_far_misses_and_safety_failures_never_pass():
    assert not replay(mission(walk_s=9.8), 8.)["passed"]          # supported stop after 10 s
    assert not replay(mission(roll=13.), 8.)["passed"]            # posture beyond 12.5 deg
    assert not replay(mission(clearance=.13), 8.)["passed"]       # belly beyond 12.5 cm
    fallen = replay(mission(fall_at=15.), 8.)
    assert not fallen["passed"] and fallen["failure"]["kind"] == "fall"
    lost = replay(mission(cargo_lost_at=20.), 8.)
    assert not lost["passed"] and lost["failure"]["kind"] == "cargo_lost"


def test_float_accumulated_times_still_count_a_full_hold():
    """The arrival snapshot records its time in float32 (11.239999771 for 11.24): a mission that ends on the step its hold reaches
    exactly 1 s must still count as held (stage 2, 1500 trial 1, native success)."""
    series = mission()
    series = series[:production_phases(series).index("done")+1]
    series[-1]["time_s"] -= 2.3e-7  # float32 rounding of the final timestamp
    strict = replay(series, 8., 1.)
    assert strict["done_at_s"] is not None and strict["passed"]
