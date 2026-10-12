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



def corner_report(folder, distances=(5.44, 6.3), short_start=None):
    """A stage-1 500n corner sweep on disk: each mission walks its own sampled 5..8 m and records its float32 deadline.
    short_start=(trial, metres) starts that recorded robot that much closer than its mission claims."""
    import hashlib
    import json

    import numpy as np
    import torch
    from loadshift_q.docking import DOCKING_CONTRACT
    from loadshift_q.mission_speed import approach_deadline
    from loadshift_q.training_gate import FULL_SWEEP, SCHEMA
    folder.mkdir(parents=True, exist_ok=True)
    sha = lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    checkpoint = folder/"model_400.pt"  # a 200n boundary since 2026-10-12
    torch.save({"infos": {"schema": SCHEMA, "completed_updates": 400, "level": 0}}, checkpoint)
    trials = []
    for index, distance in enumerate(distances):
        series = mission()
        for s in series:
            s["mission_distance"] = float(np.float32(distance))
            if s["distance"] > .06:s["distance"] *= distance/2.
        if short_start and short_start[0] == index:series[0]["distance"] -= short_start[1]
        phases = production_phases(series)
        trial = folder/f"trial-{index}";trial.mkdir()
        (trial/"video.mp4").write_bytes(b"video %d" % index)
        (trial/"timeseries.json").write_text(json.dumps(series), encoding="utf-8")
        trials.append({"round": index, "seed": 100+index, "scenario": {"level": 0, "seed": 100+index, "mission_contract": "corner-5to8-v1"},
            "mission_distance": float(np.float32(distance)), "approach_deadline_s": float(np.float32(approach_deadline(0, distance))),
            "approach_time_s": next(s["time_s"] for s, p in zip(series, phases) if p in ("lower", "hold", "done")),
            "docking_verified": "done" in phases, "docking_required": True, "docking_contract": DOCKING_CONTRACT, "success": "done" in phases,
            "recording": {"complete": True}, "video": f"trial-{index}/video.mp4", "video_sha256": sha(trial/"video.mp4"),
            "timeseries": f"trial-{index}/timeseries.json", "timeseries_sha256": sha(trial/"timeseries.json")})
    report = {"schema": SCHEMA, "evidence_scope": FULL_SWEEP, "gate_scope": FULL_SWEEP, "freeze_sha256": "f"*64, "completed_updates": 400,
        "level": 0, "mission_distance": 8., "mission_contract": "corner-5to8-v1", "checkpoint": str(checkpoint), "checkpoint_name": checkpoint.name,
        "checkpoint_sha256": sha(checkpoint), "trials": trials}
    report["evaluation_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()
    review = {"verdict": "pass", "reviewer": "test", "evidence": "every frame", "checkpoint_sha256": report["checkpoint_sha256"],
        "evaluation_sha256": report["evaluation_sha256"], "leniency": {"authorized_by": "user", "tolerance": 1.25}}
    return report, review


STRICT_FAILED = {"evidence_verified": True, "checkpoint_intact": True, "passed": False}


def test_corner_missions_use_their_own_distance_and_deadline(tmp_path):
    """Corner sweeps (5..8 m): each mission's deadline scales with its own distance and is recorded in float32
    (21.757099 s for 5.44 m at stage 1)."""
    from loadshift_q.lenient_gate import lenient_gate
    gate = lenient_gate(*corner_report(tmp_path), tmp_path, STRICT_FAILED)
    assert gate["passed"], gate["problems"] or [t["problems"] for t in gate["trials"]]
    assert [round(t["lenient"]["approach_limit_s"], 3) for t in gate["trials"]] == [round(8.*5.44/2*1.25, 3), round(8.*6.3/2*1.25, 3)]


def test_a_mission_outside_the_contract_or_started_short_is_never_widened(tmp_path):
    from loadshift_q.lenient_gate import lenient_gate
    for name, kwargs, trial, problem in (("below-5m", {"distances": (4.2, 6.3)}, 0, "not a full contract mission"),
            ("started-short", {"short_start": (1, 2.)}, 1, "not the full mission")):
        report, review = corner_report(tmp_path/name, **kwargs)
        gate = lenient_gate(report, review, tmp_path/name, STRICT_FAILED)
        assert not gate["passed"] and problem in gate["trials"][trial]["problems"], gate["trials"][trial]["problems"]


def test_float32_timestamps_throughout_a_hold_still_count_it_in_whole_steps():
    """Recorded times are float32 everywhere (26.239998 for 26.24): summing their differences left a native 1 s hold at
    0.999999 s (stage 2, 3000 trial 1). The replay counts control steps, as the env does."""
    import numpy as np
    for start in (0., 13.37, 25.0):
        series = mission()
        series = series[:production_phases(series).index("done")+1]
        for s in series:s["time_s"] = float(np.float32(s["time_s"]+start))
        series[0]["time_s"] = float(np.float32(start+.02))
        strict = replay([dict(s, time_s=s["time_s"]-start) for s in series] if start == 0. else series, 8.+start, 1.)
        assert strict["done_at_s"] is not None and strict["passed"], (start, strict["longest_hold_s"])
