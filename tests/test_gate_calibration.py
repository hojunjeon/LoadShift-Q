import json

import pytest

import loadshift_q.docking as docking
import loadshift_q.gate_calibration as calibration
import loadshift_q.lenient_gate as lenient
from loadshift_q.gate_calibration import VisualVerdictRequired, apply_change, calibrate, stop_analysis

V4 = ("distance_in_brake_radius", "horizontal_speed", "tilt", "three_feet_contact", "body_3d_speed", "angular_speed")


def row(t, distance, phase, **extra):
    folded = phase in ("lower", "hold", "done")
    base = dict(time_s=round(t, 2), distance=distance, speed=0., linear_speed=0., previous_linear_speed=0., angular_speed=0., roll_deg=0.,
        pitch_deg=0., feet_supported=4, goal=[0., 0., 0.], min_hfe_abs=1. if folded else .4, min_kfe_abs=2. if folded else .8,
        belly_force_n=0., body_contact=False, cargo_lost=False, belly_clearance_m=.07 if folded else .4,
        belly_bottom_position=[0., 0., .07 if folded else .4], dock_phase=phase, mission_distance=6.)
    base.update(extra)
    return base


def mission(stop_motion=None):
    """Walk 6 m in 6 s, stop .6 s at the goal, then lower and hold 1.2 s. stop_motion adds 3D motion during the stop."""
    rows = [row(.02*(i+1), 6.-.02*(i+1), "approach", speed=1.) for i in range(299)]
    for i in range(30):
        rows.append(row(6.+.02*i, .03, "brake" if i < 25 else "lower", **(stop_motion(i) if stop_motion else {})))
    for i in range(70):
        rows.append(row(6.6+.02*i, .03, "hold" if i < 50 else "done"))
    return rows


def sweep(tmp_path, missions):
    trials = []
    for i, rows in enumerate(missions):
        path = tmp_path/f"t{i}.json"; path.write_text(json.dumps(rows))
        trials.append(dict(timeseries=path.name, scenario=dict(level=1), mission_distance=6., success=True, round=i//2))
    return dict(trials=trials, evaluation_sha256="e", checkpoint_sha256="c")


def gate(monkeypatch, clauses):
    for module in (docking, calibration, lenient):monkeypatch.setattr(module, "GATING_STOP_CLAUSES", clauses)


def visual(*verdicts):
    return {"reviewer": "test", "trials": [dict(trial=i, verdict=v, observation="seen", defect="seen" if v == "fail" else "")
        for i, v in enumerate(verdicts)]}


def jitter(i):
    # Vertical bobbing and a turn during the stop: invisible to the horizontal stop, fatal to the 3D clauses.
    return {"linear_speed": .08, "angular_speed": .3} if i % 6 == 3 else {}


def test_stop_analysis_names_clauses_that_block_jointly():
    a = stop_analysis(mission(jitter), V4)
    assert not a["qualified"] and a["blocking_sets"] == [["body_3d_speed", "angular_speed"]]
    assert stop_analysis(mission(jitter))["qualified"]


def test_agreement_promotes_and_both_failing_allows_training(tmp_path):
    report = sweep(tmp_path, [mission(), mission()])
    assert calibrate(report, visual("pass", "pass"), tmp_path)["required_action"] == "promote"
    broken = sweep(tmp_path, [mission(), mission()[:200]])
    result = calibrate(broken, visual("pass", "fail"), tmp_path)
    assert result["required_action"] == "train" and result["training_change_allowed"]


def test_video_pass_numeric_fail_demotes_the_agent_clause_not_the_policy(tmp_path, monkeypatch):
    gate(monkeypatch, V4)
    result = calibrate(sweep(tmp_path, [mission(jitter), mission()]), visual("pass", "pass"), tmp_path)
    trial = result["trials"][0]
    assert trial["case"] == "video_pass_numeric_fail" and trial["action"] == "demote"
    assert trial["clauses"] == ["body_3d_speed", "angular_speed"]
    assert result["required_action"] == "criterion_change" and not result["training_change_allowed"]


def test_numeric_pass_video_fail_tightens_with_a_clause_that_spares_accepted_trials(tmp_path):
    rejected = mission(jitter)
    result = calibrate(sweep(tmp_path, [rejected, mission()]), visual("fail", "pass"), tmp_path)
    trial = result["trials"][0]
    assert trial["action"] == "tighten" and "body_3d_speed" in trial["candidates"]
    assert result["required_action"] == "criterion_change" and not result["training_change_allowed"]


def test_missing_or_pending_visual_verdict_is_refused(tmp_path):
    report = sweep(tmp_path, [mission(), mission()])
    with pytest.raises(VisualVerdictRequired):calibrate(report, {"reviewer": "x", "trials": []}, tmp_path)
    with pytest.raises(VisualVerdictRequired):calibrate(report, visual("pass", "pending"), tmp_path)
    with pytest.raises(VisualVerdictRequired):
        calibrate(report, {"reviewer": "x", "trials": [dict(trial=0, verdict="pass", observation="ok"), dict(trial=1, verdict="fail", observation="x")]}, tmp_path)


def test_agent_cannot_make_a_clause_gating_without_video_trials(tmp_path):
    path = tmp_path/"criteria.json"; path.write_text(docking.CRITERIA_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError):apply_change("body_3d_speed", "gating", "agent", "document wording", path=path)
    data = apply_change("body_3d_speed", "gating", "agent", "calibration.json", ["stage_2/model_9000 trial 1"], path=path)
    assert data["stop_clauses"]["body_3d_speed"]["status"] == "gating" and data["contract"] != docking.DOCKING_CONTRACT
    raw = json.loads(path.read_text(encoding="utf-8")); raw["stop_clauses"]["angular_speed"]["status"] = "gating"
    raw["stop_clauses"]["angular_speed"]["history"].append({"to": "gating", "by": "agent", "evidence": "edited by hand"})
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):docking.load_criteria(path)


def test_registry_gating_clauses_are_the_control_trigger():
    assert set(docking.GATING_STOP_CLAUSES) <= set(docking.STOP_CLAUSES)
    sample = dict(distance=.03, speed=0., tilt=0., feet_supported=3, linear_speed=.3, angular_speed=.5)
    assert docking.stop_trigger(sample) == all(docking.STOP_CLAUSES[c](sample) for c in docking.GATING_STOP_CLAUSES)
