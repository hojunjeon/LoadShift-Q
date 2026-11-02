import json

import loadshift_q.promotion_rule as rule
from loadshift_q.promotion_rule import evaluate, training_rates

V5 = "belly-near-ground-v5-video-calibrated-stop"
from loadshift_q.mixed_terrain import CONTRACT as TERRAIN


def record(stage, kind, arrived, contract=V5, tilt=0., cargo=False, terrain=TERRAIN):
    return dict(terrain_parameters=dict(stage=stage), training_sample_kind=kind, arrived=arrived, roll_deg=tilt, pitch_deg=0.,
                cargo_lost=cargo, docking_contract=contract, terrain_contract=terrain)


def lineage(tmp_path, windows, source=None, name="run-b", level=None, start=None):
    run = tmp_path/name; (run/"training-windows").mkdir(parents=True)
    for (first, end), rows in windows.items():
        (run/"training-windows"/f"episodes-{first}-{end}.json").write_text(json.dumps(rows))
    (run/"manifest.json").write_text(json.dumps({"source_run": str(source) if source else None, **({"level": level} if level is not None else {}),
                                                 **({"start_completed": start} if start is not None else {})}))
    return run


def stamped(stage, policy, arrived):
    return {**record(stage, "full-mission", arrived), "policy_completed_updates": policy}


def test_the_tail_is_selected_by_policy_count_not_by_a_share_of_rows(tmp_path, monkeypatch):
    # P0-B (2026-10-11): early policies end many short failed episodes, later ones fewer. A row share cuts at the wrong policy.
    monkeypatch.setattr(rule, "CACHE", tmp_path/"cache")
    rows = [stamped(2, p, False) for p in range(250) for _ in range(9)]+[stamped(2, p, True) for p in range(250, 500)]
    rates = training_rates(lineage(tmp_path, {(0, 500): rows}), 500, 2, {V5})
    assert rates[2]["episodes"] == 250 and rates[2]["success_rate"] == 1. and "approximate_rows" not in rates
    unstamped = lineage(tmp_path, {(0, 500): [{k: v for k, v in r.items() if k != "policy_completed_updates"} for r in rows]}, name="old-format")
    old = training_rates(unstamped, 500, 2, {V5})
    assert old[2]["episodes"] == old["approximate_rows"] == 1250 and old[2]["success"] == 250  # the old cut, now flagged as approximate


def test_a_restart_from_an_earlier_checkpoint_drops_the_discarded_policies(tmp_path, monkeypatch):
    monkeypatch.setattr(rule, "CACHE", tmp_path/"cache")
    old = lineage(tmp_path, {(250, 480): [stamped(2, p, False) for p in range(250, 480)]}, name="old")
    new = lineage(tmp_path, {(450, 500): [stamped(2, p, True) for p in range(450, 500)]}, source=old, name="new", start=450)
    rates = training_rates(new, 500, 2, {V5})
    assert rates[2]["episodes"] == 250 and rates[2]["success"] == 50  # old 250..449 + new 450..499; old 450..479 were discarded


def sweep(tmp_path, run, results, stages=(1, 2, 1, 2), falls=()):
    base = tmp_path/"model_500"/"full-sweep"; base.mkdir(parents=True)
    (base.parent/"freeze.json").write_text(json.dumps({"run": str(run)}))
    report = dict(level=1, completed_updates=500, trials=[dict(fall=i in falls, cargo_loss=False) for i in range(len(results))])
    calibration = dict(trials=[dict(stage=s, case="agree_pass" if ok else "agree_fail", action="none" if ok else "train")
                               for s, ok in zip(stages, results)])
    return report, calibration, base


def test_large_training_sample_and_three_of_four_formal_missions_promote(tmp_path, monkeypatch):
    monkeypatch.setattr(rule, "CACHE", tmp_path/"cache")
    rows = [record(2, "full-mission", i % 20 != 0) for i in range(2000)]+[record(2, "goal0m", False)]*500
    run = lineage(tmp_path, {(250, 500): rows})
    result = evaluate(*sweep(tmp_path, run, [False, True, True, True]), contracts={V5})
    assert result["passed"], result["problems"]
    assert result["training"][2]["episodes"] == 2000 and abs(result["training"][2]["success_rate"]-.95) < 1e-9


def test_fall_low_training_success_or_two_formal_failures_block(tmp_path, monkeypatch):
    monkeypatch.setattr(rule, "CACHE", tmp_path/"cache")
    good = lineage(tmp_path, {(250, 500): [record(2, "full-mission", True)]*1500}, name="good")
    assert not evaluate(*sweep(tmp_path/"a", good, [True]*4, falls=(0,)), contracts={V5})["passed"]
    assert not evaluate(*sweep(tmp_path/"b", good, [False, True, False, True]), contracts={V5})["passed"]
    assert not evaluate(*sweep(tmp_path/"c", good, [True, False, True, False]), contracts={V5})["passed"]
    weak = lineage(tmp_path, {(250, 500): [record(2, "full-mission", i % 2 != 0) for i in range(1500)]}, name="weak")  # 50 %: below the deadline rule (0.60) as well
    assert not evaluate(*sweep(tmp_path/"d", weak, [True]*4), contracts={V5})["passed"]


def test_only_the_lineage_tail_and_accepted_contracts_count(tmp_path, monkeypatch):
    monkeypatch.setattr(rule, "CACHE", tmp_path/"cache")
    old = lineage(tmp_path, {(0, 250): [record(2, "full-mission", False)]*1000}, name="old")
    new = lineage(tmp_path, {(250, 500): [record(2, "full-mission", True)]*600+[record(2, "full-mission", False, contract="v4")]*600},
                  source=old, name="new")
    rates = training_rates(new, 500, 2, {V5})
    assert rates[2]["episodes"] == 600 and rates["excluded_contracts"] == {"v4": 600}
    half = lineage(tmp_path, {(0, 500): [record(2, "full-mission", False)]*500+[record(2, "full-mission", True)]*500}, name="half")
    assert training_rates(half, 500, 2, {V5})[2]["success_rate"] == 1.


def test_the_lineage_stops_at_the_stage_entry_because_counts_restart_per_stage(tmp_path, monkeypatch):
    monkeypatch.setattr(rule, "CACHE", tmp_path/"cache")
    stage3 = lineage(tmp_path, {(267, 500): [record(3, "full-mission", False)]*800+[record(1, "full-mission", False)]*400}, name="s3", level=2)
    entry = lineage(tmp_path, {(0, 138): [record(4, "full-mission", True)]*50}, source=stage3, name="s4-entry", level=3)
    current = lineage(tmp_path, {(364, 500): [record(4, "full-mission", True)]*1200+[record(1, "full-mission", True)]*300},
                      source=entry, name="s4-now", level=3)
    rates = training_rates(current, 500, 4, {V5})
    assert {k for k in rates if isinstance(k, int)} == {4, 1} and rates[4]["episodes"] == 1200 and rates[1]["episodes"] == 300  # no stage-3 window 267-500
    assert rates[1]["success_rate"] == 1.


def test_a_hard_belly_touchdown_is_a_failed_mission_not_a_fall():
    from loadshift_q.promotion_rule import formal_safety_failure
    assert not formal_safety_failure(dict(fall=True, cargo_loss=False, max_tilt_deg=15.1, touchdown_speed=.178))
    assert formal_safety_failure(dict(fall=True, cargo_loss=False, max_tilt_deg=20., touchdown_speed=0.))  # trunk contact while walking
    assert formal_safety_failure(dict(fall=False, cargo_loss=False, max_tilt_deg=60., touchdown_speed=.2))
    assert formal_safety_failure(dict(fall=False, cargo_loss=True, max_tilt_deg=5.))
    assert not formal_safety_failure(dict(fall=False, cargo_loss=False, max_tilt_deg=30.))


def test_only_the_current_terrain_counts_for_promotion(tmp_path, monkeypatch):
    # v4 terrain (2026-10-08): steeper routes and obstacles on the route. Successes on the gentler v3 terrain prove nothing about v4.
    monkeypatch.setattr(rule, "CACHE", tmp_path/"cache")
    assert TERRAIN == "mixed-natural-initial-v4"
    run = lineage(tmp_path, {(250, 500): [record(2, "full-mission", True, terrain="mixed-natural-initial-v3")]*1500
                                          +[record(2, "full-mission", i % 2 == 0) for i in range(400)]})
    rates = training_rates(run, 500, 2, {V5}, {TERRAIN})
    assert rates[2]["episodes"] == 400 and rates["excluded_terrains"] == {"mixed-natural-initial-v3": 1500}
    assert training_rates(run, 500, 2, {V5})[2]["episodes"] == 1900  # no terrain filter: every terrain
    result = evaluate(*sweep(tmp_path, run, [True]*4), contracts={V5})
    assert not result["passed"] and "excluded" in result["problems"][0]
