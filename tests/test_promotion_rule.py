import json

import loadshift_q.promotion_rule as rule
from loadshift_q.promotion_rule import evaluate, training_rates

V5 = "belly-near-ground-v5-video-calibrated-stop"


def record(stage, kind, arrived, contract=V5, tilt=0., cargo=False):
    return dict(terrain_parameters=dict(stage=stage), training_sample_kind=kind, arrived=arrived, roll_deg=tilt, pitch_deg=0.,
                cargo_lost=cargo, docking_contract=contract)


def lineage(tmp_path, windows, source=None, name="run-b"):
    run = tmp_path/name; (run/"training-windows").mkdir(parents=True)
    for (start, end), rows in windows.items():
        (run/"training-windows"/f"episodes-{start}-{end}.json").write_text(json.dumps(rows))
    (run/"manifest.json").write_text(json.dumps({"source_run": str(source) if source else None}))
    return run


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
    weak = lineage(tmp_path, {(250, 500): [record(2, "full-mission", i % 5 != 0) for i in range(1500)]}, name="weak")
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
