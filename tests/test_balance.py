import pytest
from loadshift_q.balance import STAGES, scenario, support_margin


def test_fresh_replayable_and_split_separated_scenarios():
    specs = [scenario(stage, trial, 42) for stage in STAGES for trial in range(3)]
    assert len({s["terrain_seed"] for s in specs}) == len(specs)
    assert specs == [scenario(stage, trial, 42) for stage in STAGES for trial in range(3)]
    assert all(s["terrain_seed"] != scenario(s["stage"], s["trial"], 42, "train")["terrain_seed"] for s in specs)
    assert all(s["mass_ratio"] == 0 or 0.05 <= s["mass_ratio"] <= 0.3 for s in specs)
    with pytest.raises(ValueError):
        scenario("unknown", 0, 42)


def test_support_margin_handles_inside_outside_and_lost_contacts():
    feet = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    assert support_margin((0, 0), feet) == pytest.approx(1.0)
    assert support_margin((2, 0), feet) == pytest.approx(-1.0)
    assert support_margin((0, 0), feet[:2]) is None
    assert support_margin((0, 0), [(0, 0), (1, 0), (2, 0)]) is None
