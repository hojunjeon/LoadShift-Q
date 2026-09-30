from pathlib import Path
import runpy

result = runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/initial_mission.py"))["mission_result"]


def test_goal_after_fall_is_not_a_success():
    def row(t, x, height=0.5):
        return dict(time_s=t, forward_m=x, lateral_m=0, base_height_m=height, roll_deg=0, pitch_deg=0)
    assert result([row(1, 0), row(9, 2.1)])["success"]
    failed = result([row(1, 0, 0.2), row(9, 2.1)])
    assert not failed["success"] and failed["failure_time_s"] == 1
    assert not result([row(1, 0), row(9, 0.1)])["success"]
