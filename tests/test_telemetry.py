"""CPU-only navigation telemetry checks; no simulator or GPU allocation."""
import math

import pytest
import torch

from loadshift_q.telemetry import TELEMETRY_SCHEMA, navigation_telemetry, wrap_to_pi


def inputs(count=None, *, dtype=torch.float64):
    leading = () if count is None else (count,)
    vector = lambda values: torch.tensor(values, dtype=dtype).expand(leading + (len(values),)).clone()
    return {
        "root_position_w": vector([0., 0., 0.]),
        "root_quaternion_xyzw": vector([0., 0., 0., 1.]),
        "goal_position_w": vector([2., 0., 0.]),
        "linear_velocity_w": vector([1., 0., 0.]),
        "angular_velocity_w": vector([0., 0., .3]),
        "policy_command_b": vector([.55, 0., .2]),
        "previous_distance_m": torch.full(leading, 2., dtype=dtype),
        "phase": torch.zeros(leading, dtype=torch.long),
        "previous_phase": torch.zeros(leading, dtype=torch.long),
        "dt": .02,
    }


@pytest.mark.parametrize(
    "goal,expected",
    [([2., 0., 0.], 0.), ([-2., 0., 0.], math.pi),
     ([0., 2., 0.], math.pi / 2), ([0., -2., 0.], -math.pi / 2)],
)
def test_goal_front_rear_left_right(goal, expected):
    values = inputs()
    values["goal_position_w"] = torch.tensor(goal, dtype=torch.float64)
    result = navigation_telemetry(**values)
    measured = float(result["goal_heading_error_rad"])
    assert abs(measured) == pytest.approx(math.pi) if expected == math.pi else measured == pytest.approx(expected)
    assert result["goal_distance_m"] == pytest.approx(2.)


@pytest.mark.parametrize("yaw", [0., math.pi / 2, math.pi, -math.pi / 2])
def test_xyzw_known_yaws_and_body_heading(yaw):
    values = inputs()
    values["root_quaternion_xyzw"] = torch.tensor([0., 0., math.sin(yaw / 2), math.cos(yaw / 2)], dtype=torch.float64)
    values["goal_position_w"] = torch.tensor([2 * math.cos(yaw), 2 * math.sin(yaw), 0.], dtype=torch.float64)
    result = navigation_telemetry(**values)
    assert result["goal_heading_error_rad"].item() == pytest.approx(0., abs=1.e-12)
    assert torch.allclose(result["goal_relative_position_b"], torch.tensor([2., 0., 0.], dtype=torch.float64), atol=1.e-12)
    assert torch.equal(result["root_quaternion_xyzw"], values["root_quaternion_xyzw"])
    measured_yaw = float(result["base_yaw_rad"])
    assert abs(measured_yaw) == pytest.approx(math.pi) if abs(yaw) == math.pi else measured_yaw == pytest.approx(yaw)


def test_signed_wrapping_crosses_pi_without_full_turn_error():
    values = inputs(2)
    yaws = torch.tensor([math.radians(179), math.radians(-179)], dtype=torch.float64)
    goals = torch.tensor([math.radians(-179), math.radians(179)], dtype=torch.float64)
    values["root_quaternion_xyzw"] = torch.stack((torch.zeros(2), torch.zeros(2), (yaws / 2).sin(), (yaws / 2).cos()), -1)
    values["goal_position_w"] = torch.stack((2 * goals.cos(), 2 * goals.sin(), torch.zeros(2)), -1)
    result = navigation_telemetry(**values)
    assert torch.allclose(result["goal_heading_error_rad"], torch.tensor([math.radians(2), math.radians(-2)], dtype=torch.float64), atol=1.e-12)
    angles = torch.tensor([2 * math.pi + .2, -2 * math.pi - .2], dtype=torch.float64)
    assert torch.allclose(wrap_to_pi(angles), torch.tensor([.2, -.2], dtype=torch.float64), atol=1.e-12)


def test_world_and_body_velocity_frames_and_quaternion_sign():
    values = inputs()
    values["root_quaternion_xyzw"] = torch.tensor([0., 0., math.sqrt(.5), math.sqrt(.5)], dtype=torch.float64)
    values["angular_velocity_w"] = torch.tensor([1., 0., .3], dtype=torch.float64)
    result = navigation_telemetry(**values)
    assert torch.allclose(result["linear_velocity_b"], torch.tensor([0., -1., 0.], dtype=torch.float64), atol=1.e-12)
    assert torch.allclose(result["angular_velocity_b"], torch.tensor([0., -1., .3], dtype=torch.float64), atol=1.e-12)
    assert torch.equal(result["policy_command_b"], values["policy_command_b"])
    values["root_quaternion_xyzw"] = -values["root_quaternion_xyzw"]
    same_orientation = navigation_telemetry(**values)
    assert torch.equal(same_orientation["root_quaternion_xyzw"], values["root_quaternion_xyzw"])
    for key in result:
        if key != "root_quaternion_xyzw":  # q and -q encode the same orientation, but raw telemetry preserves their sign.
            assert torch.allclose(result[key], same_orientation[key], atol=1.e-12), key


def test_full_body_rotation_does_not_replace_tilt_with_yaw_only():
    values = inputs()
    values["root_quaternion_xyzw"] = torch.tensor([math.sqrt(.5), 0., 0., math.sqrt(.5)], dtype=torch.float64)
    values["goal_position_w"] = torch.tensor([1., 2., 1.], dtype=torch.float64)
    result = navigation_telemetry(**values)
    assert torch.allclose(result["goal_relative_position_b"], torch.tensor([1., 1., -2.], dtype=torch.float64), atol=1.e-12)
    assert result["goal_heading_error_rad"].item() == pytest.approx(math.atan2(2., 1.))
    assert result["goal_bearing_body_rad"].item() == pytest.approx(math.pi / 4)


def test_zero_forward_backward_progress_is_horizontal_and_ungated():
    values = inputs(3)
    values["goal_position_w"] = torch.tensor([[3., 4., 9.]] * 3, dtype=torch.float64)
    values["previous_distance_m"] = torch.tensor([5., 5.1, 4.9], dtype=torch.float64)
    values["phase"] = torch.tensor([0, 1, 2])
    result = navigation_telemetry(**values)
    assert torch.allclose(result["goal_distance_m"], torch.full((3,), 5., dtype=torch.float64))
    assert torch.allclose(result["goal_distance_progress_m"], torch.tensor([0., .1, -.1], dtype=torch.float64), atol=1.e-12)
    assert torch.allclose(result["goal_distance_progress_m_per_s"], torch.tensor([0., 5., -5.], dtype=torch.float64), atol=1.e-12)
    # Lowering progress is still measured; this diagnostic never becomes the approach-only reward.
    assert result["goal_distance_progress_m"][2] < 0


def test_phase_transitions_and_first_sample_history():
    values = inputs(3)
    values["phase"] = torch.tensor([1, 2, 2])
    values["previous_phase"] = torch.tensor([0, 1, 2])
    result = navigation_telemetry(**values)
    assert torch.equal(result["phase_changed"], torch.tensor([True, True, False]))
    assert torch.equal(result["phase_from"], values["previous_phase"])
    assert torch.equal(result["phase_to"], values["phase"])
    values["previous_phase"] = None
    values["previous_distance_m"] = None
    first = navigation_telemetry(**values)
    assert not first["phase_changed"].any()
    assert torch.equal(first["phase_from"], first["phase_to"])
    assert torch.isnan(first["goal_distance_progress_m"]).all()
    assert torch.isnan(first["goal_distance_progress_m_per_s"]).all()


def test_inputs_and_output_storage_are_independent():
    values = inputs(2, dtype=torch.float32)
    originals = {name: value.clone() for name, value in values.items() if isinstance(value, torch.Tensor)}
    result = navigation_telemetry(**values)
    for name, original in originals.items():
        assert torch.equal(values[name], original), name
    for field in result.values():
        assert field.device.type == "cpu"
        field.fill_(7)
    for name, original in originals.items():
        assert torch.equal(values[name], original), name
    assert result["base_yaw_rad"].shape == (2,)
    assert result["linear_velocity_b"].shape == (2, 3)
    assert result["base_yaw_rad"].dtype == torch.float32
    assert result["phase_changed"].dtype == torch.bool
    assert TELEMETRY_SCHEMA == "navigation-readonly-v1"


@pytest.mark.parametrize("dt", [0., -.02, float("nan"), float("inf"), True])
def test_invalid_interval_cannot_fabricate_progress(dt):
    values = inputs()
    values["dt"] = dt
    with pytest.raises(ValueError, match="finite and positive"):
        navigation_telemetry(**values)


def test_mismatched_history_cannot_silently_broadcast_between_worlds():
    values = inputs(2)
    values["previous_distance_m"] = torch.zeros(2, 1)
    with pytest.raises(ValueError, match="previous_distance_m"):
        navigation_telemetry(**values)


def test_actual_command_and_docking_thresholds_remain_unchanged():
    from loadshift_q import docking
    from loadshift_q.mission_speed import approach_deadline, goal_velocity

    thresholds = (docking.RADIUS, docking.BRAKE_RADIUS, docking.TILT_DEG,
                  docking.HFE_MIN, docking.KFE_MIN, docking.BELLY_CLEARANCE_MAX,
                  docking.BELLY_CLEARANCE_TARGET)
    values = inputs(1)
    values["policy_command_b"] = goal_velocity(torch.tensor([[2., 0.]], dtype=torch.float64), torch.tensor([2.], dtype=torch.float64), 0)
    command_before = values["policy_command_b"].clone()
    navigation_telemetry(**values)
    assert torch.equal(values["policy_command_b"], command_before)
    assert thresholds == (.25, .075, 12.5, .85, 1.7, .10, .08)  # tilt: contract v7 measured posture
    assert thresholds == (docking.RADIUS, docking.BRAKE_RADIUS, docking.TILT_DEG,
                          docking.HFE_MIN, docking.KFE_MIN, docking.BELLY_CLEARANCE_MAX,
                          docking.BELLY_CLEARANCE_TARGET)
    assert approach_deadline(0) == 8. and approach_deadline(8) == 20.


def test_coincident_goal_has_no_fabricated_heading():
    values = inputs(2)
    values["goal_position_w"] = torch.tensor([[0., 0., 4.], [2., 0., 0.]], dtype=torch.float64)
    result = navigation_telemetry(**values)
    assert torch.equal(result["goal_heading_valid"], torch.tensor([False, True]))
    for name in ("goal_heading_world_rad", "goal_heading_error_rad", "goal_bearing_body_rad"):
        assert torch.isnan(result[name][0]), name
        assert torch.isfinite(result[name][1]), name
    assert result["goal_distance_m"][0] == 0.
