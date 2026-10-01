"""CPU checks that the cargo can really slide on the delivery tray; no GPU, no policy, no RL."""
from pathlib import Path
import math
import runpy

import pytest

pytest.importorskip("pxr")
pytest.importorskip("newton")
pytest.importorskip("isaaclab")
torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SOURCE = next((ROOT / "vendor/assets").rglob("anymal_c.usd"), None)
needs_source = pytest.mark.skipif(SOURCE is None, reason="local ANYmal-C USD is not downloaded")
builder = runpy.run_path(str(ROOT / "scripts/build_asset.py"))
probe = runpy.run_path(str(ROOT / "scripts/cargo_physics_probe.py"))


@pytest.fixture(scope="module")
def asset(tmp_path_factory):
    path = tmp_path_factory.mktemp("asset") / "anymal_c_box.usda"
    builder["build_box"](SOURCE.resolve(), path)
    return path


@needs_source
def test_box_asset_is_versioned_and_rebuilt_when_stale(asset):
    from pxr import Usd
    stale, ensure = builder["box_asset_stale"], builder["ensure_box"]
    assert stale(asset, SOURCE.resolve()) is None and not ensure(SOURCE.resolve(), asset)
    stage = Usd.Stage.Open(str(asset))
    stage.GetDefaultPrim().SetCustomDataByKey("loadshift:boxAssetVersion", 1)  # what the pad-only asset looked like
    stage.GetRootLayer().Save()
    assert "version" in stale(asset, SOURCE.resolve())
    assert ensure(SOURCE.resolve(), asset) and stale(asset, SOURCE.resolve()) is None
    assert stale(asset.with_name("missing.usda")) == "missing"


@needs_source
def test_importer_gives_tray_the_cargo_friction_and_leaves_robot_friction_alone(asset):
    audit = probe["audit_asset"](asset)
    assert audit["problems"] == []
    a = audit["audit"]
    assert a["cargo_mu"] == pytest.approx(.08, rel=1e-5)
    assert set(a["tray_mu"]) == {"floor", "front", "rear", "left", "right"}
    assert all(mu == pytest.approx(a["cargo_mu"]) for mu in a["tray_mu"].values())
    assert a["belly_pad_mu"] == 1. and set(a["foot_mu"]) == {1.}
    assert a["belly_pad_bottom_m"] == pytest.approx(.115, abs=1.e-4)  # where the height potential peaks (delivery.PAD_BOTTOM)
    assert a["cargo"]["joint"] == ["FREE"] and a["cargo"]["dofs"] == [6] and not a["cargo"]["kinematic"]
    assert a["cargo"]["mass_kg"] == pytest.approx(8.) and a["box"]["mass_kg"] == pytest.approx(1.)


@needs_source
def test_cargo_slides_only_if_the_tray_is_not_stickier_than_the_cargo(asset):
    panels = probe["tray_panels"](asset)
    matching, _, rig = probe["tilt_hold"](panels, panels["floor"]["mu"], 8., hold=1.2)
    sticky, _, _ = probe["tilt_hold"](panels, 1., 8., hold=1.2)  # what the pre-fix asset imported as: MJWarp mixes with max(mu)
    assert matching["slid"] and matching["max_displacement_m"] > .1
    assert not sticky["slid"] and sticky["max_displacement_m"] < .01
    assert matching["observed_mu_from_forces"] == pytest.approx(.08, abs=.004)
    assert rig.description()["joints"] == ["REVOLUTE", "FREE"] and rig.description()["cargo_joint_stiffness_damping"] == 0.


def test_audit_flags_a_stale_tray_and_a_cargo_that_is_not_a_free_body():
    from loadshift_q.isaac.delivery import audit_problems
    good = dict(gravity=[0., 0., -9.81], cargo_mu=.08, tray_mu={"floor": .08, "front": .08},
                cargo=dict(mass_kg=8., kinematic=False, joint=["FREE"], dofs=[6], joint_count=1, joint_stiffness_damping=[0.]),
                box=dict(mass_kg=1., kinematic=False, joint=["FIXED"], dofs=[0], joint_count=1, joint_stiffness_damping=[0.]))
    assert audit_problems(good, 8.) == []
    assert any("stale" in p for p in audit_problems({**good, "tray_mu": {"floor": 1.}}, 8.))
    pinned = {**good, "cargo": {**good["cargo"], "joint": ["REVOLUTE"], "dofs": [1], "kinematic": True, "joint_stiffness_damping": [5.]}}
    assert len(audit_problems(pinned, 8.)) == 3
    assert any("mass" in p for p in audit_problems(good, 6.))
    assert audit_problems({**good, "belly_pad_bottom_m": .115}, 8.) == []
    assert any("PAD_BOTTOM" in p for p in audit_problems({**good, "belly_pad_bottom_m": .135}, 8.))


def test_relative_velocity_removes_the_robot_rotation_at_the_cargo_point():
    from loadshift_q.isaac.delivery import relative_velocity
    yaw = math.radians(30.)
    quat = torch.tensor([[0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]])
    com_velocity, spin = torch.tensor([[.3, -.1, 0.]]), torch.tensor([[.2, -.4, 2.]])
    robot_com, cargo = torch.zeros(1, 3), torch.tensor([[.1, .05, .31]])
    carried = com_velocity + torch.cross(spin, cargo - robot_com, dim=-1)  # rigidly riding the rotating robot
    assert relative_velocity(quat, robot_com, com_velocity, spin, cargo, carried).abs().max() < 1.e-6
    naive = torch.zeros(1, 3) + carried - com_velocity
    assert naive.norm() > .25  # the robot-COM difference blames the rotation (0.27 m/s here) on the cargo
    slip = torch.tensor([[.05, 0., 0.]])  # cargo sliding along the robot's own x axis
    from isaaclab.utils import math as math_utils
    world_slip = math_utils.quat_apply(quat, slip)
    assert torch.allclose(relative_velocity(quat, robot_com, com_velocity, spin, cargo, carried + world_slip), slip, atol=1.e-6)
