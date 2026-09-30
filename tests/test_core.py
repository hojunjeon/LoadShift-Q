import torch
import pytest

from loadshift_q.config import RailConfig, RunConfig, ACTION_DIM, LEG_JOINT_NAMES
from loadshift_q.physics import rail_force, payload_state, normalized_payload_state
from loadshift_q.estimator import TemporalEstimator, conditioning, estimator_loss

def test_joint_contract():
    assert ACTION_DIM == 12
    assert len(LEG_JOINT_NAMES) == 12
    assert len(set(LEG_JOINT_NAMES)) == 12
    assert all("payload" not in name for name in LEG_JOINT_NAMES)

def test_local_timing():
    cfg = RunConfig()
    cfg.validate()
    assert cfg.control_dt == pytest.approx(0.02)

@pytest.mark.parametrize("bad", [
    RailConfig(half_range=0.10),
    RailConfig(friction_velocity=0.0),
    RailConfig(damping_per_mass=-1.0),
])
def test_bad_rail_rejected(bad):
    with pytest.raises(ValueError):
        bad.validate()

@pytest.mark.parametrize("v", [-2.0, -0.1, 0.0, 0.1, 2.0])
def test_passive_rail_dissipates_interior(v):
    q = torch.tensor([0.0])
    qd = torch.tensor([v])
    m = torch.tensor([8.0])
    f = rail_force(q, qd, m, RailConfig())
    assert float((f * qd).item()) <= 1e-7

def test_payload_state_formula():
    z = payload_state(
        torch.tensor([40.0]),
        torch.tensor([10.0]),
        torch.tensor([0.1]),
        torch.tensor([0.5]),
    )
    assert torch.allclose(z, torch.tensor([[0.25, 0.02, 0.1]]))
    assert torch.isfinite(normalized_payload_state(z)).all()

def test_estimator_shape_and_mass_positive():
    model = TemporalEstimator()
    out = model(torch.zeros(4, 50, 49))
    assert out.shape == (4, 3)
    assert torch.all(out[:, 0] > 0)

def test_proposed_has_no_oracle_leak():
    model = TemporalEstimator()
    h = torch.zeros(2, 50, 49)
    a = conditioning("proposed", h, torch.zeros(2, 3), model)
    b = conditioning("proposed", h, torch.full((2, 3), 999.0), model)
    assert torch.equal(a, b)

def test_oracle_uses_truth_only_in_oracle_variant():
    h = torch.zeros(2, 50, 49)
    truth = torch.randn(2, 3)
    assert torch.equal(conditioning("oracle", h, truth, None), truth)

def test_estimator_loss_finite():
    loss = estimator_loss(torch.ones(3, 3), torch.zeros(3, 3))
    assert torch.isfinite(loss)
