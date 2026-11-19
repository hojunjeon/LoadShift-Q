import torch
import pytest
from loadshift_q.learning_strategy import sample_distances,select_ground,TRANSITION_DISTANCES,strategy_metadata,transition_offsets


def test_bridge_preserves_zero_practice_and_distinguishes_full_missions():
    torch.manual_seed(9)
    ids=torch.arange(100000)
    distance,kind,index=sample_distances(ids,6.5,enabled=True)
    count=torch.bincount(kind,minlength=3)/len(ids)
    assert abs(float(count[0])-.25)<.01
    assert abs(float(count[2])-.125)<.01
    assert torch.all(distance[kind==0]==0)
    assert torch.all(distance[kind==1]==6.5)
    assert torch.allclose(distance[kind==2],torch.tensor(TRANSITION_DISTANCES)[index[kind==2]])


def test_evaluation_never_receives_bridge_or_arrived_samples():
    ids=torch.arange(400)
    distance,kind,index=sample_distances(ids,7.,evaluation=True,enabled=True)
    assert torch.all(distance==7.) and torch.all(kind==1) and torch.all(index==-1)


def test_optional_gui_selection_is_a_real_full_mission():
    torch.manual_seed(1)
    distance,kind,index=sample_distances(torch.arange(20),6.,gui_env=3,enabled=True)
    assert distance[3]==6. and kind[3]==1 and index[3]==-1


def test_each_goal_uses_its_own_measured_ground():
    ids=torch.tensor([3,1,2,0]);kind=torch.tensor([0,1,2,2]);index=torch.tensor([-1,-1,2,0])
    full=torch.tensor([10.,11.,12.,13.]);zero=torch.tensor([20.,21.,22.,23.])
    near=torch.tensor([[30.,31.,32.,33.],[40.,41.,42.,43.],[50.,51.,52.,53.]])
    assert torch.equal(select_ground(ids,kind,index,full,zero,near),torch.tensor([23.,11.,52.,30.]))
    with pytest.raises(ValueError):select_ground(ids,kind,index,full,zero)


def test_legacy_sampler_does_not_enable_transition():
    distance,kind,index=sample_distances(torch.arange(1000),6.,enabled=False)
    assert not bool((kind==2).any()) and torch.all(index==-1)
    assert strategy_metadata(True)['full_mission_fraction']==.625


def test_transition_directions_cover_every_quadrant_and_repeat_for_the_same_seed():
    value=transition_offsets(12000,17,"cpu")
    assert torch.equal(value,transition_offsets(12000,17,"cpu"))
    assert not torch.equal(value,transition_offsets(12000,18,"cpu"))
    assert torch.allclose(value.norm(dim=-1),torch.tensor(TRANSITION_DISTANCES)[:,None].expand(3,12000),atol=1.e-6)
    quadrant=(value[...,0]>=0).long()+2*(value[...,1]>=0).long()
    for row in quadrant:
        assert torch.bincount(row,minlength=4).min()>2400


def test_goal_recovery_starts_outside_the_stop_circle_and_keeps_full_missions():
    from loadshift_q.goal_reach import NEAR_RECOVERY_DISTANCES, STOP_RADIUS

    torch.manual_seed(17)
    ids = torch.arange(4608)
    distances, kinds, indices = sample_distances(
        ids, 6.5, enabled=True, zero_fraction=0., transition_distances=NEAR_RECOVERY_DISTANCES,
    )
    practice = kinds == 2
    assert .10 < practice.float().mean() < .15
    assert not (kinds == 0).any() and distances[~practice].eq(6.5).all()
    assert distances[practice].gt(STOP_RADIUS).all()
    offsets = transition_offsets(len(ids), 17, "cpu", NEAR_RECOVERY_DISTANCES)
    assert torch.allclose(offsets[indices[practice], ids[practice]].norm(dim=1), distances[practice])
