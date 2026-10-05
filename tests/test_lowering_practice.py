import runpy
import sys
from pathlib import Path
import pytest
from loadshift_q.docking import DockingState,BRAKE_RADIUS
from loadshift_q.goals import DOCK_PRACTICE_DISTANCE


def test_arrived_practice_gives_actual_lowering_opportunity():
    assert DOCK_PRACTICE_DISTANCE<BRAKE_RADIUS
    s=dict(distance=DOCK_PRACTICE_DISTANCE,speed=0.,roll_deg=0.,pitch_deg=0.,feet_supported=4,
           belly_force_n=0.,belly_contact_position=None,goal=[0.,0.,0.],min_hfe_abs=.4,min_kfe_abs=.8,
           previous_linear_speed=0.,linear_speed=0.,angular_speed=0.,body_contact=False,cargo_lost=False)
    s.update(foot_positions_w=[[.1,.1,.03],[-.1,.1,.03],[.1,-.1,.03],[-.1,-.1,.03]],foot_contacts=[True]*4,foot_speeds_mps=[0.]*4)
    dock=DockingState()
    for _ in range(30):dock.update(s,.02)
    assert dock.phase=='lower' and dock.held_s==0  # opportunity, not fake crouch success


def test_near_diagnostic_cannot_be_full_sweep(monkeypatch):
    main=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/delivery_workflow.py'))['_main']
    monkeypatch.setattr(sys,'argv',['delivery_workflow.py','evaluate','--diagnostic-distance','0','--scope','full-sweep'])
    with pytest.raises(SystemExit) as e:main()
    assert e.value.code==2
