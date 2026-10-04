from loadshift_q.learning_diagnostics import diagnose_mission


def test_buckets_distinguish_near_stall_lower_stall_and_late_stop():
    rows=[dict(time_s=i*.02,distance=.08,speed=0.,dock_phase='approach',roll_deg=0.,pitch_deg=0.,belly_clearance_m=.4) for i in range(120)]
    rows += [dict(time_s=2.4+i*.02,distance=.04,speed=0.,dock_phase='lower',roll_deg=11.,pitch_deg=0.,belly_clearance_m=.105) for i in range(120)]
    r=diagnose_mission(rows,{'approach_time_s':12.,'approach_deadline_s':9.5})
    assert r['near_stall_intervals_s'] and r['lower_stall_intervals_s']
    assert r['tilt_exceedance'] and r['late_supported_stop'] and r['diagnostic_only']


def test_hold_is_not_reported_as_lowering_stagnation():
    rows=[dict(time_s=i*.02,distance=.03,speed=0.,dock_phase='hold',roll_deg=0.,pitch_deg=0.,belly_clearance_m=.08) for i in range(150)]
    r=diagnose_mission(rows,{'approach_time_s':2.,'approach_deadline_s':9.5})
    assert not r['near_stall_intervals_s'] and not r['lower_stall_intervals_s'] and not r['late_supported_stop']
