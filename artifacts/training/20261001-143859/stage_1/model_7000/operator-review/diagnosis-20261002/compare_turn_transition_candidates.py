"""Offline command replay on frozen, hash-verified READY trajectories. Stdlib only."""
from pathlib import Path
import argparse
import hashlib
import json
import math

PHASES = ("approach","brake","lower","hold","done")
CASES = ("heading-plus90","heading-minus90","heading-180")
CHECKPOINT_SHA = "d05b0b89a2a6482683b601987313c4c9e6050a158b1ac1d4613f116f3d6ff233"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm(x):
    return math.sqrt(sum(v*v for v in x))


def verify(folder):
    ready_path = folder/"READY.json"
    ready = read(ready_path)
    assert ready["complete"] and ready["kind"]=="evidence-ready"
    assert ready["checkpoint_sha256"]==CHECKPOINT_SHA and ready["completed_updates"]==7000
    assert hashlib.sha256(json.dumps(ready["files"],sort_keys=True).encode()).hexdigest()==ready["files_sha256"]
    for entry in ready["files"]:
        relative = Path(entry["path"])
        assert not relative.is_absolute() and ".." not in relative.parts
        path = folder/relative
        assert path.stat().st_size==entry["bytes"] and sha(path)==entry["sha256"],path
    return dict(ready_sha256=sha(ready_path),files_sha256=ready["files_sha256"],
        checkpoint_sha256=ready["checkpoint_sha256"],verified_files=len(ready["files"]),
        verified_bytes=sum(e["bytes"] for e in ready["files"]),promotion_eligible=ready["promotion_eligible"])


def geometry(pre):
    dx,dy = [pre["goal"][i]-pre["position"][i] for i in (0,1)]
    x,y,z,w = pre["root_quaternion_xyzw"]
    yaw = math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    c,s = math.cos(yaw),math.sin(yaw)
    local = [c*dx+s*dy,-s*dx+c*dy]
    return local,math.hypot(dx,dy),math.atan2(local[1],local[0]),yaw


def raw_walking(local,distance,bearing,level):
    speed = min(.55/(1+.08*level),max(.20,1.5*(distance-.075)))
    xy = [v/max(distance,.01)*speed for v in local]
    yaw = max(-1.2,min(1.2,bearing*1.5))*max(0.,min(1.,(distance-.075)/.3))
    if distance<.05:
        return [0.,0.],0.,speed
    return xy,yaw,speed


def baseline_expected(pre,level):
    local,distance,bearing,_ = geometry(pre)
    xy,yaw,_ = raw_walking(local,distance,bearing,level)
    if abs(bearing)>.6 and distance>.3:
        xy = [0.,0.]
    if PHASES.index(pre["dock_phase"])>=2:
        gain = .04/max(norm(xy),.04)
        xy = [v*gain for v in xy]
        yaw = 0.
        if distance<.075:
            xy = [0.,0.]
    return xy+[yaw]


def metrics(samples,key):
    eligible = [s for s in samples if s["walking_phase"]]
    commands = [s[key] for s in eligible]
    speeds = [norm(c[:2]) for c in commands]
    transitions = []
    for a,b in zip(eligible,eligible[1:]):
        was,now = norm(a[key][:2])>1.e-7,norm(b[key][:2])>1.e-7
        if was!=now:
            transitions.append(dict(pre_time_s=b["pre_time_s"],post_time_s=b["post_time_s"],
                from_translation=was,to_translation=now,bearing_rad=b["bearing_rad"],distance_m=b["distance_m"],
                xy_step_change_m_s=norm([b[key][i]-a[key][i] for i in (0,1)])))
    jumps = [norm([b[i]-a[i] for i in (0,1)]) for a,b in zip(commands,commands[1:])]
    return dict(walking_samples=len(eligible),walking_duration_s=sum(s["dt_s"] for s in eligible),
        zero_nonzero_xy_transition_count=len(transitions),transitions=transitions,
        total_variation_xy_command_m_s=sum(jumps),max_xy_step_change_m_s=max(jumps,default=0.),
        nominal_commanded_translation_integral_m=sum(v*s["dt_s"] for v,s in zip(speeds,eligible)),
        max_xy_norm_m_s=max(speeds,default=0.),
        positive_xy_below_0_20_samples=sum(1.e-7<v<.20-1.e-6 for v in speeds),
        pure_turn_error_gate_samples=sum(norm(c[:2])<1.e-6 and abs(c[2])>.1 for c in commands),
        near_06_band_samples=sum(.5<=abs(s["bearing_rad"])<=.65 and s["distance_m"]>.3 for s in eligible),
        nominal_integral_scope="sum ||body XY command|| * dt on unchanged recorded poses; not physical travel/progress")


def analyze(folder):
    verification = verify(folder)
    initial = read(folder/"initial.json")["snapshot"]
    rows = read(folder/"timeseries.json")
    case = read(folder/"diagnostic-case.json")
    level = case["actual_scenario"]["level"]
    assert level==0 and len(rows)==case["steps"]==400
    previous = initial
    state_walking = abs(geometry(initial)[2])<=.6
    samples = []
    max_schedule_error = 0.
    ambiguous = []
    errors = []
    for index,row in enumerate(rows):
        assert row["policy_command_valid"] is True and row["diagnostic_step"]==index+1
        dt = row["time_s"]-previous["time_s"]
        assert abs(dt-.02)<1.e-9
        local,distance,bearing,yaw = geometry(previous)
        raw_xy,raw_yaw,normal_speed = raw_walking(local,distance,bearing,level)
        actual = row["policy_command_b"]
        expected = baseline_expected(previous,level)
        antipodal = abs(abs(bearing)-math.pi)<1.e-6
        yaw_difference = abs(actual[2]-expected[2])
        if antipodal:
            ambiguous.append(dict(step=index+1,pre_time_s=previous["time_s"],reconstructed_bearing_rad=bearing,
                wrapped_telemetry_heading_rad=previous["goal_heading_error_rad"],actual_yaw_command=actual[2],
                independent_float64_yaw_command=expected[2],meaning="exact rear wrapped +/-pi signs are ambiguous; actual yaw retained"))
            if abs(actual[2]+expected[2])<1.e-6:
                yaw_difference = 0.
        error = max([abs(actual[i]-expected[i]) for i in (0,1)]+[yaw_difference])
        max_schedule_error = max(max_schedule_error,error)
        if error>1.e-6:
            errors.append(dict(step=index+1,error=error,bearing=bearing,actual=actual,expected=expected))
        walking_phase = PHASES.index(previous["dock_phase"])<2
        ramp = actual.copy()
        hysteresis = actual.copy()
        ramp_gain = None
        if walking_phase:
            ramp_gain = max(0.,min(1.,(.60-abs(bearing))/.10)) if distance>.3 else 1.
            ramp[:2] = [v*ramp_gain for v in raw_xy]
            if distance<=.3:
                state_walking = True
            elif state_walking and abs(bearing)>.65:
                state_walking = False
            elif not state_walking and abs(bearing)<=.55:
                state_walking = True
            hysteresis[:2] = raw_xy.copy() if state_walking else [0.,0.]
        # Actual yaw is always retained, including exact +/-pi and all lower/hold phases.
        assert actual[2]==ramp[2]==hysteresis[2]
        if not walking_phase:
            assert actual==ramp==hysteresis
        assert norm(ramp[:2])<=.55+1.e-6 and norm(hysteresis[:2])<=.55+1.e-6
        if distance<.05:
            assert norm(ramp[:2])==norm(hysteresis[:2])==0.
        samples.append(dict(step=index+1,pre_time_s=previous["time_s"],post_time_s=row["time_s"],dt_s=dt,
            pre_phase=previous["dock_phase"],walking_phase=walking_phase,distance_m=distance,
            telemetry_distance_m=previous["distance"],bearing_rad=bearing,base_yaw_rad=yaw,
            antipodal_heading_sign_ambiguous=antipodal,normal_unmasked_xy=raw_xy,normal_speed_m_s=normal_speed,
            baseline=actual,ramp_050_060=ramp,hysteresis_055_065=hysteresis,ramp_gain=ramp_gain,
            hysteresis_state_walking=state_walking,baseline_reconstruction_max_error=error,
            actual_post_linear_speed_m_s=row["speed"],
            actual_planar_step_distance_m=norm([row["position"][i]-previous["position"][i] for i in (0,1)])))
        previous = row
    assert not errors,errors
    result = dict(case=folder.name,source_folder=str(folder),ready_verification=verification,
        samples=len(samples),recorded_duration_s=rows[-1]["time_s"],level=level,
        original_initial_physical_sha256=case["initial_physical_sha256"],
        baseline_schedule_max_error_m_s_or_rad_s=max_schedule_error,
        baseline_schedule_errors_gt_1e_6=errors,antipodal_sign_ambiguity_samples=ambiguous,
        yaw_command_unchanged_all_samples=True,lower_commands_unchanged_all_samples=True,
        metrics={key:metrics(samples,key) for key in ("baseline","ramp_050_060","hysteresis_055_065")},
        max_distance_reconstruction_error_m=max(abs(s["distance_m"]-s["telemetry_distance_m"]) for s in samples),
        candidate_different_xy_samples={key:sum(norm([s[key][i]-s["baseline"][i] for i in (0,1)])>1.e-6 for s in samples)
            for key in ("ramp_050_060","hysteresis_055_065")},
        observed_baseline_zero_xy=dict(samples=sum(norm(s["baseline"][:2])<1.e-7 for s in samples),
            max_actual_planar_speed_m_s=max((s["actual_post_linear_speed_m_s"] for s in samples if norm(s["baseline"][:2])<1.e-7),default=None),
            actual_planar_path_m=sum(s["actual_planar_step_distance_m"] for s in samples if norm(s["baseline"][:2])<1.e-7),
            scope="observed baseline motion under zero XY command; candidates do not rerun physical motion"),
        boundary_examples=[s for s in samples if 1.5<=s["pre_time_s"]<=2.05 and .45<abs(s["bearing_rad"])<.70],
        replay_samples=samples)
    assert sha(folder/"READY.json")==verification["ready_sha256"]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    cases = [analyze(args.run/name) for name in CASES]
    result = dict(schema="offline-turn-transition-command-replay-v1",scope="proposal only, frozen trajectory replay; no policy or physics rerun",
        fixed_contract=dict(stage_level=0,stage_speed_cap_m_s=.55,internal_normal_speed_floor_m_s=.20,
            stop_command_radius_m=.05,supported_stop_radius_m=.075,approach_deadline_s=8.,policy_observations=49),
        candidate_specs=dict(ramp_050_060=dict(stateless=True,xy_gain="1 if abs(b)<=.50; (.60-abs(b))/.10 inside(.50,.60); 0 at/above .60; distance<=.3 gain1",
                model_scope="only approach/brake XY command; yaw/lower/PPO/rewards/gates unchanged; final XY floor is NOT preserved",
                internal_speed_floor_preserved_but_final_ramped_norm_can_be_below_0_20=True),
            hysteresis_055_065=dict(stateless=False,initial_state="walking iff initial abs(b)<=.6",enter_walk="abs(b)<=.55",
                return_turn="abs(b)>.65",near_goal="distance<=.3 forces walking; stage speed and stop unchanged",
                model_scope="only approach/brake XY command plus new per-env walking state/reset lifecycle; yaw/lower/PPO/rewards/gates unchanged")),
        cases=cases,no_production_mutations=True,no_gpu_or_simulator_launched=True,
        caution="Recorded poses/headings unchanged. Nominal translation, command TV, and gate counts cannot establish reduced actual drift or better approach time.")
    args.output.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({c["case"]:dict(ready=c["ready_verification"],metrics=c["metrics"],changed=c["candidate_different_xy_samples"],
        reconstruction_error=c["baseline_schedule_max_error_m_s_or_rad_s"],antipodal=c["antipodal_sign_ambiguity_samples"]) for c in cases},indent=2))


if __name__=="__main__":
    main()
