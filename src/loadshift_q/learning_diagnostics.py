"""Read-only failure buckets for the500 manager; never a replacement gate."""
import math


def diagnose_mission(rows,trial):
    phase_entry={};stall_start=None;near_stalls=[];lower=[];lower_stalls=[];tilted=[]
    minimum=math.inf
    for r in rows:
        t=float(r['time_s']);phase=r.get('dock_phase','unknown')
        phase_entry.setdefault(phase,t);minimum=min(minimum,float(r['distance']))
        if max(abs(float(r.get('roll_deg',0))),abs(float(r.get('pitch_deg',0))))>10:tilted.append(t)
        near=phase in ('approach','brake') and float(r['distance'])<=.30 and float(r.get('speed',r.get('linear_speed',math.inf)))<.02
        if near:
            if stall_start is None:stall_start=t
        else:
            if stall_start is not None and t-stall_start>=2.:near_stalls.append([stall_start,t])
            stall_start=None
        if phase=='lower':
            h=r.get('belly_clearance_local_m',r.get('belly_clearance_m'))
            if h is not None and math.isfinite(float(h)):
                lower.append((t,float(h)))
                while len(lower)>1 and lower[1][0]<=t-2.:lower.pop(0)
                if t-lower[0][0]>=2. and max(v for _,v in lower)-min(v for _,v in lower)<.005:
                    if not lower_stalls or lower_stalls[-1][1]<t-.04:lower_stalls.append([lower[0][0],t])
                    else:lower_stalls[-1][1]=t
        else:lower=[]
    if rows and stall_start is not None and float(rows[-1]['time_s'])-stall_start>=2.:near_stalls.append([stall_start,float(rows[-1]['time_s'])])
    spent=trial.get('approach_time_s');deadline=trial.get('approach_deadline_s')
    last=rows[-1] if rows else {}
    return dict(schema='mission-failure-buckets-v1',diagnostic_only=True,phase_entry_s=phase_entry,
        min_distance_m=None if not rows else minimum,near_stall_intervals_s=near_stalls,lower_stall_intervals_s=lower_stalls,
        tilt_exceedance=bool(tilted),first_tilt_exceedance_s=tilted[0] if tilted else None,
        late_supported_stop=spent is not None and deadline is not None and float(spent)>float(deadline),
        supported_stop_missing=spent is None,final_height_m=last.get('belly_clearance_local_m',last.get('belly_clearance_m')))
