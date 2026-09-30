"""Small, dependency-free boundary and evidence gate contract."""
from pathlib import Path
import hashlib
import json
import math

SCHEMA = "delivery49-bellydock-v2"
STAGE_COUNT = 9

def exam_schedule(level):
    if not isinstance(level,int) or level < 0:raise ValueError("Nonnegative terrain level required")
    return [(round_index,stage) for round_index in range(2) for stage in range(level+1)]

def scenario_seed(master,episode,split):
    if split not in ("train","evaluation"):raise ValueError("Unknown scenario split")
    return int.from_bytes(hashlib.sha256(f"LoadShift-Q:{split}:{master}:{episode}".encode()).digest()[:4],"little")%2**31

def needs_correction(episodes):
    recent=episodes[-10:]
    if len(recent)<10:return None
    if sum(t.get("cargo_lost",False) or t.get("unsafe_body_contact",t.get("body_contact",False)) or max(abs(t.get("roll_deg",0)),abs(t.get("pitch_deg",0)))>45 for t in recent)>=8:
        return "Repeated cargo loss/falls in 8 of the last 10 episodes"
    if all(not t.get("arrived") and t.get("distance",0)>1.8 for t in recent):
        return "No meaningful goal progress in the last 10 episodes"
    return None

def next_boundary(completed: int) -> int:
    if completed < 0: raise ValueError("completed updates must be nonnegative")
    return (completed//500+1)*500

def training_signal(episodes, action="", user_stop=False):
    """Failures request correction; only a user stop ends learning."""
    return {"user_stopped":user_stop or action=="stop", "maintenance":action=="repair",
        "correction_needed":needs_correction(episodes)}

def recovery_metadata(state, infos, resume_user_stop=False):
    """Continue/correct any saved v2 update without a boundary or retry-count gate."""
    completed=infos.get("completed_updates")
    if infos.get("schema")!=SCHEMA or not isinstance(completed,int) or completed<0:
        raise ValueError("Recovery requires a valid current-schema checkpoint count")
    if state.get("completed_updates")!=completed or state.get("level")!=infos.get("level"):
        raise ValueError("Recovery state/count/level does not match saved checkpoint")
    if (state.get("user_stopped") or state.get("stop_reason")=="User requested safe stop") and not resume_user_stop:
        raise ValueError("A user-stopped run requires an explicit user resume request")
    return {"start_completed":completed,"level":infos["level"],"episode_start":infos.get("next_episode",0),
        "cargo_mass":infos["cargo_mass"],"distance":infos["mission_distance"],
        "seed":infos.get("master_seed",20260930),"recovery_attempts":infos.get("recovery_attempts",0)+1}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    temporary.replace(path)

def numerical_gate(trials):
    if not trials: return False
    for t in trials:
        if not t.get("video") or not Path(t["video"]).is_file(): return False
        if not t.get("success") or t.get("fall") or t.get("cargo_loss"): return False
        if t.get("max_tilt_deg",math.inf)>45: return False
        if t.get("docking_required") and (not t.get("docking_verified") or t.get("hold_s",0)<1. or t.get("touchdown_speed",math.inf)>.15):return False
        if t.get("video_sha256")!=digest(t["video"]):return False
        if t.get("timeseries") and (not Path(t["timeseries"]).is_file() or t.get("timeseries_sha256")!=digest(t["timeseries"])):return False
        if not all(math.isfinite(float(t[k])) for k in ("final_distance","max_tilt_deg","duration_s")): return False
    return True

def combined_gate(report,review):
    """A good clip cannot override failed metrics or incomplete/mismatched evidence."""
    content={k:v for k,v in report.items() if k!="evaluation_sha256"}
    report_hash=hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()
    return (report_hash==report.get("evaluation_sha256") and numerical_gate(report["trials"])
        and review.get("checkpoint_sha256")==report["checkpoint_sha256"]
        and review.get("evaluation_sha256")==report.get("evaluation_sha256")
        and review.get("verdict")=="pass" and bool(review.get("reviewer"))
        and bool(review.get("evidence")))

def convert_legacy_flat(saved, docking=False):
    """Map official RSL-RL 2 ANYmal C flat weights to RSL-RL 5; no shape coercion."""
    model=saved["model_state_dict"]
    if tuple(model["actor.0.weight"].shape)!=(128,48) or tuple(model["actor.6.weight"].shape)!=(12,128):
        raise ValueError("Expected official ANYmal C flat 48-input, 12-action policy")
    actor={"mlp."+k.removeprefix("actor."):v for k,v in model.items() if k.startswith("actor.")}
    critic={"mlp."+k.removeprefix("critic."):v for k,v in model.items() if k.startswith("critic.")}
    actor["distribution.std_param"]=model["std"]
    if docking:
        import torch
        # Preserve the learned 48 columns exactly; the new phase starts with zero influence.
        for network in (actor,critic):
            weight=network["mlp.0.weight"]
            network["mlp.0.weight"]=torch.cat((weight,weight.new_zeros((128,1))),dim=1)
    return {"actor_state_dict":actor,"critic_state_dict":critic,"iter":0,"infos":None}

def promotion_gate(report,review):
    """Same frozen boundary policy completes 1..current twice, with fresh seeds."""
    if not combined_gate(report,review):return False
    if report.get("schema")!=SCHEMA or report.get("baseline") or report.get("gate_scope")!="boundary-promotion":return False
    count=report.get("completed_updates",0)
    if not isinstance(count,int) or count<=0 or count%500:return False
    level=report.get("level")
    if not isinstance(level,int) or level<0:return False
    trials=report["trials"]
    if [(t.get("round"),t.get("scenario",{}).get("level")) for t in trials]!=exam_schedule(level):return False
    return (len({t["seed"] for t in trials})==len(trials)
        and all(t.get("docking_required") and t.get("docking_verified") for t in trials)
        and all(t["scenario"].get("seed")==t["seed"] for t in trials))
