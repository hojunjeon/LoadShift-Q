"""Small, dependency-free boundary and evidence gate contract."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
from datetime import datetime
import json
import math
import os
import time
from loadshift_q.mission_speed import approach_deadline
from loadshift_q.run_paths import resolve_path, execution_path, run_root, freeze_paths, checkpoint_file

# Everything this code writes (checkpoints, evidence, manifests) uses SCHEMA: the 300-input perceptive layout of 2026-10-09. LEGACY_SCHEMA is the
# 49-input layout of every earlier run; readers of historical evidence and checkpoints accept both (SCHEMAS), trainers only SCHEMA.
SCHEMA = "delivery300-perceptive-v1"
LEGACY_SCHEMA = "delivery49-bellydock-v2"
SCHEMAS = (SCHEMA, LEGACY_SCHEMA)
GOAL_SCHEMA = 'delivery701-goal-v1'
SUPPORTED_SCHEMAS = (*SCHEMAS, GOAL_SCHEMA)
OBSERVATION_LAYOUT = "perceptive-300-v1"  # recorded in every training and evidence episode row; a row without it is the legacy layout
LEGACY_LAYOUT = "legacy-49"
ACTOR_INPUTS = 300
LEGACY_ACTOR_INPUTS = 49
PIPELINE = "continuous-stage-v1"
STAGE_COUNT = 9
# Stage-local update count of each frozen full sweep. User 2026-10-12: 500n -> 200n (from goal-reach stage 3, 1161).
# User 2026-11-05 (stage-8 800 review, deadline 2026-11-09): 200n -> 400n. The learner pauses about 5 h per boundary for the validation
# batch (1.9 h) and the formal sweep (3.2 h); at 200n only about 39 % of the wall clock trained, at 400n about 56 %.
BOUNDARY_INTERVAL = 400
SWEEP_INTERVAL = BOUNDARY_INTERVAL
CURRENT_STAGE = "current-stage"
FULL_SWEEP = "full-sweep"
FRAME_SIZE = (1280,720)
RETRY_UPDATES = (10,25,50,100,250,500)
CONTROL_RANK = {"promote":1,"repair":2,"stop":3}
MUTABLE_FILES = ("READY.json","WRITING.json","FAILED.json","INTERRUPTED.json","visual-review.json","gate.json")

def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")

def layout_of(schema):
    """Observation layout of a policy or report from its schema; anything but the current schema (an old record, or none) is the legacy layout."""
    if schema==GOAL_SCHEMA:
        from loadshift_q.goal_reach import LAYOUT as GOAL_LAYOUT  # 706-v3, or the onboard layout when goal_reach.ONBOARD_PERCEPTION is on
        return GOAL_LAYOUT
    return OBSERVATION_LAYOUT if schema==SCHEMA else LEGACY_LAYOUT

def body_tilt_deg(sample):
    """Tilt of the body from upright [deg] of one recorded sample, acos(cos roll x cos pitch): the angle the formal fall_end judges,
    acos(-g_z), from the recorded roll = atan2(-g_y, -g_z) and pitch = atan2(g_x, |g_yz|). The larger of |roll| and |pitch| alone missed a
    diagonal tip (s7 4200 trial 13: 45.11 deg tilt, 44.98 deg per axis; the mission ended as a fall but was recorded as none)."""
    roll,pitch=math.radians(sample.get("roll_deg") or 0.),math.radians(sample.get("pitch_deg") or 0.)
    return math.degrees(math.acos(max(-1.,min(1.,math.cos(roll)*math.cos(pitch)))))

@dataclass(frozen=True)
class Schedule:
    """Stage-local evidence boundaries. They generate evidence; they never end, judge or promote training."""
    interval: int = BOUNDARY_INTERVAL
    sweep: int = SWEEP_INTERVAL
    smoke: bool = False

    def __post_init__(self):
        if not (isinstance(self.interval,int) and isinstance(self.sweep,int) and 0<self.interval<=self.sweep and self.sweep%self.interval==0):
            raise ValueError("Sweep interval must be a positive multiple of the evidence interval")

    def scopes(self, completed):
        """Evidence kinds due at exactly this stage-local update count."""
        if completed<=0 or completed%self.interval:return ()
        if completed%self.sweep:return (CURRENT_STAGE,)
        # One sweep already contains the current stage twice; don't simulate duplicate missions.
        return (FULL_SWEEP,) if self.sweep==self.interval else (CURRENT_STAGE,FULL_SWEEP)

    def next(self, completed, scope=CURRENT_STAGE):
        if completed<0:raise ValueError("completed updates must be nonnegative")
        step=self.sweep if scope==FULL_SWEEP else self.interval
        return (completed//step+1)*step

def gate_scope(schedule, scope, completed, frozen=True, baseline=False):
    """Label evidence by what it may later support; only a full sweep is promotion-eligible after review."""
    if baseline:return "baseline-gait"
    if schedule.smoke:return "smoke-diagnostic"
    if not frozen or scope not in schedule.scopes(completed):return "diagnostic"
    return FULL_SWEEP if scope==FULL_SWEEP else "current-stage-evidence"

def exam_schedule(level):
    if not isinstance(level,int) or level < 0:raise ValueError("Nonnegative terrain level required")
    return [(round_index,stage) for round_index in range(2) for stage in range(level+1)]

def mission_schedule(scope, level):
    """Current-stage evidence is two missions of this stage; a full sweep is stages 1..current twice, in order."""
    if scope==FULL_SWEEP:return exam_schedule(level)
    if scope==CURRENT_STAGE:
        if not isinstance(level,int) or level < 0:raise ValueError("Nonnegative terrain level required")
        return [(round_index,level) for round_index in range(2)]
    raise ValueError("Unknown evidence scope")

def scenario_seed(master,episode,split):
    if split not in ("train","evaluation"):raise ValueError("Unknown scenario split")
    return int.from_bytes(hashlib.sha256(f"LoadShift-Q:{split}:{master}:{episode}".encode()).digest()[:4],"little")%2**31

def evidence_seeds(checkpoint_sha256, master, completed, scope, count):
    """Distinct per mission, per scope and per frozen checkpoint; independent of the training episode counter."""
    seeds=[]
    for index in range(count):
        attempt=0
        while True:
            seed=int.from_bytes(hashlib.sha256(f"belly-evidence:{scope}:{checkpoint_sha256}:{master}:{completed}:{index}:{attempt}".encode()).digest()[:4],"little")%2**31
            if seed not in seeds:break
            attempt+=1
        seeds.append(seed)
    return seeds

def needs_correction(episodes):
    recent=episodes[-10:]
    if len(recent)<10:return None
    if sum(t.get("cargo_lost",False) or t.get("unsafe_body_contact",t.get("body_contact",False)) or body_tilt_deg(t)>45 for t in recent)>=8:
        return "Repeated cargo loss/falls in 8 of the last 10 episodes"
    # The 25% .1m practice worlds cannot hide failed navigation of the actual full missions.
    full=[]
    for t in reversed(episodes):
        if t.get("mission_distance",0)>=1.:
            full.append(t)
            if len(full)==10:break
    if len(full)==10 and sum(not t.get("arrived") and t.get("distance",0)>.8*t["mission_distance"] for t in full)>=8:
        return "No meaningful goal progress in 8 of the last 10 full missions"
    return None

def next_boundary(completed: int, interval: int = BOUNDARY_INTERVAL) -> int:
    if completed < 0: raise ValueError("completed updates must be nonnegative")
    return (completed//interval+1)*interval

def training_signal(episodes, action="", user_stop=False):
    """Failures request correction; only a user stop ends learning."""
    return {"user_stopped":user_stop or action=="stop", "maintenance":action=="repair",
        "correction_needed":needs_correction(episodes)}

def read_json(path, default=None):
    try:return json.loads(resolve_path(path).read_text(encoding="utf-8"))
    except (OSError,ValueError):return default

def merge_control(existing, new):
    """Human stop is sticky and repair outranks a pending promotion; a lower request never replaces a higher one."""
    rank=CONTROL_RANK.get(new.get("action"),0)
    if not rank:raise ValueError("Unknown control action")
    existing=existing if isinstance(existing,dict) else {}
    return existing if CONTROL_RANK.get(existing.get("action"),0)>rank else new

def write_control(run, action, **payload):
    path=execution_path(run)/"control.json";existing=read_json(path)
    merged=merge_control(existing,{"action":action,"requested_at":stamp(),**payload})
    if merged is not existing:write_json(path,merged)
    return merged

def stage_counter(infos, asserted=None):
    """Stage-local completed updates for any saved v2 checkpoint.

    Stage 1 legacy counts were never shared with another stage and migrate as saved. A legacy later-stage count may
    include earlier stages, so it is refused unless the operator asserts the stage-local count explicitly.
    """
    count=infos.get("completed_updates");level=infos.get("level")
    # A legacy checkpoint is readable: it is how a run is counted before it migrates (delivery_workflow --perception-upgrade) or is evaluated.
    if (infos.get("schema") not in SUPPORTED_SCHEMAS or not isinstance(count,int) or isinstance(count,bool) or count<0
            or not isinstance(level,int) or isinstance(level,bool) or not 0<=level<STAGE_COUNT):
        raise ValueError("Recovery requires a valid current-schema checkpoint count")
    if infos.get("counter_scope")=="stage":
        if asserted is not None:raise ValueError("Stage-local checkpoints need no legacy count assertion")
        return {"stage_updates":count,"migration":infos.get("migration")}
    if level==0:
        if asserted is not None and asserted!=count:raise ValueError("Stage 1 legacy counts migrate as saved; the assertion differs")
        updates,kind=count,"legacy-stage1"
    else:
        if asserted is None:raise ValueError("A legacy later-stage count may include earlier stages; pass the explicit stage-local count")
        if not isinstance(asserted,int) or isinstance(asserted,bool) or not 0<=asserted<=count:raise ValueError("Asserted stage-local count must lie within the legacy count")
        updates,kind=asserted,"legacy-asserted"
    return {"stage_updates":updates,"migration":{"kind":kind,"legacy_completed_updates":count,"legacy_level":level,"stage_updates":updates}}

def effective_status(state):
    """Run status before a late human stop was stamped on it: a crash stays a crash."""
    return state.get("status_before_user_stop") if state.get("status")=="stopped" and "status_before_user_stop" in state else state.get("status")

def human_stop(state, control=None):
    """A human stop is in the run state, or in its control file even if the process had already ended."""
    return bool(state.get("user_stopped") or state.get("status")=="stopped" or state.get("stop_reason")=="User requested safe stop"
        or (isinstance(control,dict) and control.get("action")=="stop"))

def unfinished(state):
    """No final state was written: crash, kill, power loss, or a start that failed. The caller holds the GPU lock, so nothing is alive."""
    return effective_status(state) in ("training","starting") or bool(state.get("bootstrap_failed"))

def crash_recovery(state):
    """Recovery of an unfinished run. Its own state, not a checkpoint, is the authority on the actual count and lineage.

    The durable checkpoint can be older than the last recorded count; those updates are lost weights. The completed count is
    never reset: the last recorded actual count continues, and the restored policy count is recorded beside it.
    """
    lineage=state.get("lineage");actual=state.get("completed_updates");restored=state.get("restored_policy_count")
    needed=("level","cargo_mass","mission_distance","master_seed","recovery_attempts","next_episode")
    if not isinstance(lineage,dict) or any(key not in lineage for key in needed) or not isinstance(state.get("checkpoint"),str):
        raise ValueError("The unfinished run recorded no durable checkpoint and lineage (state written by older code); recover it by hand")
    if lineage["level"]!=state.get("level") or not all(isinstance(v,int) and not isinstance(v,bool) for v in (actual,restored)) or not 0<=restored<=actual:
        raise ValueError("The unfinished run's recorded level or counts are inconsistent")
    lost=actual-restored
    rollback=None if not lost else {"kind":"crash-rollback" if effective_status(state) in ("training","starting") else "bootstrap-rollback",
        "actual_count":actual,"restored_policy_count":restored,"lost_policy_updates":lost,"checkpoint":state["checkpoint"],
        "recorded_status":effective_status(state),"note":"Weights restart from the durable checkpoint; the completed count stays the last recorded actual count."}
    return {"start_completed":actual,"level":lineage["level"],"episode_start":lineage["next_episode"],"cargo_mass":lineage["cargo_mass"],
        "distance":lineage["mission_distance"],"seed":lineage["master_seed"],"recovery_attempts":lineage["recovery_attempts"]+1,
        "migration":lineage.get("migration"),"stage_entry":lineage.get("stage_entry"),"rollback":rollback,
        "profile_change":lineage.get("profile_change")}

def recovery_metadata(state, infos, resume_user_stop=False, asserted_stage_updates=None, control=None):
    """Continue/correct any saved v2 update in the SAME stage without a boundary or retry-count gate."""
    if human_stop(state,control) and not resume_user_stop:
        raise ValueError("A user-stopped run requires an explicit user resume request")
    if unfinished(state):return crash_recovery(state)
    counter=stage_counter(infos,asserted_stage_updates)
    if state.get("completed_updates")!=infos["completed_updates"] or state.get("level")!=infos.get("level"):
        raise ValueError("Recovery state/count/level does not match saved checkpoint")
    return {"start_completed":counter["stage_updates"],"level":infos["level"],"episode_start":infos.get("next_episode",0),
        "cargo_mass":infos["cargo_mass"],"distance":infos["mission_distance"],
        "seed":infos.get("master_seed",20260930),"recovery_attempts":infos.get("recovery_attempts",0)+1,
        "migration":counter["migration"],"stage_entry":infos.get("stage_entry"),"rollback":infos.get("rollback"),
        "profile_change":infos.get("profile_change")}

def stamp_user_stop(run):
    """Record a human stop on a run whose process already ended, so recovery honors it from state alone. False if nothing changed."""
    path=execution_path(run)/"state.json";state=read_json(path)
    if not isinstance(state,dict) or state.get("user_stopped"):return False
    state.update(status_before_user_stop=state.get("status"),status="stopped",user_stopped=True,user_stop_recorded_at=stamp(),
        stop_reason="User requested safe stop (the stop arrived after the process ended)")
    write_json(path,state)
    return True

def digest(path):
    h=hashlib.sha256()
    with resolve_path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()

def optional_digest(path):
    try:return digest(path)
    except OSError:return None

def jsonable(value):
    """Plain JSON data; non-finite floats become null so a diverged rollout cannot erase its own evidence."""
    if isinstance(value,float):return value if math.isfinite(value) else None
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    if isinstance(value,Path):return str(value)
    return value

def replace(source, target, attempts=8):
    """os.replace that rides out the transient sharing violations readers and scanners cause on Windows."""
    for attempt in range(attempts):
        try:os.replace(source,target);return
        except PermissionError:
            if attempt==attempts-1:raise
            time.sleep(.05*2**attempt)

def write_json(path, value, indent=2, sanitize=False):
    path=resolve_path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(jsonable(value) if sanitize else value,indent=indent,ensure_ascii=False,allow_nan=False,
        separators=None if indent else (",",":")),encoding="utf-8")
    replace(temporary,path)

def retry_delay(attempts):
    """Updates to wait after the nth consecutive evidence failure; capped at one boundary."""
    return RETRY_UPDATES[min(max(attempts,1),len(RETRY_UPDATES))-1]

@dataclass
class EvidenceJob:
    scope: str
    freeze: str
    checkpoint: str
    stage_updates: int
    due_at: int = 0
    attempts: int = 0
    last_error: str = ""

class EvidenceQueue:
    """Frozen checkpoints awaiting evidence. A failed job is rescheduled, never dropped and never fatal."""
    def __init__(self):self.jobs=[]
    def add(self, job):
        if not any((j.freeze,j.scope)==(job.freeze,job.scope) for j in self.jobs):self.jobs.append(job)
    def due(self, completed):return [j for j in self.jobs if j.due_at<=completed]
    def done(self, job):self.jobs.remove(job)
    def failed(self, job, completed, error):
        job.attempts+=1;job.last_error=str(error)[:500];job.due_at=completed+retry_delay(job.attempts)
    def summary(self):
        return [{"scope":j.scope,"stage_updates":j.stage_updates,"attempts":j.attempts,"due_at":j.due_at,"last_error":j.last_error} for j in self.jobs]

def drain_evidence(queue, completed, generate, suspend, resume, record):
    """Run every due job serially on the shared GPU. Evidence errors are recorded and rescheduled, never raised.

    Afterwards resume() rebinds the training world. A human stop (KeyboardInterrupt) propagates at once and leaves the
    world released: the caller saves the last completed update and exits, so no rebuild is wasted. A resume() failure
    propagates too; learning cannot continue without its world.
    """
    due=queue.due(completed)
    if not due:return []
    results=[];suspended=suspend()
    for job in due:
        try:
            generate(job);queue.done(job);results.append((job,None))
        except Exception as exc:
            queue.failed(job,completed,f"{type(exc).__name__}: {exc}");results.append((job,exc))
            try:record(job,exc)
            except Exception:pass
    resume(suspended)
    return results

def file_manifest(root):
    root=resolve_path(root)
    return [{"path":p.relative_to(root).as_posix(),"bytes":p.stat().st_size,"sha256":digest(p)}
        for p in sorted(root.rglob("*")) if p.is_file() and p.name not in MUTABLE_FILES and not p.name.endswith(".tmp")]

def _json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def write_ready(root, **fields):
    """Last write of an evidence directory: the hashed file manifest that makes it complete and consumable."""
    files=file_manifest(root)
    marker={"schema":SCHEMA,"pipeline":PIPELINE,"kind":"evidence-ready","complete":True,**fields,
        "files":files,"files_sha256":_json_hash(files),"created_at":stamp()}
    write_json(Path(root)/"READY.json",marker)
    return marker

def verify_ready(root):
    root=resolve_path(root);marker=read_json(root/"READY.json")
    if not isinstance(marker,dict) or marker.get("complete") is not True or marker.get("kind")!="evidence-ready":
        return False,"readiness marker missing or incomplete"
    files=marker.get("files")
    if not isinstance(files,list) or not files or _json_hash(files)!=marker.get("files_sha256"):return False,"readiness manifest changed"
    for entry in files:
        relative=Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:return False,f"unsafe path in manifest: {entry['path']}"
        path=root/relative
        if not path.is_file() or path.stat().st_size!=entry["bytes"] or digest(path)!=entry["sha256"]:return False,f"changed or missing: {entry['path']}"
    return True,""

def locate_checkpoint(report, base):
    """The exact frozen policy by recorded path, or by name and hash beside a relocated copy of the evidence."""
    want=report.get("checkpoint_sha256");recorded=report.get("checkpoint")
    name=report.get("checkpoint_name") or (Path(recorded).name if recorded else None)
    base=resolve_path(base)
    candidates=([resolve_path(recorded)] if recorded else [])+([base/name,base.parent/name,base.parent.parent/name] if name else [])
    for path in candidates:
        if path.is_file() and digest(path)==want:return path
    return None

def verify_frozen_evidence(base, report):
    """Complete evidence of exactly the frozen policy: marker+hashes, freeze record, checkpoint and counts agree."""
    base=resolve_path(base)
    ok,reason=verify_ready(base)
    if not ok:return False,reason
    freeze_path=base.parent/"freeze.json";freeze=read_json(freeze_path)
    if not report.get("freeze_sha256") or not isinstance(freeze,dict) or digest(freeze_path)!=report["freeze_sha256"]:
        return False,"frozen-checkpoint record missing or changed"
    checkpoint=locate_checkpoint(report,base)
    if checkpoint is None:return False,"frozen checkpoint missing or changed"
    if (freeze.get("checkpoint_sha256")!=report.get("checkpoint_sha256") or freeze.get("completed_updates")!=report.get("completed_updates")
            or freeze.get("level")!=report.get("level")):
        return False,"frozen-checkpoint record disagrees with the evidence"
    return True,""

def scan_evidence(run, verify=False):
    """Derive evidence status from disk: complete only with a readiness marker; partial directories are never consumable."""
    run=resolve_path(run);items=[]
    for freeze_path in freeze_paths(run):
        freeze=read_json(freeze_path)
        if not isinstance(freeze,dict) or not isinstance(freeze.get("completed_updates"),int):continue
        folder=freeze_path.parent;scopes={}
        for scope in freeze.get("scopes_due",()):
            if (folder/scope/"READY.json").is_file():
                ok,reason=verify_ready(folder/scope) if verify else (True,"")
                scopes[scope]={"status":"complete" if ok else "invalid","dir":os.path.relpath(folder/scope,run),"reason":reason}
                continue
            partial=sorted(folder.glob(scope+".partial-*"))
            writing=[p for p in partial if not any((p/n).is_file() for n in ("FAILED.json","INTERRUPTED.json"))]
            status="writing" if writing else ("interrupted" if any((p/"INTERRUPTED.json").is_file() for p in partial)
                else ("failed" if partial else "pending"))
            scopes[scope]={"status":status,"attempts":len(partial)}
        items.append({"name":freeze.get("checkpoint_name"),"completed_updates":freeze["completed_updates"],"level":freeze.get("level"),
            "checkpoint_sha256":freeze.get("checkpoint_sha256"),"freeze_sha256":digest(freeze_path),"scopes":scopes})
    items.sort(key=lambda e:e["completed_updates"])
    latest={scope:next(({"completed_updates":e["completed_updates"],**e["scopes"][scope]} for e in reversed(items)
        if e["scopes"].get(scope,{}).get("status")=="complete"),None) for scope in (CURRENT_STAGE,FULL_SWEEP)}
    return {"schema":SCHEMA,"pipeline":PIPELINE,"run":str(run),"checkpoints":items,"latest_complete":latest,"scanned_at":stamp()}

def promotion_request(report, base, review):
    """What a reviewed full sweep certifies: exactly its tested policy, with the hashes that prove it."""
    base=resolve_path(base)
    return {"schema":SCHEMA,"kind":"promotion-request","from_level":report["level"],"to_level":report["level"]+1,
        "certified":{"checkpoint_name":report.get("checkpoint_name"),"checkpoint_sha256":report["checkpoint_sha256"],
            "stage_updates":report["completed_updates"],"evaluation_sha256":report["evaluation_sha256"],
            "freeze_sha256":report["freeze_sha256"],"ready_sha256":digest(base/"READY.json"),
            "review_sha256":_json_hash(review),"reviewer":review.get("reviewer"),"evidence_dir":str(base.resolve())},
        "policy":"The tested checkpoint certifies only itself. The next stage starts from the latest actual saved checkpoint.",
        "requested_at":stamp()}

def run_operation(folder):
    """How a run was started. Finished runs record it in lineage.json, a crashed one in manifest.json; restarts are also named <operation>-<boundary>-<time>."""
    folder=resolve_path(folder)
    for name in ("run-link.json","lineage.json","manifest.json"):
        record=read_json(Path(folder)/name)
        if isinstance(record,dict) and record.get("operation"):return record["operation"]
    return Path(folder).name.split("-")[0]

def parent_run(folder):
    """Explicit source for flat restarts; legacy runs used the containing directory."""
    folder=resolve_path(folder)
    for name in ("run-link.json","lineage.json","manifest.json"):
        record=read_json(folder/name,{}) or {}
        if record.get("source_run"):return resolve_path(record["source_run"])
    return folder.parent if run_operation(folder) in RESTARTS else None

def session_name(folder):
    record=read_json(resolve_path(folder)/"run-link.json",{}) or read_json(resolve_path(folder)/"manifest.json",{}) or {}
    return record.get("session_id") or lineage_runs(folder)[-1].name

def descends(certified_run, live_run, live_operation):
    """True when `live_run` continues the policy certified in `certified_run`: the same run, or nested `continue` runs.

    Restarts nest inside the run they continue. A `correct` rollback (or a run of unknown origin) in between means the live
    policy is not a descendant of the tested one, so its certificate cannot start the next stage.
    """
    certified=resolve_path(certified_run);live=resolve_path(live_run);seen=set()
    operation=live_operation
    while live is not None and live not in seen:
        if live==certified:return True
        seen.add(live)
        if operation!="continue":return False
        live=parent_run(live)
        if live is not None:operation=run_operation(live)
    return False

RESTARTS = ("continue","correct")

def same_stage_descendants(run):
    """Restart runs (continue-*/correct-*) nested below `run`, oldest first. stage-* folders are the next stage, not descendants."""
    run=execution_path(run);found=[]
    def walk(folder):
        for child in sorted(p for p in Path(folder).iterdir() if p.is_dir() and p.name.split("-")[0] in RESTARTS):
            if (child/"state.json").is_file() or (child/"manifest.json").is_file():
                found.append(child);walk(child)
    walk(run)
    runtime=run_root(run)/"runtime"
    if runtime.is_dir():
        for candidate in runtime.iterdir():
            if candidate.is_dir() and candidate!=run and run_operation(candidate) in RESTARTS and run in lineage_runs(candidate)[1:]:found.append(candidate)
    root=next((p for p in Path(run).resolve().parents if p.name=="delivery"),Path(run).resolve().parent)
    for candidate in root.iterdir():
        if candidate.is_dir() and candidate!=Path(run).resolve() and run_operation(candidate) in RESTARTS:
            if Path(run).resolve() in lineage_runs(candidate)[1:]:found.append(candidate)
    def created(path):
        # Older names end in time_ns; readable names (03-continue-s1-u1312, 2026-10-11) sort by folder creation time.
        tail=path.name.rsplit("-",1)[-1];stat=path.stat()
        return int(tail) if tail.isdigit() else getattr(stat,"st_birthtime_ns",stat.st_ctime_ns)
    return sorted(set(found),key=created)

def newest_same_stage_run(run):
    """(newest run of this stage at or below `run`, whether its policy continues the certified one)."""
    run=execution_path(run);found=same_stage_descendants(run)
    if not found:return run,True
    return found[-1],descends(run,found[-1],run_operation(found[-1]))

def lineage_runs(source_run):
    """The source run and the same-stage runs it restarted from, nearest first: where earlier frozen checkpoints and their evidence live."""
    runs=[];folder=execution_path(source_run)
    while folder is not None and folder not in runs and ((folder/"state.json").is_file() or (folder/"manifest.json").is_file()):
        runs.append(folder)
        if run_operation(folder) not in RESTARTS:break
        folder=parent_run(folder)
    return runs

def pending_evidence(runs, level, smoke=False):
    """Frozen same-stage checkpoints whose due scope has no READY evidence yet: [(freeze path, scope, checkpoint, stage_updates)], oldest first.

    A checkpoint whose file no longer matches its freeze record is skipped, never evaluated as if it were the frozen one.
    """
    order={CURRENT_STAGE:0,FULL_SWEEP:1};jobs=[];seen=set()
    for run in runs:
        for freeze_path in freeze_paths(run):
            if freeze_path in seen:continue
            seen.add(freeze_path)
            freeze=read_json(freeze_path)
            if not isinstance(freeze,dict) or freeze.get("level")!=level or bool(freeze.get("smoke"))!=bool(smoke) or not isinstance(freeze.get("completed_updates"),int):continue
            missing=[scope for scope in freeze.get("scopes_due",()) if not (freeze_path.parent/scope/"READY.json").is_file()]
            checkpoint=checkpoint_file(freeze_path,freeze)
            if missing and checkpoint.is_file() and digest(checkpoint)==freeze.get("checkpoint_sha256"):
                jobs+=[(freeze_path,scope,checkpoint,freeze["completed_updates"]) for scope in missing]
    return sorted(jobs,key=lambda job:(job[3],order.get(job[1],2)))

def combined_latest(runs):
    """Latest complete evidence per scope across several runs (a restart plus the runs it continues), each entry naming its run."""
    best={CURRENT_STAGE:None,FULL_SWEEP:None}
    for run in runs:
        for scope,entry in scan_evidence(run)["latest_complete"].items():
            if entry and (best[scope] is None or entry["completed_updates"]>best[scope]["completed_updates"]):best[scope]={**entry,"run":str(run)}
    return best

def run_has_progress(run):
    """Whether a run completed any PPO update, by its own state or by a restart nested in it."""
    run=execution_path(run);state=read_json(run/"state.json")
    return bool(isinstance(state,dict) and isinstance(state.get("completed_updates"),int) and state["completed_updates"]>0) or bool(same_stage_descendants(run))

def handoff_consumer(run, handoff):
    """The stage run that already consumed this handoff (recorded, or any stage-* folder), else None."""
    run=execution_path(run);handoff=handoff or read_json(run/"stage-handoff.json") or {}
    consumed=handoff.get("consumed_by")
    if consumed and resolve_path(consumed).is_dir():return resolve_path(consumed)
    children=sorted(p for p in Path(run).glob("stage-*") if p.is_dir())
    return children[-1] if children else None

def mark_consumed(run, handoff, child):
    """Write consumed_by into the handoff before the next stage starts; earlier consumers that made no progress stay listed."""
    record=dict(handoff);previous=list(record.pop("previous_consumers",[]))
    if record.get("consumed_by"):previous.append(record["consumed_by"])
    record["consumed_by"]=str(child);record["consumed_at"]=stamp()
    if previous:record["previous_consumers"]=previous
    write_json(execution_path(run)/"stage-handoff.json",record)
    return record

def unlock_level(state):
    """Terrain level that may be trained: stage 1, a level a human unlocked, or one committed by a resumed full-sweep promotion.

    Older records, such as unlocks that historical 500-boundary promotions wrote, are no certificate and count as stage 1 only.
    """
    if not isinstance(state,dict) or state.get("schema") not in SUPPORTED_SCHEMAS:return 0  # the curriculum record outlives the schema change
    level=state.get("unlocked_level",0)
    if not isinstance(level,int) or isinstance(level,bool) or not 0<=level<STAGE_COUNT:return 0
    committed=state.get("evidence_scope")==FULL_SWEEP and bool(state.get("certified_evaluation_sha256")) and bool(state.get("committed_by"))
    return level if level==0 or state.get("requested_by")=="user" or committed else 0

def curriculum_with_pending(state, request, request_path):
    """A promotion is recorded as pending: nothing is unlocked until a valid handoff is resumed."""
    record={k:v for k,v in (state or {}).items() if k!="pending"}
    record.setdefault("schema",SCHEMA);record.setdefault("unlocked_level",0)
    cert=request["certified"]
    record["pending"]={"from_level":request["from_level"],"to_level":request["to_level"],"certified_checkpoint_sha256":cert["checkpoint_sha256"],
        "certified_evaluation_sha256":cert["evaluation_sha256"],"promotion_request":str(request_path),"requested_at":stamp()}
    return record

def curriculum_committed(state, handoff, child, request_path):
    """The unlock a resumed promotion commits, with the tested snapshot and the started policy named separately."""
    cert=handoff["certified"]
    previous={k:v for k,v in (state or {}).items() if k!="previous"}
    return {"schema":SCHEMA,"unlocked_level":max(unlock_level(state),handoff["to_level"]),"evidence_scope":FULL_SWEEP,
        "certified_checkpoint_sha256":cert["checkpoint_sha256"],"certified_stage_updates":cert["stage_updates"],"certified_evaluation_sha256":cert["evaluation_sha256"],
        "start_checkpoint_sha256":handoff["start"]["checkpoint_sha256"],"promotion_request":str(request_path),"committed_by":str(child),"committed_at":stamp(),
        "note":"The certificate covers only the tested snapshot. The stage started from the newest saved policy. This is not a training counter.","previous":previous}

def stage_handoff(request, latest, lineage):
    """Explicit next-stage provenance. `latest` is the newest saved checkpoint of the promoted stage.

    Optional `actual_updates` (the last recorded completed count, when the run ended without saving it) and `restored_updates`
    (how many updates the saved weights embody, after a crash or rollback) make the gap between count and weights explicit.
    """
    cert=request["certified"]
    if latest["level"]!=request["from_level"]:raise ValueError("Latest checkpoint is not from the certified stage")
    if latest["stage_updates"]<cert["stage_updates"]:raise ValueError("Latest checkpoint predates the certified checkpoint")
    same=latest["checkpoint_sha256"]==cert["checkpoint_sha256"]
    if same!=(latest["stage_updates"]==cert["stage_updates"]):raise ValueError("Latest checkpoint count and hash contradict the certified lineage")
    actual=latest.get("actual_updates",latest["stage_updates"]);restored=latest.get("restored_updates",latest["stage_updates"])
    if not (isinstance(actual,int) and isinstance(restored,int) and not isinstance(actual,bool) and not isinstance(restored,bool) and 0<=restored<=actual):
        raise ValueError("Recorded actual and restored update counts are inconsistent")
    return {"schema":SCHEMA,"kind":"stage-handoff","from_level":request["from_level"],"to_level":request["to_level"],
        "certified":dict(cert),
        "start":{"checkpoint":str(latest["checkpoint"]),"checkpoint_sha256":latest["checkpoint_sha256"],"stage_updates":latest["stage_updates"],
            "certified":same,"relation":"same-as-certified" if same else "later-than-certified",
            "updates_after_certified":latest["stage_updates"]-cert["stage_updates"]},
        "lineage":{key:lineage[key] for key in ("master_seed","next_episode","cargo_mass","mission_distance")},
        "stage_counter":{"reset_to":0,"previous_stage_updates":latest["stage_updates"],"actual_stage_updates":actual,"lost_policy_updates":actual-restored},
        "created_at":stamp()}

def stage_entry(handoff):
    """Compact provenance carried by every checkpoint of the new stage."""
    return {"from_level":handoff["from_level"],"to_level":handoff["to_level"],
        "certified_checkpoint_sha256":handoff["certified"]["checkpoint_sha256"],"certified_stage_updates":handoff["certified"]["stage_updates"],
        "evaluation_sha256":handoff["certified"]["evaluation_sha256"],"start_checkpoint_sha256":handoff["start"]["checkpoint_sha256"],
        "start_relation":handoff["start"]["relation"],"previous_stage_updates":handoff["stage_counter"]["previous_stage_updates"],
        "lost_policy_updates":handoff["stage_counter"].get("lost_policy_updates",0)}

def _resolve(base, value):
    if not value:return None
    path=Path(value)
    return resolve_path(path if path.is_absolute() or base is None else Path(base)/path)

def numerical_gate(trials, base=None):
    from loadshift_q.docking import DOCKING_CONTRACT,BELLY_CLEARANCE_MAX,verify_spatial_stop_series
    if not trials: return False
    try:
        for t in trials:
            video=_resolve(base,t.get("video"))
            if not video or not video.is_file(): return False
            if t.get('docking_contract') in ('goal-reach-v1','goal-reach-v2','goal-reach-v3','goal-reach-v4','goal-reach-v5','goal-reach-v6','goal-reach-v7','goal-reach-v8','goal-reach-v9','goal-reach-v10','goal-reach-v12'):
                from loadshift_q.goal_reach import gate_success
                series=_resolve(base,t.get('timeseries'))
                if not series or not series.is_file() or digest(series)!=t.get('timeseries_sha256') or digest(video)!=t.get('video_sha256'):return False
                if not gate_success(t,read_json(series)):return False
                continue
            if t.get("fall") or t.get("cargo_loss"): return False
            if t.get("max_tilt_deg",math.inf)>45: return False
            # Evidence recorded under an earlier criteria contract is re-scored from its own timeseries under the current one.
            rejudged=bool(t.get("docking_required")) and t.get("docking_contract")!=DOCKING_CONTRACT
            if not rejudged:
                if not t.get("success"):return False
                if t.get("docking_required") and (not t.get("docking_verified") or t.get("hold_s",0)<1. or t.get("touchdown_speed",math.inf)>.15):return False
                if t.get("docking_required"):
                    clearance=t.get("belly_clearance_m",math.inf)
                    if not math.isfinite(clearance) or not -.005<=clearance<=BELLY_CLEARANCE_MAX:return False
                    if t.get('qualified_stop_s',0)<.5-1.e-6:return False  # Foot geometry/speed are diagnostics (v5).
            if t.get("video_sha256")!=digest(video):return False
            if t.get("timeseries"):
                series=_resolve(base,t["timeseries"])
                if not series.is_file() or t.get("timeseries_sha256")!=digest(series):return False
                if t.get('docking_required') and not verify_spatial_stop_series(read_json(series)):return False
                if rejudged:
                    from loadshift_q.gate_calibration import trial_numeric
                    if not trial_numeric(t,read_json(series))["passed"]:return False
            elif t.get('docking_required'):return False
            if not all(math.isfinite(float(t[k])) for k in ("final_distance","max_tilt_deg","duration_s")): return False
    except (OSError,TypeError,ValueError,KeyError):return False
    return True

def gate_assessment(report,review,base=None):
    """Keep independent raw outcomes; resolve disagreement by accountable assessment, never automatic AND/OR."""
    numeric=numerical_gate(report.get('trials',[]),base)
    from loadshift_q.docking import DOCKING_CONTRACT
    if report.get('evidence_scope')==FULL_SWEEP:
        # A re-scored trial already met the stage deadline inside its replay.
        numeric=numeric and all(approach_on_time(t) or t.get('docking_contract')!=DOCKING_CONTRACT for t in report['trials'])
    visual=review.get('verdict','pending')
    if review.get('visual_trials'):
        visual='pass' if all(v.get('verdict')=='pass' for v in review['visual_trials']) else 'fail'
    assessment=dict(numeric_pass=numeric,visual_verdict=visual,passed=False,
                    requires_adjudication=(numeric!=(visual=='pass')) or visual=='pending',state='unresolved')
    content={k:v for k,v in report.items() if k!='evaluation_sha256'}
    identity=(hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()==report.get('evaluation_sha256')
              and review.get('checkpoint_sha256')==report.get('checkpoint_sha256')
              and review.get('evaluation_sha256')==report.get('evaluation_sha256'))
    if not identity:
        assessment.update(state='invalid_evidence',reason='Policy/evaluation identity mismatch');return assessment
    # Performance assertions can be wrong; missing/corrupted source bytes cannot be waived.
    try:
        for t in report['trials']:
            for key in ('video','timeseries'):
                if not t.get(key):
                    if key=='timeseries' and not t.get('docking_required'):continue
                    raise ValueError('Missing original '+key)
                path=_resolve(base,t[key])
                if not path.is_file() or digest(path)!=t.get(key+'_sha256'):raise ValueError('Corrupted original '+key)
    except (OSError,ValueError,TypeError,KeyError) as exc:
        assessment.update(state='invalid_evidence',reason=str(exc));return assessment
    if not review.get('reviewer') or not review.get('evidence'):
        assessment.update(state='pending_review',reason='No accountable independent review');return assessment
    # User rule 2026-10-06: a disagreement is a criterion problem first. Each trial needs its own video verdict.
    if review.get('visual_trials') or visual=='pending':
        from loadshift_q.gate_calibration import VisualVerdictRequired,calibrate
        try:
            calibration=calibrate(report,{'reviewer':review.get('reviewer'),'trials':review.get('visual_trials',[])},base)
        except VisualVerdictRequired as exc:
            assessment.update(state='visual_required',reason=str(exc));return assessment
        assessment['calibration']=calibration
        if calibration['required_action'] in ('criterion_change','recheck_video','user_decision'):
            assessment.update(state='criterion_calibration_required',reason=calibration['required_action'],
                              training_change_allowed=False);return assessment
        # stage-gate-v2: large-sample training success plus the calibrated formal sweep, not every mission passing.
        from loadshift_q.promotion_rule import evaluate
        try:
            rule=evaluate(report,calibration,base)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            rule={'rule':'stage-gate-v2','passed':False,'problems':[f'unreadable training evidence: {exc}']}
        assessment['stage_gate']=rule
        if rule['passed']:
            assessment.update(state='accepted_stage_gate_v2',passed=True,requires_adjudication=False,lenient=calibration['lenient']);return assessment
        assessment.update(state='stage_gate_failed',reason='; '.join(rule['problems']),
                          training_change_allowed=calibration['training_change_allowed']);return assessment
    if numeric and visual=='pass' and not review.get('adjudication'):
        assessment.update(state='accepted',passed=True,requires_adjudication=False);return assessment
    a=review.get('adjudication') or {}
    if not a:
        assessment.update(state='disagreement' if assessment['requires_adjudication'] else 'both_failed',
                          reason='Review the opposing measurement/criterion/interpretation before judging the task');return assessment
    if not isinstance(a,dict):
        assessment.update(state='pending_adjudication',reason='Malformed adjudication');return assessment
    reviewed_gates=a.get('gates_reviewed',[])
    valid=(isinstance(reviewed_gates,list) and all(isinstance(g,str) for g in reviewed_gates) and a.get('checkpoint_sha256')==report.get('checkpoint_sha256')
           and a.get('evaluation_sha256')==report.get('evaluation_sha256')
           and set(reviewed_gates)=={'numeric','visual'}
           and bool(a.get('numeric_analysis')) and bool(a.get('visual_analysis'))
           and bool(a.get('reason')) and bool(a.get('evidence')))
    if not valid:
        assessment.update(state='pending_adjudication',reason='Unbound or incomplete two-sided adjudication');return assessment
    assessment['adjudication']=a
    result=a.get('conclusion')
    if result in ('fail','pending'):
        assessment.update(state='adjudicated_'+result,reason=a['reason']);return assessment
    issues=a.get('issues',[])
    reviewed={i.get('gate') for i in issues if isinstance(i,dict) and i.get('kind') in ('measurement_error','criterion_invalid','interpretation_error')
              and i.get('condition') and i.get('finding') and i.get('correction') and i.get('evidence')}
    opposing=({'numeric'} if not numeric else set())|({'visual'} if visual!='pass' else set())
    if (result!='pass' or a.get('actual_goal_met') is not True or a.get('confirmed_actual_failures')!=[]
            or not opposing.issubset(reviewed)):
        assessment.update(state='pending_adjudication',reason='No verified correction of the failed assessment; no automatic override');return assessment
    assessment.update(state='adjudicated_pass',passed=True,reason=a['reason']);return assessment


def combined_gate(report,review,base=None):
    return gate_assessment(report,review,base)['passed']


def convert_legacy_flat(saved, docking=False, inputs=None):
    """Map official RSL-RL 2 ANYmal C flat weights to RSL-RL 5; no shape coercion.

    `inputs`, the width of the network that will load them, appends further zero input columns after the docking one, so the official
    policy can sit in a wider network and ignore every input it was not trained on."""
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
    if inputs is not None:
        import torch
        for network in (actor,critic):
            weight=network["mlp.0.weight"]
            if inputs<weight.shape[1]:raise ValueError("The official policy cannot take fewer inputs than it was trained with")
            if inputs>weight.shape[1]:network["mlp.0.weight"]=torch.cat((weight,weight.new_zeros((weight.shape[0],inputs-weight.shape[1]))),dim=1)
    return {"actor_state_dict":actor,"critic_state_dict":critic,"iter":0,"infos":None}

def expand_policy_inputs(saved, old_dim=LEGACY_ACTOR_INPUTS, new_dim=ACTOR_INPUTS):
    """A checkpoint of this repo's RSL-RL 5 runner whose first layers take `new_dim` inputs instead of `old_dim`, with the same actor mean and critic
    value for any value of the new inputs (the one-time perception upgrade, 2026-10-09).

    The first linear weight of the actor and of the critic gets zero columns appended. Of the Adam moments of those two weights, exp_avg gets zero
    columns and exp_avg_sq gets each row's mean over its old columns: Adam does not bias-correct a moment that starts at zero after ~3e5 steps, so
    zero second moments made the first steps of the new columns 3.2x (first step) to 6.5x (tenth step) the learning rate under a steady gradient;
    the row mean starts them at the scale of their row's existing columns. Every other tensor, the step counts, iter and infos are copied
    unchanged, and `saved` is not modified. Anything but this project's plain
    MLP actor and critic (no normalizer) under one Adam group over the actor, then the critic parameters raises ValueError."""
    import copy,re,torch
    if not (isinstance(old_dim,int) and isinstance(new_dim,int) and 0<old_dim<new_dim):raise ValueError("Expected 0 < old_dim < new_dim")
    kinds=("actor_state_dict","critic_state_dict","optimizer_state_dict")
    if not isinstance(saved,dict) or not all(isinstance(saved.get(kind),dict) for kind in kinds):
        raise ValueError("Not a checkpoint of the RSL-RL 5 runner: actor_state_dict, critic_state_dict and optimizer_state_dict are required")
    order=[]
    for kind,extra in (("actor_state_dict",("distribution.std_param",)),("critic_state_dict",())):
        weights=saved[kind]
        if "mlp.0.weight" not in weights or any(not torch.is_tensor(v) or not (re.fullmatch(r"mlp\.\d+\.(weight|bias)",k) or k in extra) for k,v in weights.items()):
            raise ValueError(f"Unexpected {kind} layout: {list(weights)}")
        if weights["mlp.0.weight"].ndim!=2 or weights["mlp.0.weight"].shape[1]!=old_dim:
            raise ValueError(f"{kind} mlp.0.weight is {tuple(weights['mlp.0.weight'].shape)}, not {old_dim} inputs")
        order+=[(kind,key) for key in weights]
    optimizer=saved["optimizer_state_dict"];groups=optimizer.get("param_groups");state=optimizer.get("state")
    if not isinstance(state,dict) or not isinstance(groups,list) or len(groups)!=1 or list(groups[0].get("params",()))!=list(range(len(order))):
        raise ValueError("Unexpected optimizer layout: one Adam group over the actor, then the critic parameters is required")
    for index,(kind,key) in enumerate(order):
        for moment in ("exp_avg","exp_avg_sq"):
            if index in state and (moment not in state[index] or tuple(state[index][moment].shape)!=tuple(saved[kind][key].shape)):
                raise ValueError(f"Optimizer state {index} ({moment}) does not match {kind} {key}")
    widen=lambda tensor:torch.cat((tensor,tensor.new_zeros((tensor.shape[0],new_dim-old_dim))),dim=1)
    row_mean=lambda tensor:torch.cat((tensor,tensor.mean(1,keepdim=True).expand(-1,new_dim-old_dim)),dim=1)
    expanded=copy.deepcopy(saved)
    for kind in ("actor_state_dict","critic_state_dict"):expanded[kind]["mlp.0.weight"]=widen(expanded[kind]["mlp.0.weight"])
    for index,(kind,key) in enumerate(order):
        if key=="mlp.0.weight" and index in state:
            moments=expanded["optimizer_state_dict"]["state"][index]
            moments["exp_avg"]=widen(moments["exp_avg"]);moments["exp_avg_sq"]=row_mean(moments["exp_avg_sq"])
    return expanded

def approach_on_time(t):
    if t.get('docking_contract') in ('goal-reach-v1','goal-reach-v2','goal-reach-v3','goal-reach-v4','goal-reach-v5','goal-reach-v6','goal-reach-v7','goal-reach-v8','goal-reach-v9','goal-reach-v10','goal-reach-v12'):
        from loadshift_q.goal_reach import gate_success
        return gate_success(t)
    """One trial stopped within the shared deadline of its own stage. Absent or non-numeric fields (evidence from before the speed contract) fail closed."""
    time_s,deadline,level=t.get("approach_time_s"),t.get("approach_deadline_s"),t.get("scenario",{}).get("level")
    if t.get("speed_verified") is not True or not isinstance(level,int):return False
    if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in (time_s,deadline)):return False
    # Native distances are float32; the configured sampled distance is Python float.
    return math.isclose(deadline,approach_deadline(level,t.get('mission_distance',2.)),rel_tol=1.e-6,abs_tol=1.e-5) and 0<time_s<=deadline

def promotion_gate(report,review,base=None):
    """Only a reviewed 500n full sweep of one frozen policy, every approach on time, can certify promotion."""
    if not combined_gate(report,review,base):return False
    if report.get("schema") not in SUPPORTED_SCHEMAS or report.get("baseline") or report.get("smoke"):return False  # evidence of a legacy policy stays reviewable
    manual=report.get("manual_promotion_exam") is True and report.get("gate_scope")=="manual-full-sweep"
    if report.get("evidence_scope")!=FULL_SWEEP or (report.get("gate_scope")!=FULL_SWEEP and not manual) or not report.get("freeze_sha256"):return False
    count=report.get("completed_updates",0)
    if not isinstance(count,int) or count<=0 or (count%SWEEP_INTERVAL and not manual):return False
    level=report.get("level")
    if not isinstance(level,int) or level<0:return False
    trials=report["trials"]
    if report.get('mission_contract')=='corner-5to8-v1' and not all(5.<=t.get('mission_distance',0.)<=8. and t.get('scenario',{}).get('mission_contract')=='corner-5to8-v1' for t in trials):return False
    if [(t.get("round"),t.get("scenario",{}).get("level")) for t in trials]!=exam_schedule(level):return False
    return (len({t["seed"] for t in trials})==len(trials)
        and all(t.get("docking_required") or t.get('docking_contract') in ('goal-reach-v1','goal-reach-v2','goal-reach-v3','goal-reach-v4','goal-reach-v5','goal-reach-v6','goal-reach-v7','goal-reach-v8','goal-reach-v9','goal-reach-v10','goal-reach-v12') for t in trials)
        and all(t["scenario"].get("seed")==t["seed"] for t in trials)
        and all((t.get("recording") or {}).get("complete") is True for t in trials))
