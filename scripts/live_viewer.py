"""Independent real-time CPU preview of the learner's newest policy. It never trains, judges, promotes or writes a pointer.

Why: GPU rollouts, PPO updates and evidence recording used to share the one visible window, so it stuttered. Now the GPU job
(scripts/delivery_workflow.py) always runs headless and launches this ONE child: a single MuJoCo Warp CPU world through the existing
EpisodeEnv/runner/load_policy, Torch on 2 CPU threads, no CUDA, paced at the nominal 50 fps of the 50 Hz control loop. It shows
run/gui/live-policy.pt (a NONBOUNDARY snapshot: never model_N.pt, never a recovery, evidence or promotion source) on fresh full 2 m missions.

Only this window's close or its save-stop button is a human stop, and it is forwarded to the learner's control.json. The learner ending
(normally, for a repair or a promotion) ends this viewer without writing any stop.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
from loadshift_q.training_gate import SCHEMA,stamp,read_json,write_json,write_control

GUI="gui"  # run/gui: the snapshot, its version record, the viewer's own files and logs
POLICY="live-policy.pt";VERSION="live-policy.json";EXIT="viewer-exit.json";LOCK="viewer.lock"
STATUS="viewer-status.json";FRAME="gui-preview.png"  # in the run root, where the controller looks
PUBLISH_EVERY=25  # completed learner updates between snapshots (the learner also publishes one at startup)
FPS=50;CONTROL_DT=.02;HOLD_S=.2;THREADS=2  # nominal display rate of the 50 Hz control loop; seconds the finished mission stays up
POLL_STEPS=25;FRAME_AFTER=50;START_WAIT_S=120.  # control steps between file checks; steps before the startup frame; wait for the first snapshot
EPISODE_BASE=10**9  # preview episodes count from here, so their evaluation-split seeds never repeat a training or evidence seed
FINAL=("stopped","awaiting_correction","awaiting_stage_change","smoke_complete")  # states the learner leaves behind when it ends

def gui_dir(run):return Path(run)/GUI

# -- learner side: snapshot consumer helpers, launch and shutdown --

def read_live_policy(run):
    """(version record, file bytes) when the pair is consistent, else None. The record is written after the file and names its hash, so a
    pair caught mid-publish is skipped, never mixed."""
    gui=gui_dir(run);record=read_json(gui/VERSION)
    if not isinstance(record,dict) or not record.get("sha256"):return None
    try:data=(gui/POLICY).read_bytes()
    except OSError:return None
    return (record,data) if hashlib.sha256(data).hexdigest()==record["sha256"] else None

def alive(pid,created=None):
    """That exact process is running (the creation time keeps a recycled pid from counting)."""
    if not isinstance(pid,int) or isinstance(pid,bool):return False
    import psutil
    try:
        process=psutil.Process(pid)
        if created is not None and abs(process.create_time()-created)>2.:return False
        return process.is_running() and process.status()!=psutil.STATUS_ZOMBIE
    except psutil.Error:return False

def quote(value):
    return "'"+str(value).replace("'","''")+"'"

def launcher_command(run,parent_pid,parent_created=None,python=None,startup=3):
    """scripts/gui_learning.ps1 -Mode Detach: the viewer gets only its own two log files and a new process group; no pipe or job of the learner is inherited."""
    gui=gui_dir(run)
    arguments=[str(ROOT/"scripts/live_viewer.py"),"--run",str(Path(run).resolve()),"--parent-pid",str(parent_pid)]
    if parent_created:arguments+=["--parent-created",repr(parent_created)]
    script=("& "+quote(ROOT/"scripts/gui_learning.ps1")+" -Mode Detach -Program "+quote(python or sys.executable)+" -ProgramArguments "+",".join(map(quote,arguments))
        +" -StdoutLog "+quote(gui/"viewer.stdout.log")+" -StderrLog "+quote(gui/"viewer.stderr.log")+f" -StartupSeconds {startup}")
    return [shutil.which("powershell") or "powershell","-NoProfile","-ExecutionPolicy","Bypass","-Command",script]

def launch(run,parent_pid=None,runner=subprocess.run):
    """Start the one viewer of this run, or name the one already running. Raises RuntimeError when it dies inside the launcher's startup check."""
    run=Path(run);status=read_json(run/STATUS) or {}
    if alive(status.get("pid"),status.get("created")):return {"status":"already-running","pid":status["pid"]}
    gui_dir(run).mkdir(parents=True,exist_ok=True)
    try:(gui_dir(run)/EXIT).unlink()  # a leftover exit request would close the new viewer at once
    except OSError:pass
    import psutil
    pid=parent_pid or os.getpid()
    done=runner(launcher_command(run,pid,psutil.Process(pid).create_time()),capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=120)
    try:report=json.loads(done.stdout[done.stdout.index("{"):])
    except ValueError:raise RuntimeError(f"viewer launcher gave no result (exit {done.returncode}): {(done.stderr or done.stdout).strip()[-400:]}") from None
    if report.get("status")!="running":raise RuntimeError(f"viewer exited at once (code {report.get('exit_code')}): {report.get('stderr_tail','')[-400:]}")
    return report

def request_exit(run,wait=8.,sleep=time.sleep,clock=time.monotonic):
    """The learner is ending normally, for a repair or for a promotion: the viewer closes. This is NOT a stop request and writes nothing to
    control.json. Returns False when the viewer had to be terminated after `wait` seconds (only that process, matched by pid and creation time)."""
    run=Path(run)
    if not gui_dir(run).is_dir():return True  # no viewer was ever started for this run
    write_json(gui_dir(run)/EXIT,{"at":stamp(),"reason":"the learner ended","human_stop":False})
    status=read_json(run/STATUS) or {};pid,created=status.get("pid"),status.get("created");deadline=clock()+wait
    while alive(pid,created):
        if clock()>=deadline:
            import psutil
            try:psutil.Process(pid).terminate()
            except psutil.Error:pass
            write_json(run/STATUS,{**status,"state":"terminated","reason":"did not close within the learner's exit grace","updated_at":stamp()})
            return False
        sleep(.2)
    return True

# -- viewer side --

class Pacer:
    """Fixed-rate pacing on a monotonic clock: step n is due at start + n*dt. A step that runs late is never made up by a burst; far behind
    (after a map rebuild) it resynchronizes instead."""
    def __init__(self,dt=CONTROL_DT,clock=time.perf_counter,sleep=time.sleep,lag=.25):
        self.dt,self.clock,self.sleep,self.lag=dt,clock,sleep,lag;self.due=None;self.late=0

    def reset(self):self.due=None

    def wait(self,dt=None):
        now=self.clock()
        if self.due is None:self.due=now
        self.due+=dt or self.dt;delay=self.due-now
        if delay>0:self.sleep(delay)
        elif delay<-self.lag:self.due=now;self.late+=1

def hud_lines(shown):
    """What the panel states. The learner's count and the shown snapshot are two different numbers and are never merged; this world is not a training world."""
    def count(value):return "n/a" if value is None else str(value)
    learner,policy=shown.get("learner_updates"),shown.get("policy_updates")
    behind=f" ({learner-policy} updates behind)" if isinstance(learner,int) and isinstance(policy,int) and learner>policy else ""
    return [f"Learner (GPU, {count(shown.get('worlds'))} worlds): stage {count(shown.get('stage'))}, update {count(learner)} of this stage",
        f"Shown policy: snapshot v{count(shown.get('policy_version'))} from update {count(policy)}{behind}",
        f"This world: CPU physics, 1 fresh full 2 m mission, {count(shown.get('family'))}, seed {count(shown.get('seed'))}",
        "A preview: not a training world, not evidence"]

def preview_args(record):
    """The preview world: the learner's stage, mass and mission distance, one CPU world, never a training batch. It has the observation layout of the
    snapshot it shows: the 300 perceptive inputs for the current schema, the legacy 49 for a snapshot of an older learner."""
    return SimpleNamespace(gui=True,preview=True,device="cpu",num_envs=1,level=record["level"],cargo_mass=record["cargo_mass"],distance=record["mission_distance"],
        seed=record["master_seed"],episode_start=EPISODE_BASE,mode="preview",perception=record.get("schema")==SCHEMA)

class Status:
    """run/viewer-status.json: what the viewer is doing. Small, and rewritten at most every 2 s unless forced."""
    def __init__(self,run,parent_pid,clock=time.monotonic):
        import psutil
        me=psutil.Process();self.path=Path(run)/STATUS;self.clock=clock;self.last=-1e9
        self.fields={"schema":SCHEMA,"kind":"live-preview-status","state":"starting","pid":me.pid,"created":me.create_time(),"parent_pid":parent_pid,
            "started_at":stamp(),"device":"cpu","physics":"MuJoCo Warp CPU, 1 world, stable 5ms physics","nominal_fps":FPS,"nominal_control_hz":round(1/CONTROL_DT),"nonboundary":True}

    def update(self,force=False,**fields):
        self.fields.update(fields)
        if force or self.clock()-self.last>=2.:
            self.fields["updated_at"]=stamp();self.last=self.clock()
            try:write_json(self.path,self.fields)
            except OSError as exc:print(f"viewer-status not written: {exc}",file=sys.stderr,flush=True)

class Preview:
    """The preview loop around injected native pieces (`dw` is scripts/delivery_workflow.py), so every rule here runs on CPU without a simulator."""
    def __init__(self,dw,run,parent,status,pacer=None,sleep=time.sleep,clock=time.monotonic):
        self.dw=dw;self.root=Path(run);self.gui=gui_dir(run);self.parent=parent  # parent = (pid, creation time)
        self.status=status;self.pacer=pacer or Pacer();self.sleep=sleep;self.clock=clock
        self.env=self.runner=self.policy=None;self.version={};self.learner={};self.worlds=None
        self.steps=self.frame_step=0;self.frame_done=False;self.mark=clock()

    # why viewing ends
    def producer_ended(self):
        """Why the learner is gone or finished, else None. Reads the learner's state as a side effect (the panel shows its count)."""
        if (self.gui/EXIT).exists():return "exit-requested"
        if not alive(*self.parent):return "parent-exited"
        state=read_json(self.root/"state.json")
        if isinstance(state,dict):self.learner=state
        return "producer-finished" if self.learner.get("status") in FINAL else None

    def window_open(self):
        return any(viz.is_running() for viz in self.env.env.sim.visualizers)

    def human(self,reason):
        """Window close or save-stop: the user's stop, delivered to the learner unless it has already ended (a stop on a finished run would only
        make its later restart demand an explicit resume)."""
        if self.producer_ended() is None:write_control(self.root,"stop",source="live-preview",reason=reason)
        return reason

    def check(self,files=True):
        """Why viewing should end now, else None. The learner's own end comes first: closing our window for it is not a human stop."""
        if files:
            reason=self.producer_ended()
            if reason:return reason
        if self.env.env.stop_requested:return self.human("save-stop")
        if not self.window_open():return self.human("window-closed")
        return None

    # what is shown
    def shown(self):
        scenario=getattr(self.env,"scenario",None) or {}
        return {"worlds":self.worlds,"stage":self.learner.get("stage",self.version.get("stage")),"learner_updates":self.learner.get("completed_updates"),
            "policy_version":self.version.get("version"),"policy_updates":self.version.get("completed_updates"),"seed":scenario.get("seed"),"family":scenario.get("family")}

    def hud(self,*_):
        from imgui_bundle import imgui
        if imgui.collapsing_header("Live preview",imgui.TreeNodeFlags_.default_open):
            for line in hud_lines(self.shown()):imgui.text_wrapped(line)

    def install(self,record,data):
        """Load a verified snapshot through the pipeline's own load_policy, from a file this viewer owns: the learner may replace its file at any moment."""
        path=self.gui/".viewer-policy.pt";path.write_bytes(data)
        self.dw.load_policy(self.runner,path)
        self.policy=self.runner.get_inference_policy(self.env.device);self.version=record

    def adopt(self):
        """The newest consistent snapshot, applied between missions only. A bad read keeps the policy on screen."""
        found=read_live_policy(self.root)
        if found and found[0].get("version",0)>self.version.get("version",0):
            try:self.install(*found)
            except Exception as exc:self.status.update(policy_error=f"{type(exc).__name__}: {exc}")

    def capture(self):
        """The startup native frame for the controller; a failure is reported and retried next mission, never fatal."""
        try:
            self.dw.preview_frame(self.root);self.frame_done=True;self.status.update(force=True,first_frame=FRAME,frame_error=None)
        except Exception as exc:self.status.update(force=True,frame_error=f"{type(exc).__name__}: {exc}")

    def tick(self):
        self.steps+=1;self.frame_step+=1
        if self.frame_step==FRAME_AFTER and not self.frame_done:self.capture()
        if self.frame_step%POLL_STEPS==0:
            now=self.clock();rate=POLL_STEPS/max(now-self.mark,1e-6);self.mark=now
            self.status.update(state="running",measured_control_hz=round(rate,1),late_resyncs=self.pacer.late,episode=self.env.episode,**self.shown())

    # the loop
    def start(self):
        """Wait for the learner's first snapshot, then build the one CPU world, load the policy and add the panel. Returns a reason when there is nothing to show."""
        began=self.clock()
        while True:
            found=read_live_policy(self.root)
            if found:break
            reason=self.producer_ended()
            if reason:return reason
            if self.clock()-began>START_WAIT_S:raise TimeoutError("the learner published no live policy")
            self.sleep(.5)
        record,data=found
        self.env=self.dw.EpisodeEnv(preview_args(record),self.gui)
        self.env.env.camera_mode="follow"
        self.runner=self.dw.runner_for(self.env)
        self.install(record,data)
        if self.dw._shared_visualizer is None:raise RuntimeError("the preview needs the GL window and none was created")
        self.dw._shared_visualizer._viewer.register_ui_callback(self.hud,position="side")
        self.worlds=(read_json(self.root/"manifest.json") or {}).get("num_envs")
        self.status.update(force=True,state="running",**self.shown())
        return None

    def episode(self):
        """One fresh full mission with the newest snapshot. Returns why viewing ends, or None to show the next mission."""
        import torch
        self.adopt();self.frame_step=0;done=False
        with torch.inference_mode():
            for _ in range(self.dw.MISSION_STEPS):
                reason=self.check(files=self.steps%POLL_STEPS==0)
                if reason:return reason
                obs=self.env.get_observations()
                if not all(bool(torch.isfinite(value).all()) for value in obs.values()):
                    self.reset_invalid_world();return None
                try:result=self.env.step(self.policy(obs))
                except KeyboardInterrupt:return self.human("window-closed")  # EpisodeEnv.step raises it when the window was closed
                if not (bool(torch.isfinite(self.env.env.scene["robot"].data.root_link_pos_w.torch).all()) and bool(torch.isfinite(self.env.env.cargo_relative).all())):
                    self.reset_invalid_world();return None
                self.pacer.wait();self.tick()
                if bool(result[2][0]):done=True;break
        if not done:self.env.episode+=1  # a mission always ends in done; the seed still advances if it ever did not
        return self.hold()

    def reset_invalid_world(self):
        self.status.update(force=True,state="resetting",physics_reset_reason="nonfinite preview state")
        self.env.episode+=1;self.env.resume(self.env.suspend())
        self.pacer.reset();self.mark=self.clock()
        self.status.update(force=True,state="running",**self.shown())

    def hold(self):
        """The finished mission stays on screen for a moment, with the window and its button alive."""
        for _ in range(round(HOLD_S*FPS)):
            reason=self.check()
            if reason:return reason
            self.env.env.sim.render();self.pacer.wait(1/FPS)
        return None

    def next_world(self):
        """A fresh mission: the environment is rebuilt (new seed, new map on rough stages) and the clock resynchronized."""
        if self.env.cfg.level:
            self.env.resume(self.env.suspend())  # rough missions need fresh geometry; flat already resets natively
        self.pacer.reset();self.mark=self.clock()

    def run(self):
        while True:
            reason=self.episode()
            if reason:return reason
            self.next_world()

    def close(self):
        """Release the world and the one shared GL window, as the pipeline does at its own exit."""
        try:
            if self.env is not None:self.env.close()
        finally:self.dw.close_shared_viewer()

def execute(run,parent_pid,parent_created):
    """The viewer process: one per run (a lock), CPU only, and it ends with its learner."""
    from filelock import FileLock,Timeout
    run=Path(run);gui_dir(run).mkdir(parents=True,exist_ok=True)
    lock=FileLock(str(gui_dir(run)/LOCK))
    try:lock.acquire(timeout=0)
    except Timeout:print("a viewer already runs for this run",file=sys.stderr,flush=True);return 3
    status=Status(run,parent_pid);preview=None
    try:
        os.chdir(ROOT);os.environ.setdefault("PXR_WORK_THREAD_LIMIT","1")
        import torch
        torch.set_num_threads(THREADS)
        import warp as wp
        wp.config.enable_backward=False
        import delivery_workflow as dw
        native_cfg=dw.make_cfg
        def stable_preview_cfg(*args,**kwargs):
            cfg=native_cfg(*args,**kwargs)
            cfg.sim.dt=.005;cfg.decimation=4;cfg.sim.render_interval=4
            return cfg
        dw.make_cfg=stable_preview_cfg  # this CPU process only: match learner physics, never coarse-step a policy
        preview=Preview(dw,run,(parent_pid,parent_created),status)
        reason=preview.start() or preview.run()
        status.update(force=True,state="exited",reason=reason);print(f"viewer ended: {reason}",flush=True)
        return 0
    except BaseException as exc:
        status.update(force=True,state="failed",error=f"{type(exc).__name__}: {exc}",traceback=traceback.format_exc()[-3000:]);raise
    finally:
        try:
            if preview is not None:preview.close()
        except Exception as exc:print(f"viewer cleanup failed: {type(exc).__name__}: {exc}",file=sys.stderr,flush=True)
        lock.release()

def main(argv=None):
    raise SystemExit("CPU policy replay is disabled. Use delivery_workflow.py --gui for actual GPU batch state.")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True,help="The learner's run folder (its gui/live-policy.pt is what is shown)")
    p.add_argument("--parent-pid",type=int,required=True,help="The learner process; the viewer ends when it does")
    p.add_argument("--parent-created",type=float,help="Its creation time, so a recycled pid is not mistaken for it")
    args=p.parse_args(argv)
    # Before torch or warp load: this process can never take the GPU, and its CPU math stays on two threads.
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]=str(THREADS)
    return execute(args.run.resolve(),args.parent_pid,args.parent_created)

if __name__=="__main__":raise SystemExit(main())
