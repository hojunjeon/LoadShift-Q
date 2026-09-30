"""Train to absolute 500-update boundaries; freeze, record, review, then resume."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from loadshift_q.training_gate import SCHEMA,STAGE_COUNT,next_boundary,digest,write_json,combined_gate,convert_legacy_flat,promotion_gate,scenario_seed,needs_correction,exam_schedule

PRETRAINED_URL="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.0/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-Anymal-C-v0/checkpoint.pt"
_shared_visualizer=None

def unlocked_level():
    path=ROOT/"runs/delivery/curriculum-state.json"
    state=json.loads(path.read_text()) if path.exists() else {}
    return state.get("unlocked_level",0) if state.get("schema")==SCHEMA else 0

def scaled_rocks(difficulty,cfg):
    from terrain_cargo_reference_check import fixed_rock_field
    meshes,origin=fixed_rock_field(difficulty,cfg)
    peak=max(float(m.vertices[:,2].max()) for m in meshes[1:])
    for mesh in meshes[1:]:mesh.vertices[:,2]*=getattr(cfg,"rock_height",.2*difficulty)/peak
    return meshes,origin

def landing_terrain(difficulty,cfg):
    """Keep the randomized route, with a level ground patch for the final belly hold."""
    import numpy as np,trimesh
    route=cfg.route_cfg
    meshes,origin=route.function(difficulty,route)
    x,y=float(origin[0])+cfg.landing_distance,float(origin[1])
    ceiling=-float("inf")
    for mesh in meshes:
        triangles=mesh.vertices[mesh.faces]
        overlaps=(triangles[:,:,0].min(1)<x+.5)&(triangles[:,:,0].max(1)>x-.5)&(triangles[:,:,1].min(1)<y+.5)&(triangles[:,:,1].max(1)>y-.5)
        if overlaps.any():ceiling=max(ceiling,float(triangles[overlaps,:,2].max()))
    if not np.isfinite(ceiling):raise ValueError("Destination lies outside the generated terrain")
    meshes.append(trimesh.creation.box((1.,1.,.04),trimesh.transformations.translation_matrix((x,y,ceiling+.025))))
    return meshes,origin

def surface_height(vertices,faces,x,y):
    import numpy as np
    triangle=vertices[faces]
    a,b,c=triangle[:,0],triangle[:,1],triangle[:,2]
    denominator=(b[:,1]-c[:,1])*(a[:,0]-c[:,0])+(c[:,0]-b[:,0])*(a[:,1]-c[:,1])
    valid=np.abs(denominator)>1.e-10
    a,b,c,denominator=a[valid],b[valid],c[valid],denominator[valid]
    u=((b[:,1]-c[:,1])*(x-c[:,0])+(c[:,0]-b[:,0])*(y-c[:,1]))/denominator
    v=((c[:,1]-a[:,1])*(x-c[:,0])+(a[:,0]-c[:,0])*(y-c[:,1]))/denominator
    inside=(u>=-1.e-5)&(v>=-1.e-5)&(u+v<=1.00001)
    if not inside.any():raise ValueError("Goal lies outside terrain mesh")
    return float((u*a[:,2]+v*b[:,2]+(1-u-v)*c[:,2])[inside].max())

def setup():
    os.chdir(ROOT)
    os.environ.setdefault("PXR_WORK_THREAD_LIMIT","1")
    import warp as wp
    wp.config.enable_backward=False
    from build_asset import build_box
    source=next((ROOT/"vendor/assets").rglob("anymal_c.usd"))
    target=ROOT/"assets/generated/anymal_c_box.usda"
    from pxr import Usd
    existing=Usd.Stage.Open(str(target)) if target.exists() else None
    if not existing or not existing.GetPrimAtPath("/Robot/base/belly_pad"):
        existing=None
        build_box(source,target)
    pretrained=ROOT/"assets/pretrained/anymal-c-flat-official.pt"
    if not pretrained.exists():
        from urllib.request import urlretrieve
        pretrained.parent.mkdir(parents=True,exist_ok=True)
        urlretrieve(PRETRAINED_URL,pretrained)
    return pretrained

def make_cfg(args,seed,episode,record_dir=None,baseline=False):
    from loadshift_q.isaac.delivery import DeliveryCfg
    from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
    cfg=DeliveryCfg()
    cfg.seed=seed;cfg.level=args.level;cfg.gui_training=args.gui
    if args.level>0 and record_dir is None:
        replay_rng=random.Random(seed)
        if replay_rng.random()<.2:cfg.level=replay_rng.randrange(args.level)
    cfg.evaluation=record_dir is not None
    cfg.cargo_mass=0.001 if baseline else args.cargo_mass
    cfg.scene.cargo.spawn.mass_props.mass=cfg.cargo_mass
    if baseline:
        cfg.cargo_enabled=False
        cfg.docking_required=False
        cfg.observations.policy.dock_phase=None
        cfg.scene.belly_contact=None
        # Verify the source gait with the original unloaded robot, no added box mass.
        cfg.scene.robot.spawn.usd_path=str(next((ROOT/"vendor/assets").rglob("anymal_c.usd")))
        cfg.rewards.cargo_motion.weight=0.
        cfg.terminations.cargo_lost=None
    import copy
    cfg.sim.physics=copy.deepcopy(cfg.sim.physics.newton_mjwarp)
    cfg.sim.physics.solver_cfg.nconmax=300;cfg.sim.physics.solver_cfg.njmax=1000
    cfg.scene.num_envs=1
    cfg.scene.robot.actuators["legs"].armature=.01
    cfg.scene.env_spacing=8.
    cfg.mission_distance=args.distance
    # Level 0 stays flat. Each rough episode is a new collision mesh, not an atlas tile.
    if cfg.level:
        from isaaclab import terrains as t
        from isaaclab.utils import configclass
        @configclass
        class RocksCfg(t.SubTerrainBaseCfg):
            function=scaled_rocks
            rock_height: float=.02
        @configclass
        class LandingCfg(t.SubTerrainBaseCfg):
            function=landing_terrain
            route_cfg: t.SubTerrainBaseCfg=None
            landing_distance: float=2.
        import numpy as np,torch
        np.random.seed(seed);torch.manual_seed(seed)
        severity=(.02,.05,.09,.14,.18,.22,.26,.30)[cfg.level-1]
        rng=random.Random(seed)
        family=rng.choice(("slope","blocks","rocks") if cfg.level<3 else ("slope","blocks","rocks","stairs","rubble"))
        family=getattr(args,"validation_family",None) or family
        if family=="slope":
            variation=rng.uniform(.7,1.2)
            sub=t.HfPyramidSlopedTerrainCfg(slope_range=(severity/2*variation,severity*2*variation),platform_width=rng.uniform(.9,1.2))
        elif family=="blocks":sub=t.MeshRandomGridTerrainCfg(grid_width=.45,grid_height_range=(severity/2,severity),platform_width=1.)
        elif family=="stairs":sub=t.MeshPyramidStairsTerrainCfg(step_height_range=(severity/2,severity*rng.uniform(.8,1.2)),step_width=rng.uniform(.26,.36),platform_width=rng.uniform(.9,1.2))
        elif family=="rubble":
            from isaaclab.terrains.trimesh.utils import make_box
            sub=t.MeshRepeatedBoxesTerrainCfg(object_type=make_box,platform_width=1.,
                object_params_start=t.MeshRepeatedBoxesTerrainCfg.ObjectCfg(num_objects=25,height=severity/2,size=(.25,.18),max_yx_angle=10),
                object_params_end=t.MeshRepeatedBoxesTerrainCfg.ObjectCfg(num_objects=45,height=severity,size=(.4,.25),max_yx_angle=15))
        else:
            # Rocks are static convex proxies; no claims of granular disaster physics.
            sub=RocksCfg(rock_height=severity)
        sub.size=(8.,8.)
        if hasattr(sub,"horizontal_scale"):sub.horizontal_scale=.1
        if hasattr(sub,"vertical_scale"):sub.vertical_scale=.002
        sub=LandingCfg(route_cfg=sub,landing_distance=args.distance)
        cfg.scene.terrain.terrain_type="generator"
        cfg.scene.terrain.max_init_terrain_level=0
        cfg.scene.terrain.terrain_generator=t.TerrainGeneratorCfg(seed=seed,size=(8.,8.),num_rows=1,num_cols=1,
            use_cache=False,curriculum=False,horizontal_scale=.1,vertical_scale=.002,
            sub_terrains={family:sub},difficulty_range=(min(severity/.2,1.),min(severity/.2,1.)))
    if args.gui or record_dir:
        cfg.sim.visualizer_cfgs=[NewtonGLVisualizerCfg(headless=not args.gui,streaming_view=False,
            visible_env_indices=[0],randomly_sample_visible_envs=False,
            window_width=1280,window_height=720,enable_picking=False,
            eye=(4.,-4.,3.),lookat=(1.,0.,.5))]
    else: cfg.sim.visualizer_cfgs=[]
    if record_dir:
        from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
        cfg.video_recorders=[VideoRecorderCfg(source="visualizer:newton",output_dir=str(record_dir),
            video_length=1200,fps=25,frame_stride=2,output_filename_prefix="mission")]
    return cfg

class EpisodeEnv:
    """Single-env scene replacement preserves the OLD terminal transition and PPO state."""
    # ponytail: rebuild at episode boundaries is slow; batch independent worlds after reset correctness is measured.
    def __init__(self,args,folder,baseline=False,record_dir=None):
        self.args=args;self.folder=Path(folder);self.baseline=baseline;self.record_dir=record_dir
        self.episode=getattr(args,"episode_start",0);self.history=[];self.control=folder/"control.json"
        self.last_camera="overview";self.completed_updates=0
        self.open()

    def open(self):
        global _shared_visualizer
        from isaaclab.app import launch_simulation
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from loadshift_q.isaac.delivery import DeliveryEnv
        seed=scenario_seed(self.args.seed,self.episode,"evaluation" if self.record_dir else "train")
        cfg=make_cfg(self.args,seed,self.episode,self.record_dir,self.baseline)
        # Native NewtonGL.close deliberately leaves its GL viewer alive. Rebind one viewer instead of leaking a window/context every episode.
        if _shared_visualizer is not None:cfg.sim.visualizer_cfgs=[]
        self.context=launch_simulation(cfg,{"headless":not self.args.gui,"device":"cuda:0"})
        self.context.__enter__()
        self.env=DeliveryEnv(cfg)
        if _shared_visualizer is None and self.env.sim.visualizers:
            _shared_visualizer=self.env.sim.visualizers[0]
        elif _shared_visualizer is not None:
            from isaaclab_newton.physics.newton_manager import NewtonManager
            viz=_shared_visualizer
            viz._set_scene_data_provider(self.env.sim.get_scene_data_provider())
            viz._model=NewtonManager.get_model();viz._state=NewtonManager.get_state_0()
            viz._viewer.set_model(viz._model)
            viz._viewer._register_isaaclab_ui_callbacks()
            viz._viewer.set_visible_worlds([0])
            viz._viewer.picking_enabled=False
            viz._apply_model_visualization_options()
            self.env.sim.visualizers.append(viz)
            viz._viewer.register_ui_callback(self.env._ui,position="side")
        self.env.camera_mode=self.last_camera
        self.env.completed_updates=self.completed_updates
        self.wrapped=RslRlVecEnvWrapper(self.env)
        self.env.last_episode=None
        terrain_hash="flat-plane"
        if cfg.level:
            import numpy as np
            from pxr import UsdGeom
            mesh=UsdGeom.Mesh(self.env.sim.stage.GetPrimAtPath("/World/ground/terrain/mesh"))
            vertices=np.asarray(mesh.GetPointsAttr().Get(),dtype=np.float32)
            faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=np.int32)
            terrain_hash=hashlib.sha256(vertices.tobytes()+faces.tobytes()).hexdigest()
            goal=self.env.goal[0].tolist()
            self.env.goal[0,2]=surface_height(vertices,faces.reshape(-1,3),goal[0],goal[1])+.04
            self.env.goal_marker.visualize(self.env.goal)
        family=next(iter(cfg.scene.terrain.terrain_generator.sub_terrains)) if cfg.scene.terrain.terrain_generator else "flat"
        self.scenario={"episode":self.episode,"seed":cfg.seed,"level":cfg.level,"family":family,"terrain_sha256":terrain_hash}
        with (self.folder/"episodes.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(self.scenario)+"\n")
        self.num_envs=1;self.num_actions=self.wrapped.num_actions;self.device=self.wrapped.device
        self.max_episode_length=self.wrapped.max_episode_length;self.cfg=cfg

    @property
    def unwrapped(self): return self.env
    @property
    def episode_length_buf(self): return self.wrapped.episode_length_buf
    def get_observations(self): return self.wrapped.get_observations()
    def step(self,actions):
        result=self.wrapped.step(actions)
        if self.args.gui and not any(v.is_running() for v in self.env.sim.visualizers):
            raise KeyboardInterrupt("GUI window closed; preserve last completed PPO update")
        log=result[3].get("log",{})
        if "Metrics/success_rate" in log:
            log["Locomotion/velocity_tracking_rate"]=log.pop("Metrics/success_rate")
        if bool(result[2][0]):
            terminal=self.env.last_episode
            terminal.update(self.scenario)
            self.history.append(terminal)
            result[3]["log"]["Delivery/mission_success"]=float(terminal["arrived"] and not terminal["cargo_lost"])
            result[3]["log"]["Delivery/remaining_distance"]=terminal["distance"]
            if self.record_dir is None:
                reward=result[1].clone();dones=result[2].clone();extras=result[3].copy()
                self.last_camera=self.env.camera_mode
                stop=self.env.stop_requested
                self.close();self.episode+=1;self.open();self.env.stop_requested=stop
                result=(self.get_observations(),reward,dones,extras)
        return result
    def close(self):
        self.env.sim.visualizers.clear()
        self.env.close();self.context.__exit__(None,None,None)

def runner_for(env,folder=None,learning_rate=3.e-4):
    from rsl_rl.runners import OnPolicyRunner
    from loadshift_q.isaac.rsl_rl_cfg import LoadShiftQPPORunnerCfg
    from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg
    cfg=LoadShiftQPPORunnerCfg()
    cfg.actor.hidden_dims=cfg.critic.hidden_dims=[128,128,128]
    cfg.actor.obs_normalization=cfg.critic.obs_normalization=False
    cfg.algorithm.learning_rate=learning_rate
    from importlib.metadata import version
    cfg=handle_deprecated_rsl_rl_cfg(cfg,version("rsl-rl-lib")).to_dict()
    return OnPolicyRunner(env,cfg,log_dir=str(folder) if folder else None,device=env.device)

def load_policy(runner,path,pretrained=False):
    import torch
    saved=torch.load(path,map_location=runner.device,weights_only=True)
    if pretrained:
        saved=convert_legacy_flat(saved,docking=runner.env.unwrapped.cfg.docking_required)
        runner.alg.load(saved,{"actor":True,"critic":True,"iteration":False},strict=True)
        runner.current_learning_iteration=0
    else:
        if saved.get("infos",{}).get("schema")!=SCHEMA:raise ValueError("Delivery checkpoint schema mismatch")
        runner.load(str(path))
    return saved

def evaluate(args,checkpoint,folder,pretrained=False,baseline=False):
    import torch
    from checkpoint_workflow import prepare_hidden_gl
    if not args.gui:prepare_hidden_gl()
    trials=[]
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    completed=(saved.get("infos") or {}).get("completed_updates",0)
    schedule=[(None,0)]*3 if baseline else exam_schedule(args.level)
    seed_base=int.from_bytes(hashlib.sha256(("belly-exam:"+digest(checkpoint)+str(args.seed)+str(completed)).encode()).digest()[:4],"little")
    for index,(round_index,level) in enumerate(schedule):
        local=argparse.Namespace(**vars(args));local.seed=(seed_base+index)%2**31;local.level=level
        trial=folder/f"trial-{index}";trial.mkdir(parents=True,exist_ok=False)
        env=EpisodeEnv(local,trial,baseline=baseline,record_dir=trial)
        try:
            runner=runner_for(env);load_policy(runner,checkpoint,pretrained)
            policy=runner.get_inference_policy(env.device)
            rows=[];env.env.camera_mode="overview"
            with torch.inference_mode():
                for step in range(1200):
                    obs=env.get_observations(); result=env.step(policy(obs))
                    snapshot=env.history[-1] if bool(result[2][0]) else env.env.snapshot()
                    rows.append(snapshot)
                    # Capture multiple views at fixed times, including failures.
                    env.env.camera_mode="follow" if snapshot.get("dock_phase") in ("lower","hold","done") else ("overview","follow","cargo")[min(step//350,2)]
                    env.env._camera()
                    if bool(result[2][0]): break
            outcome=rows[-1]
            video=trial/"mission_0000.mp4"
            seed=env.scenario["seed"]
            record={"seed":seed,"round":round_index,
                "success":outcome["arrived"] and not outcome.get("unsafe_body_contact",False) and (baseline or not outcome["cargo_lost"]),
                "fall":outcome.get("unsafe_body_contact",False) or max(abs(outcome["roll_deg"]),abs(outcome["pitch_deg"]))>45,
                "cargo_loss":False if baseline else outcome["cargo_lost"],"final_distance":outcome["distance"],
                "max_tilt_deg":max(max(abs(r["roll_deg"]),abs(r["pitch_deg"])) for r in rows),
                "duration_s":(step+1)*.02,"video":str(video.resolve()),"scenario":env.scenario}
            record.update({key:outcome[key] for key in ("docking_required","docking_verified","hold_s","touchdown_speed")})
            write_json(trial/"timeseries.json",rows)
            record["timeseries"]=str((trial/"timeseries.json").resolve())
            record["timeseries_sha256"]=digest(trial/"timeseries.json")
        finally:env.close()
        if not video.is_file():raise RuntimeError("Evaluation video missing")
        video=annotate_video(video,rows,checkpoint,level,seed)
        record["video"]=str(video.resolve())
        # Publish sampled frames for Codex visual review; video remains the authoritative clip.
        import imageio.v2 as imageio
        reader=imageio.get_reader(video)
        total=reader.count_frames()
        for frame in sorted(set(range(0,total,25))|{total-1}):imageio.imwrite(trial/f"frame-{frame:04d}.png",reader.get_data(frame))
        reader.close()
        record["video_sha256"]=digest(video)
        trials.append(record)
    report={"schema":SCHEMA,"checkpoint":str(Path(checkpoint).resolve()),"checkpoint_sha256":digest(checkpoint),
        "level":args.level,"baseline":baseline,"trials":trials,"cargo_mass":args.cargo_mass,"mission_distance":args.distance,"master_seed":args.seed,
        "completed_updates":completed,
        "gate_scope":"baseline-gait" if baseline else ("boundary-promotion" if completed>0 and completed%500==0 else "diagnostic")}
    report["evaluation_sha256"]=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()
    write_json(folder/"evaluation.json",report)
    write_json(folder/"visual-review.json",{"checkpoint_sha256":report["checkpoint_sha256"],"evaluation_sha256":report["evaluation_sha256"],
        "verdict":"pending","reviewer":"","evidence":[],"criteria":["goal-directed walking","supported stop before lowering","controlled leg folding and gentle belly touchdown inside circle","cargo retention","stable belly contact for 1s"],
        "required":"Review full success/failure clips and synchronized timeseries; never approve on metrics alone"})
    return report

def annotate_video(video,rows,checkpoint,level,seed):
    """Label renderer frames with their synchronized state; preserve the raw recorder clip."""
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from moviepy.editor import VideoFileClip
    try:font=ImageFont.truetype("C:/Windows/Fonts/consola.ttf",19)
    except OSError:font=ImageFont.load_default()
    def label(get_frame,t):
        frame=Image.fromarray(get_frame(t));draw=ImageDraw.Draw(frame)
        state=rows[min(int(t/.02),len(rows)-1)]
        draw.rectangle((0,0,frame.width,76),fill=(15,20,28))
        draw.text((12,6),f"{Path(checkpoint).name} | Stage {level+1} | {state.get('dock_phase','gait')} | seed {seed} | {t:.2f}s | goal {state['distance']:.2f}m",font=font,fill="white")
        draw.text((12,29),"GREEN = commanded velocity   BLUE = actual velocity   YELLOW = destination",font=font,fill="white")
        draw.text((12,52),f"Roll {state['roll_deg']:.1f} Pitch {state['pitch_deg']:.1f} | Cargo XYZ "+str([round(v,3) for v in state['cargo_relative']]),font=font,fill="white")
        return np.asarray(frame)
    target=video.with_name("mission-labeled.mp4")
    with VideoFileClip(str(video)) as clip:
        labeled=clip.fl(label)
        labeled.write_videofile(str(target),codec="libx264",audio=False,logger=None)
        labeled.close()
    return target

def train(args,folder,checkpoint,pretrained=False):
    import torch
    from rsl_rl.utils import check_nan
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if getattr(args,"episode_start",None) is None:
        args.episode_start=0 if pretrained else saved["infos"].get("next_episode",0)
    write_json(ROOT/"runs/delivery/active-run.json",{"schema":SCHEMA,"run":str(folder.resolve()),"pid":os.getpid(),"level":args.level})
    env=EpisodeEnv(args,folder)
    try:
        write_json(folder/"manifest.json",{"schema":SCHEMA,"controller":"PPO initialized from reviewed ANYmal C gait",
            "physics":"Newton/MJWarp","physics_dt":.005,"control_dt":.02,"num_envs":1,"level":args.level,
            "mass":args.cargo_mass,"mission_distance":args.distance,"source_checkpoint_sha256":digest(checkpoint),
            "actor_observations":"48 legacy flat inputs + dock phase, simulator base velocity; B0 transfer, not sensor-only Proposed",
            "code_sha256":{str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),ROOT/"src/loadshift_q/isaac/delivery.py",ROOT/"src/loadshift_q/docking.py",ROOT/"src/loadshift_q/training_gate.py")}})
        runner=runner_for(env,folder,args.learning_rate);load_policy(runner,checkpoint,pretrained)
        if args.start_completed is not None:
            runner.current_learning_iteration=args.start_completed
        if args.mode in ("correct","continue"):
            runner.alg.learning_rate=args.learning_rate
            for group in runner.alg.optimizer.param_groups:group["lr"]=args.learning_rate
        source_hash=digest(checkpoint)
        runner.logger.init_logging_writer()
        completed=runner.current_learning_iteration
        boundary=next_boundary(completed)
        runner.alg.train_mode();obs=env.get_observations()
        limit=min(boundary,completed+args.smoke_updates) if args.smoke_updates else boundary
        import copy
        safe_state=copy.deepcopy(runner.alg.save())
        stop_reason=None
        try:
            while completed<limit:
                start=time.monotonic()
                with torch.inference_mode():
                    for _ in range(runner.cfg["num_steps_per_env"]):
                        actions=runner.alg.act(obs)
                        obs,reward,dones,extras=env.step(actions)
                        check_nan(obs,reward,dones)
                        runner.alg.process_env_step(obs,reward,dones,extras)
                        runner.logger.process_env_step(reward,dones,extras,None)
                    collected=time.monotonic()-start
                    runner.alg.compute_returns(obs)
                start=time.monotonic();loss=runner.alg.update();learned=time.monotonic()-start
                if not all(bool(torch.isfinite(p).all()) for p in runner.alg.actor.parameters()):raise ValueError("Nonfinite actor weights")
                completed+=1;runner.current_learning_iteration=completed
                safe_state=copy.deepcopy(runner.alg.save())
                runner.logger.log(it=completed,start_it=0,total_it=boundary,collect_time=collected,learn_time=learned,
                    loss_dict=loss,learning_rate=runner.alg.learning_rate,action_std=runner.alg.get_policy().output_std,
                    rnd_weight=None)
                env.completed_updates=env.env.completed_updates=completed
                print(json.dumps({"completed_updates":completed,"boundary":boundary,"loss":loss}),flush=True)
                write_json(folder/"state.json",{"status":"training","completed_updates":completed,"next_boundary":boundary,"schema":SCHEMA})
                request=json.loads(env.control.read_text()) if env.control.exists() else {}
                stop_reason=needs_correction(env.history)
                if env.env.stop_requested or request.get("action")=="stop":stop_reason="User requested safe stop"
                if stop_reason:break
        except (KeyboardInterrupt,ValueError,RuntimeError) as exc:
            stop_reason=f"Interrupted/error: {type(exc).__name__}: {exc}"
            runner.alg.load(safe_state,{"actor":True,"critic":True,"optimizer":True},strict=True)
            runner.current_learning_iteration=completed
        name=f"model_{completed}.pt" if completed>0 and completed%500==0 else f"interrupt_{completed}.pt"
        checkpoint=folder/name
        runner.save(str(checkpoint),infos={"schema":SCHEMA,"completed_updates":completed,"level":args.level,
            "recovery_attempts":args.recovery_attempts,
            "cargo_mass":args.cargo_mass,"mission_distance":args.distance,"next_episode":env.episode+1,
            "master_seed":args.seed,
            "asset_sha256":digest(ROOT/"assets/generated/anymal_c_box.usda"),"source_checkpoint_sha256":source_hash})
        runner.logger.stop_logging_writer()
        write_json(folder/"training-episodes.json",env.history)
        write_json(folder/"lineage.json",{"source_checkpoint":str(args.checkpoint or ROOT/"assets/pretrained/anymal-c-flat-official.pt"),
            "source_sha256":source_hash,"completed_updates":completed,"level":args.level,"learning_rate":args.learning_rate,"operation":args.mode})
        write_json(folder/"state.json",{"status":"awaiting_evaluation" if completed>0 and completed%500==0 else "stopped",
            "completed_updates":completed,"checkpoint":str(checkpoint.resolve()),"stop_reason":stop_reason,"schema":SCHEMA,
            "level":args.level,"recovery_attempts":args.recovery_attempts})
        return checkpoint,completed
    finally:env.close()

def _main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","evaluate","baseline","review","stop","resume","continue","correct","promote"))
    p.add_argument("--run",type=Path,default=ROOT/"runs/delivery"/time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--gui",action="store_true")
    p.add_argument("--seed",type=int,default=20260930)
    p.add_argument("--level",type=int,choices=range(STAGE_COUNT),help="Internal 0..8; user-facing stages are 1..9")
    p.add_argument("--stage",type=int,choices=range(1,STAGE_COUNT+1),help="User-facing static terrain difficulty 1..9")
    p.add_argument("--cargo-mass",type=float,default=8.)
    p.add_argument("--distance",type=float,default=2.)
    p.add_argument("--smoke-updates",type=int,default=0,help="Verification only; never reported as a 500 boundary")
    p.add_argument("--learning-rate",type=float,default=3.e-4)
    p.add_argument("--validation",action="store_true",help="Compatibility alias; evaluations always run two complete stage sweeps")
    args=p.parse_args();args.run=args.run.resolve();args.run.mkdir(parents=True,exist_ok=True)
    args.start_completed=None
    args.recovery_attempts=0
    args.episode_start=None
    requested_level=args.level is not None or args.stage is not None
    if args.stage is not None and args.level is not None and args.stage!=args.level+1:p.error("stage and level disagree")
    args.level=args.stage-1 if args.stage is not None else (args.level or 0)
    if args.mode=="train" and (args.run/"state.json").exists():p.error("Run already contains state; use resume/correct or a fresh run")
    if not (0<args.cargo_mass<float('inf') and 0<args.distance<float('inf') and 0<args.learning_rate<=.001) or args.smoke_updates<0:p.error("finite positive mass/distance and learning rate <=0.001 required")
    if args.mode=="stop":write_json(args.run/"control.json",{"action":"stop"});return
    if args.mode in ("review","promote"):
        report=json.loads((args.run/"evaluation.json").read_text());review=json.loads((args.run/"visual-review.json").read_text())
        passed=combined_gate(report,review) if report.get("baseline") else promotion_gate(report,review)
        checkpoint=Path(report["checkpoint"])
        if not checkpoint.is_file() or digest(checkpoint)!=report["checkpoint_sha256"]:passed=False
        if passed and not report.get("baseline"):
            import torch
            infos=torch.load(checkpoint,map_location="cpu",weights_only=True).get("infos") or {}
            passed=infos.get("schema")==SCHEMA and infos.get("completed_updates")==report["completed_updates"] and infos.get("level")==report["level"]
        write_json(args.run/"gate.json",{"passed":passed,"checkpoint_sha256":report["checkpoint_sha256"],"evaluation_sha256":report["evaluation_sha256"],"review":review})
        if args.mode=="promote":
            if not passed:p.error("At a 500 boundary, stages 1..current must all dock successfully twice with video+metrics")
            if report["level"]>=STAGE_COUNT-1:p.error("Final implemented terrain stage; further tasks remain locked")
            curriculum=ROOT/"runs/delivery/curriculum-state.json"
            unlocked=unlocked_level()
            if report["level"]>unlocked:p.error("Cannot skip a locked stage")
            write_json(curriculum,{"schema":SCHEMA,"unlocked_level":max(unlocked,report["level"]+1),"source_checkpoint_sha256":report["checkpoint_sha256"],"completed_updates":report["completed_updates"]})
        print(json.dumps({"passed":passed}));return
    if args.level>0 and args.mode in ("train","resume","continue","correct"):
        curriculum=ROOT/"runs/delivery/curriculum-state.json"
        unlocked=unlocked_level()
        if args.level>unlocked:p.error("This terrain difficulty is locked; promotion evidence is required")
    from filelock import FileLock,Timeout
    gpu_lock=FileLock(str(ROOT/"runs/delivery/gpu.lock"))
    try:gpu_lock.acquire(timeout=0)
    except Timeout:p.error("Another delivery GPU run is active; wait for its checkpoint/evaluation")
    pretrained=setup()
    if args.mode=="baseline":
        evaluate(args,pretrained,args.run,True,True)
        write_json(ROOT/"runs/delivery/baseline-reference.json",{"run":str(args.run)})
        return
    if args.mode=="evaluate":
        if not args.checkpoint:p.error("evaluate requires --checkpoint")
        import torch
        infos=torch.load(args.checkpoint,map_location="cpu",weights_only=True).get("infos") or {}
        if not requested_level:args.level=infos.get("level",0)
        args.cargo_mass=infos.get("cargo_mass",args.cargo_mass)
        args.distance=infos.get("mission_distance",args.distance)
        evaluate(args,args.checkpoint,args.run);return
    if args.mode=="resume":
        gate=json.loads((args.run/"gate.json").read_text())
        report=json.loads((args.run/"evaluation.json").read_text());review=json.loads((args.run/"visual-review.json").read_text())
        if not gate.get("passed") or not promotion_gate(report,review):p.error("Two full stage sweeps and belly-docking video+metrics gate have not passed")
        args.checkpoint=Path(report["checkpoint"])
        if digest(args.checkpoint)!=report["checkpoint_sha256"]:p.error("Reviewed checkpoint changed")
        if requested_level and args.level>report["level"]+1:p.error("Resume can advance at most one difficulty")
        if not requested_level:
            curriculum=ROOT/"runs/delivery/curriculum-state.json"
            unlocked=unlocked_level()
            args.level=min(unlocked,report["level"]+1)
        args.cargo_mass=report.get("cargo_mass",8.)
        args.distance=report.get("mission_distance",2.)
        args.seed=report.get("master_seed",args.seed)
        args.run=args.run/f"next-{next_boundary(report['completed_updates'])}"
        args.run.mkdir(exist_ok=False)
    if args.mode=="continue":
        report=json.loads((args.run/"evaluation.json").read_text());review=json.loads((args.run/"visual-review.json").read_text())
        if report.get("schema")!=SCHEMA or report.get("gate_scope")!="boundary-promotion":p.error("Remedial learning requires a current-schema boundary exam")
        if review.get("verdict")!="fail" or combined_gate(report,review):p.error("Record an evidenced failed review before remedial learning")
        if review.get("checkpoint_sha256")!=report["checkpoint_sha256"] or review.get("evaluation_sha256")!=report["evaluation_sha256"] or not review.get("reviewer") or not review.get("evidence"):p.error("Failed review evidence/hash is missing")
        content={k:v for k,v in report.items() if k!="evaluation_sha256"}
        if hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()!=report["evaluation_sha256"]:p.error("Failed exam report changed")
        args.checkpoint=Path(report["checkpoint"])
        if digest(args.checkpoint)!=report["checkpoint_sha256"]:p.error("Examined checkpoint changed")
        import torch
        infos=torch.load(args.checkpoint,map_location="cpu",weights_only=True)["infos"]
        if infos["completed_updates"]!=report["completed_updates"] or infos["level"]!=report["level"]:p.error("Exam count/level does not match checkpoint")
        args.recovery_attempts=infos.get("recovery_attempts",0)+1
        if args.recovery_attempts>2:p.error("Two remedial blocks used; stop and diagnose")
        if requested_level and args.level!=report["level"]:p.error("Failed exam cannot advance difficulty")
        args.level=report["level"];args.cargo_mass=infos["cargo_mass"];args.distance=infos["mission_distance"]
        args.seed=infos.get("master_seed",args.seed)
        args.run=args.run/f"remedy-{next_boundary(infos['completed_updates'])}";args.run.mkdir(exist_ok=False)
    if args.mode=="correct":
        if not args.checkpoint:p.error("correct requires an approved rollback --checkpoint")
        state=json.loads((args.run/"state.json").read_text())
        import torch
        failed_checkpoint=Path(state.get("checkpoint",""))
        failed_infos=torch.load(failed_checkpoint,map_location="cpu",weights_only=True).get("infos") or {} if failed_checkpoint.is_file() else {}
        args.episode_start=failed_infos.get("next_episode",0)
        args.cargo_mass=failed_infos.get("cargo_mass",args.cargo_mass);args.distance=failed_infos.get("mission_distance",args.distance)
        args.seed=failed_infos.get("master_seed",args.seed)
        args.recovery_attempts=state.get("recovery_attempts",0)+1
        if args.recovery_attempts>2:p.error("Two remedial blocks used; stop and diagnose")
        if not requested_level:args.level=state.get("level",0)
        if len(list(args.run.glob("correction-*")))>=2:p.error("Two correction attempts used; stop and diagnose before further training")
        approved=False
        for gate_file in (ROOT/"runs/delivery").rglob("gate.json"):
            gate=json.loads(gate_file.read_text())
            report_path=gate_file.parent/"evaluation.json"
            review_path=gate_file.parent/"visual-review.json"
            if report_path.exists() and review_path.exists():
                report=json.loads(report_path.read_text());review=json.loads(review_path.read_text())
                valid=combined_gate(report,review) if report.get("baseline") else promotion_gate(report,review)
                if gate.get("passed") and valid and report["checkpoint_sha256"]==digest(args.checkpoint):approved=True
        if not approved:p.error("Rollback checkpoint has no passing video+metrics gate")
        args.start_completed=int(state["completed_updates"])
        args.run=args.run/f"correction-{time.strftime('%H%M%S')}"
        args.run.mkdir(exist_ok=False)
    if args.mode=="train" and args.checkpoint and not args.smoke_updates:
        import torch
        saved=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
        count=(saved.get("infos") or {}).get("completed_updates",0)
        if digest(args.checkpoint)!=digest(pretrained) and (count<=0 or count%500):p.error("Unreviewed intermediate checkpoint; use an approved rollback with correct")
        if count>0 and count%500==0:
            source_run=args.checkpoint.parent
            report=json.loads((source_run/"evaluation.json").read_text())
            review=json.loads((source_run/"visual-review.json").read_text())
            if not promotion_gate(report,review) or digest(args.checkpoint)!=report["checkpoint_sha256"]:
                p.error("Boundary checkpoint has not passed visual+numerical evaluation")
    if args.checkpoint is None:
        # A failed/unreviewed source transfer must not silently fall back to random initialization.
        reference=ROOT/"runs/delivery/baseline-reference.json"
        baseline=Path(json.loads(reference.read_text())["run"]) if reference.exists() else ROOT/"runs/delivery"/time.strftime("baseline-%Y%m%d-%H%M%S")
        if not (baseline/"evaluation.json").exists():
            evaluate(args,pretrained,baseline,True,True)
            write_json(reference,{"run":str(baseline)})
        report=json.loads((baseline/"evaluation.json").read_text());review=json.loads((baseline/"visual-review.json").read_text())
        if not combined_gate(report,review):p.error("Pretrained baseline must pass video+metrics first; see runs/delivery/baseline")
    source=args.checkpoint or pretrained
    checkpoint,completed=train(args,args.run,source,digest(source)==digest(pretrained))
    if completed>0 and completed%500==0:
        write_json(ROOT/"runs/delivery/active-run.json",{"schema":SCHEMA,"run":str(args.run),"evaluation":str(args.run),"pid":os.getpid(),"level":args.level})
        evaluate(args,checkpoint,args.run)
        write_json(args.run/"state.json",{"status":"awaiting_visual_review","completed_updates":completed,"checkpoint":str(checkpoint),"evaluation":str(args.run),"schema":SCHEMA,
            "level":args.level,"recovery_attempts":args.recovery_attempts})

def main():
    global _shared_visualizer
    try:
        return _main()
    finally:
        # Close the shared GL window once, while Python callbacks still exist.
        if _shared_visualizer is not None:
            viewer=_shared_visualizer._viewer
            _shared_visualizer=None
            if viewer is not None:viewer.close()

if __name__=="__main__":main()
