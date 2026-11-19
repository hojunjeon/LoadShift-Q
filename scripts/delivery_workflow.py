"""Continuous stage-local PPO training; every stage-local 500n updates freeze model_N.pt and record evidence. Never judges or promotes."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import stat
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import live_viewer
from loadshift_q.docking import BELLY_CLEARANCE_MAX,DOCKING_CONTRACT
from loadshift_q.runtime_pacing import GpuPacer
from loadshift_q.run_paths import resolve_path, execution_path, run_root, stage_root, boundary_root, certified_checkpoint, log_root
from loadshift_q.training_gate import (SCHEMA,PIPELINE,STAGE_COUNT,FRAME_SIZE,CURRENT_STAGE,FULL_SWEEP,Schedule,EvidenceJob,EvidenceQueue,
    digest,optional_digest,write_json,read_json,write_control,combined_gate,convert_legacy_flat,promotion_gate,scenario_seed,training_signal,
    recovery_metadata,stage_counter,mission_schedule,evidence_seeds,gate_scope,drain_evidence,write_ready,verify_frozen_evidence,locate_checkpoint,
    scan_evidence,promotion_request,descends,stage_handoff,stage_entry,replace,stamp,jsonable,gate_assessment,
    human_stop,stamp_user_stop,unlock_level,curriculum_with_pending,curriculum_committed,same_stage_descendants,newest_same_stage_run,lineage_runs,pending_evidence,
    combined_latest,run_has_progress,handoff_consumer,mark_consumed,session_name)
from loadshift_q.training_gate import LEGACY_SCHEMA,SCHEMAS,OBSERVATION_LAYOUT,LEGACY_LAYOUT,ACTOR_INPUTS,LEGACY_ACTOR_INPUTS,expand_policy_inputs
from loadshift_q.training_gate import SUPPORTED_SCHEMAS
from loadshift_q import goal_reach, training_tree

PRETRAINED_URL="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.0/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-Anymal-C-v0/checkpoint.pt"
_shared_visualizer=None
PROFILE=ROOT/"configs/gui_learning.json"
CODE_FILES=("scripts/delivery_workflow.py","src/loadshift_q/isaac/delivery.py","src/loadshift_q/docking.py","src/loadshift_q/training_gate.py","scripts/build_asset.py",
    "src/loadshift_q/terrain_lookup.py","src/loadshift_q/terrain_visual.py","src/loadshift_q/mixed_terrain.py","src/loadshift_q/isolated_terrain.py","src/loadshift_q/review_events.py","scripts/live_viewer.py","src/loadshift_q/mission_speed.py","src/loadshift_q/glass_visual.py","src/loadshift_q/goals.py","src/loadshift_q/runtime_pacing.py","src/loadshift_q/run_paths.py","src/loadshift_q/telemetry.py","src/loadshift_q/height_map.py")
MISSION_STEPS=1200
# A rough training batch shares at most 23x23 sub-terrains (~15 worlds per tile at 8192). Separate Newton worlds never collide, the
# batch already shares one spawn yaw and goal heading, and every rebuild draws fresh tiles. One tile per world (8281 tiles, ~18.5M
# rock triangles, 16 min of CPU generation) filled the 8 GB GPU and stalled stage 2 at update 3 on 2026-10-02.
ROUGH_TILE_GRID=23
# A durable policy+optimizer file every 50 completed updates. Boundaries (500n) and stop/repair saves alone let an OS restart or
# power loss erase hundreds of updates (2026-10-07 app restart 256, 2026-10-08 Windows update 214).
AUTOSAVE_INTERVAL=50
# Worker processes that build a rough batch's tiles while the env starts (the learner itself keeps one core busy; leave a few for the OS
# and the GUI). Measured 2026-10-03: one stage-2 tile takes ~180 ms, so 529 tiles cost ~95 s of each ~150 s rebuild on one core.
# Terrain tile workers. LOADSHIFT_TILE_WORKERS lowers CPU load (quiet power mode); tiles depend only on their seeds, not on the count.
TILE_WORKERS=int(os.environ.get("LOADSHIFT_TILE_WORKERS") or 0) or max(1,min(14,(os.cpu_count() or 2)-4))
_tile_pool=None
SPEED_KEYS=("approach_time_s","approach_deadline_s","speed_verified")  # the stage speed budget the physics reports with every snapshot
VIEWER_MODES=("train","continue","correct","resume")  # the runs --gui gives an independent CPU preview

def goal_task(args):return getattr(args,'task','delivery')==goal_reach.TASK
def schema_for(args):return goal_reach.SCHEMA if goal_task(args) else SCHEMA
def layout_for(args):return goal_reach.LAYOUT if goal_task(args) else OBSERVATION_LAYOUT
def contract_for(args):return goal_reach.CONTRACT if goal_task(args) else DOCKING_CONTRACT
def near_recovery_training(args):
    return goal_task(args) and goal_reach.APPROACH_SKILL and getattr(args,"level",0)>=7

def strategy_for(args):
    from loadshift_q.learning_strategy import TRANSITION_FRACTION, strategy_metadata
    if not goal_task(args):return strategy_metadata(getattr(args,"learning_strategy",None)=="phase-bridge-v1")
    practice=near_recovery_training(args)
    share=TRANSITION_FRACTION if practice else 0.
    return dict(version=goal_reach.TASK,goal0m_fraction=0.,transition_fraction=share,
                transition_distances=list(goal_reach.NEAR_RECOVERY_DISTANCES) if practice else [],full_mission_fraction=1.-share)
def task_fields(args,completed=0,evaluation=False):
    """New-task metadata only; delivery records retain their existing keys (2026-10-11)."""
    if not goal_task(args):return {}
    return dict(task=goal_reach.TASK,schema=goal_reach.SCHEMA,observation_layout=goal_reach.LAYOUT,docking_contract=goal_reach.CONTRACT,
                terrain_contract=goal_reach.TERRAIN,alpha=goal_reach.alpha(completed,evaluation,args.level),critic_warmup=not evaluation and completed<100 and args.level==0,
                hardware_profile_change={'from_num_envs':12288,'to_num_envs':goal_reach.NUM_ENVS,'reason':'701 shared policy + 17 privileged rollout inputs'
                                         +('; onboard perception: 5120 worlds keep VRAM at 6.4 GB (8192 exceeded 8 GB, 2026-10-26)' if goal_reach.ONBOARD_PERCEPTION else '')})

def task_profile(args):
    global _GOAL_FIXED
    fixed=provenance()
    if not goal_task(args):return fixed
    if _GOAL_FIXED is None or _GOAL_FIXED[0] is not fixed:
        profile={**fixed['profile'],'num_envs':goal_reach.NUM_ENVS,'learning_rate':goal_reach.LEARNING_RATE}  # 2026-11-03: trainlog 128
        extra={name:optional_digest(ROOT/name) for name in GOAL_CODE_FILES}
        _GOAL_FIXED=(fixed,{**fixed,'code':{**fixed['code'],**extra},'profile':profile,'profile_sha256':hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()})
    return _GOAL_FIXED[1]

GOAL_CODE_FILES=('src/loadshift_q/goal_reach.py','src/loadshift_q/geodesic.py','src/loadshift_q/goal_terrain.py','src/loadshift_q/isaac/goal_reach.py',
                 'src/loadshift_q/promotion_rule.py','src/loadshift_q/gate_calibration.py','src/loadshift_q/criteria.json','scripts/gate_calibration.py',
                 'src/loadshift_q/route_field.py','src/loadshift_q/foothold_plan.py','src/loadshift_q/learning_strategy.py')  # 2026-10-28: planned stepping
_GOAL_FIXED=None

def select_task(args,infos=None):
    """Resolve a saved task before any setup or run creation (2026-10-11)."""
    args.task=goal_reach.resolve_task(getattr(args,'task',None),infos)
    return args.task

def speed_ok(snapshot):
    """The one arrival test beside `arrived`: the stage speed budget must hold when the physics reported one (older snapshots carry none)."""
    return snapshot.get("speed_verified",True) is not False

def curriculum_path(args=None):return ROOT/'runs/delivery'/('goal-reach-curriculum-state.json' if goal_task(args) else 'curriculum-state.json')
def unlocked_level(args=None):
    return unlock_level(read_json(curriculum_path(args)))
def task_unlocked(args):return unlocked_level(args) if goal_task(args) else unlocked_level()

def perceptive(args,baseline=False):
    """Whether a world uses the 300-input perceptive layout. The training modes ask for it (args.perception, set in _main), evaluation follows
    each checkpoint's schema, and the unloaded gait baseline and every caller that does not say so keep the legacy layout."""
    return not baseline and bool(getattr(args,"perception",False))

def saved_schema(path):
    """The schema recorded in a checkpoint's infos, or None when the file is not a readable checkpoint."""
    import torch
    try:return (torch.load(path,map_location="cpu",weights_only=True).get("infos") or {}).get("schema")
    except Exception:return None

_PROVENANCE=None

def asset_digest():
    return optional_digest(ROOT/"assets/generated/anymal_c_box.usda")

def disk_provenance():
    profile=read_json(PROFILE)
    runtime=ROOT/"configs/runtime_mode.json"
    return {"code":{name:optional_digest(ROOT/name) for name in CODE_FILES},"profile":profile,"profile_sha256":optional_digest(PROFILE),"asset_sha256":asset_digest(),
        "runtime_mode":read_json(runtime,{"mode":"normal","gpu_duty_cycle":1.}),"runtime_sha256":optional_digest(runtime)}

def provenance(refresh=False):
    """What this process runs: hashed once at process start (before the lazily imported modules load) and reused everywhere.

    The fixed profile is captured the same way, so every manifest, freeze record and rebuild sees one profile. Edits made on
    disk afterwards are reported by provenance_drift(), never relabeled as the code that ran.
    """
    global _PROVENANCE
    if _PROVENANCE is None or refresh:_PROVENANCE={**disk_provenance(),"captured_at":stamp(),"pid":os.getpid()}
    return _PROVENANCE

def code_hashes(args=None):
    return task_profile(args)["code"]

def profile_matches(saved,current,change=None):
    """A checkpoint resumes under the current fixed profile only if it was saved under it, or the user's recorded change maps one to the other."""
    if not saved or saved==current:return True
    change=change or {}
    return change.get("from_profile_sha256")==saved and change.get("to_profile_sha256")==current


def benchmark_metadata(infos):
    """Same-policy finite experiment metadata; these updates can never seed a production continuation."""
    if infos.get('schema')!=SCHEMA or infos.get('smoke') or infos.get('live_preview'):
        raise ValueError('Benchmark source must be a durable current-schema production checkpoint')
    return dict(start_completed=stage_counter(infos)["stage_updates"],level=infos['level'],
                cargo_mass=infos['cargo_mass'],distance=infos['mission_distance'],seed=infos['master_seed'],
                episode_start=infos['next_episode'],rollback=infos.get('rollback'),
                learning_strategy=(infos.get('learning_strategy') or {}).get('version','legacy-goal0m-v1'))

def stage_validation_exists(folder, level, completed):
    """True if an earlier execution of this logical run at the same level wrote validation-<completed>.json.
    2026-11-04 (stage-8 400): the counter is per stage, so validation-400.json of stages 4-7 had skipped the stage-8 400 batch."""
    for path in Path(folder).parent.glob(f'*/validation-windows/validation-{completed}.json'):
        try:link=json.loads((path.parent.parent/'run-link.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):link={}
        if link.get('level',level)==level:return True  # a folder with no recorded level counts, as before
    return False


def provenance_drift(args=None):
    """Files whose on-disk hash differs now from what this process started with (empty when nothing changed)."""
    now=disk_provenance();was=task_profile(args);drift={}
    if goal_task(args):
        now['code'].update({name:optional_digest(ROOT/name) for name in GOAL_CODE_FILES})
        profile={**now['profile'],'num_envs':goal_reach.NUM_ENVS,'learning_rate':goal_reach.LEARNING_RATE};now['profile_sha256']=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()  # same override as task_profile (2026-11-03: trainlog 128 missed it)
    for name,value in was["code"].items():
        if now["code"].get(name)!=value:drift[name]={"at_process_start":value,"on_disk_now":now["code"].get(name)}
    for key in ("profile_sha256","asset_sha256","runtime_sha256"):
        if now[key]!=was[key]:drift[key]={"at_process_start":was[key],"on_disk_now":now[key]}
    return drift

def landing_terrain(difficulty,cfg):
    """Keep the randomized route, with a level ground patch for the final belly hold."""
    import numpy as np,trimesh
    route=cfg.route_cfg
    meshes,origin=route.function(difficulty,route)
    distance,heading=cfg.landing_distance,cfg.landing_heading
    if getattr(route,"per_tile_route",False):
        from loadshift_q.mixed_terrain import built_routes
        last=built_routes()[-1];distance,heading=last["distance"],last["heading"]  # the tile just built: its own route
    x=float(origin[0])+distance*math.cos(heading)
    y=float(origin[1])+distance*math.sin(heading)
    ceiling=-float("inf")
    for mesh in meshes:
        triangles=mesh.vertices[mesh.faces]
        overlaps=(triangles[:,:,0].min(1)<x+.5)&(triangles[:,:,0].max(1)>x-.5)&(triangles[:,:,1].min(1)<y+.5)&(triangles[:,:,1].max(1)>y-.5)
        if overlaps.any():ceiling=max(ceiling,float(triangles[overlaps,:,2].max()))
    if not np.isfinite(ceiling):raise ValueError("Destination lies outside the generated terrain")
    # Top flush with the highest terrain under the patch: the step onto it is at most the stage's own bumps. Placed 4.5 cm above
    # that point, the pad edge was 4.5-5.9 cm above the stage-2 terrain around it (2 cm bumps) and both stage-2 boundaries fell there.
    meshes.append(trimesh.creation.box((1.,1.,.04),trimesh.transformations.translation_matrix((x,y,ceiling-.02))))
    return meshes,origin

def release_view_caches():
    """Forget every closed env's Newton views. ArticulationView memoizes two methods at class level (functools caches keyed by the view and
    the Model/State it read), so each closed env's whole Model, State and terrain mesh stayed alive: ~0.7 GB more per rough rebuild until
    stage 2 filled the GPU (leak probe, 2026-10-03). The caches only spare recomputation; the next env refills them."""
    try:from newton._src.utils.selection import ArticulationView
    except ImportError:return
    for name in ("_get_attribute_array","_get_actuator_dof_mapping"):
        cached=getattr(ArticulationView,name,None)
        if hasattr(cached,"cache_clear"):cached.cache_clear()

def prefetch_batch_tiles(stage,count,heading,distance,start_xy,seed,per_tile_route=False,contract=None):
    """Register a rough batch's tile seeds and queue its tiles on worker processes while the env starts."""
    global _tile_pool
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    from loadshift_q.mixed_terrain import batch_tile_seeds,prefetch_tiles
    seeds=batch_tile_seeds(seed,count)
    for attempt in range(2):
        if _tile_pool is None:
            import multiprocessing
            _tile_pool=ProcessPoolExecutor(max_workers=TILE_WORKERS,mp_context=multiprocessing.get_context("spawn"))
        try:return prefetch_tiles(_tile_pool,stage,seeds,heading,distance,start_xy,per_tile_route,**({'contract':contract} if contract else {}))
        except BrokenProcessPool:_tile_pool=None  # a dead pool is replaced once; after that the same seeds are built inline
    return prefetch_tiles(None,stage,seeds,heading,distance,start_xy,per_tile_route,**({'contract':contract} if contract else {}))

def rough_tile_grid(num_envs):
    """(rows, cols) of rough sub-terrains: one per world up to ROUGH_TILE_GRID**2 tiles, shared beyond that."""
    tiles=min(num_envs,ROUGH_TILE_GRID**2);rows=math.ceil(tiles**.5)
    return rows,math.ceil(tiles/rows)

def rough_tile_index(num_envs,tiles,device=None):
    """World i spawns on tile i mod tiles: worlds sharing a tile are spread evenly over the whole grid."""
    import torch
    return torch.arange(num_envs,device=device)%tiles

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

def setup(task='delivery'):
    os.chdir(ROOT)
    os.environ.setdefault("PXR_WORK_THREAD_LIMIT","1")
    import warp as wp
    wp.config.enable_backward=False
    import build_asset
    source=next((ROOT/"vendor/assets").rglob("anymal_c.usd"))
    target=ROOT/"assets/generated/anymal_c_box.usda"
    if hasattr(build_asset,"ensure_box"):
        # The builder versions its asset; a stale one (older pad/material layout) is rebuilt, never silently reused.
        if build_asset.ensure_box(source,target):print(f"Rebuilt stale generated delivery asset: {target}",flush=True)
    else:
        from pxr import Usd
        existing=Usd.Stage.Open(str(target)) if target.exists() else None
        if not existing or not existing.GetPrimAtPath("/Robot/base/belly_pad"):build_asset.build_box(source,target)
    if task==goal_reach.TASK:
        pretrained=ROOT/'assets/pretrained/anymal-c-rough-official.pt'
        if not pretrained.is_file():raise FileNotFoundError('goal-reach-v1 requires assets/pretrained/anymal-c-rough-official.pt')
        return pretrained
    pretrained=ROOT/"assets/pretrained/anymal-c-flat-official.pt"
    if not pretrained.exists():
        from urllib.request import urlretrieve
        pretrained.parent.mkdir(parents=True,exist_ok=True)
        urlretrieve(PRETRAINED_URL,pretrained)
    return pretrained

_TRAIN_MAPS=[0]  # training maps built by this process: goal_reach.replay_level puts a band map on every STEP_REPLAY_EVERY-th one

def make_cfg(args,seed,episode,record_dir=None,baseline=False):
    from loadshift_q.isaac.delivery import DeliveryCfg
    from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
    if goal_task(args) and not baseline:
        from loadshift_q.isaac.goal_reach import GoalReachCfg
        cfg=GoalReachCfg()
        # goal-reach-v6: the settle target of this world. A training batch gets the curriculum value (the trainer keeps args.settle_offset current, so a
        # rebuilt batch follows it); a formal mission gets the checkpoint's value (evaluate); anything else keeps the v5 reference.
        if getattr(args,'settle_offset',None) is not None:cfg.settle_offset=float(args.settle_offset)
        if getattr(args,'validation_batch',False):
            cfg.zero_fraction=0.  # dock skill: the boundary validation batch runs full missions
            # approach mode ends a training episode 1 s after the stop; a validation mission must run on into the docking (6200 pair re-check: 0 % docked)
            if getattr(cfg.terminations,'approach_done',None) is not None:cfg.terminations.approach_done=None
            if getattr(cfg.terminations,'stuck',None) is not None:cfg.terminations.stuck=None  # stage-5 600: the validation runs to the formal deadline
            if getattr(cfg.terminations,'near_stall',None) is not None:cfg.terminations.near_stall=None  # trainlog 138: training only, like the stuck end
            cfg.off_area_m=goal_reach.OFF_AREA_EVAL_M  # stage-8 400 (trainlog 131): the work-area geofence of a formal mission (was: no off-area end)
    else:cfg=DeliveryCfg()
    cfg.perception=perceptive(args,baseline)  # the terms follow this flag when the env is built (DeliveryCfg.sync_perception)
    # The CPU live preview world (scripts/live_viewer.py): one fresh full mission of the learner's stage, never a training batch. It
    # behaves like an evidence world (no replay stage, no 25 % near-goal sample, no deferral) but is shown, not recorded.
    preview=bool(getattr(args,"preview",False))
    cfg.seed=seed;cfg.level=args.level;cfg.gui_training=bool(args.gui or getattr(args,"viewer",False))
    cfg.bridge_practice=getattr(args,"learning_strategy",None)=="phase-bridge-v1" and record_dir is None and not preview
    if goal_task(args):
        cfg.bridge_practice=(near_recovery_training(args) and record_dir is None and not preview
                             and not getattr(args,"validation_batch",False) and not getattr(args,"validation_family",None))
        if cfg.bridge_practice:
            cfg.full_missions_only=False
            cfg.zero_fraction=0.
            cfg.transition_distances=goal_reach.NEAR_RECOVERY_DISTANCES
    if goal_task(args) and not baseline:cfg.learner_level=args.level  # the command scaffold follows the learner, not a replay batch
    replay_share=goal_reach.REPLAY_SHARE if goal_task(args) else .2
    if args.level>0 and record_dir is None and not preview and not getattr(args,"validation_family",None) and not getattr(args,"validation_batch",False):
        replay_rng=random.Random(seed)
        if replay_rng.random()<replay_share:cfg.level=replay_rng.randrange(args.level)
        elif goal_task(args) and getattr(goal_reach,'STEP_REPLAY_ACTIVE',False):
            cfg.level=goal_reach.replay_level(args.level,replay_rng,_TRAIN_MAPS[0])  # v14-v16 stepping replay, fixed rotation (trainlog 147)
            print(json.dumps({"training_map":_TRAIN_MAPS[0],"level":cfg.level}),flush=True);_TRAIN_MAPS[0]+=1
    cfg.evaluation=record_dir is not None or preview
    if cfg.evaluation and getattr(getattr(cfg,'terminations',None),'approach_done',None) is not None:
        cfg.terminations.approach_done=None  # 6400: the approach-mode stop+1 s end was set before evaluation was known and cut every formal docking
    if cfg.evaluation and getattr(getattr(cfg,'terminations',None),'stuck',None) is not None:cfg.terminations.stuck=None
    if cfg.evaluation and hasattr(cfg,'off_area_m'):cfg.off_area_m=goal_reach.OFF_AREA_EVAL_M  # stage-8 400: formal missions end at the work-area geofence
    # Every training stage has a composite mesh. Rebuild only after every world has ended its first episode; a world that ends
    # earlier restarts on its own tile meanwhile instead of idling. Single-world evidence and the unloaded flat baseline do not defer.
    if record_dir is None and not baseline and not preview:
        if not hasattr(cfg,"defer_rough_reset"):
            raise RuntimeError("DeliveryCfg.defer_rough_reset is missing: rough training needs the deferred-reset contract; refusing a silent same-map or truncating fallback")
        cfg.defer_rough_reset=True
        cfg.restart_finished_worlds=True
    cfg.cargo_mass=0.001 if baseline else args.cargo_mass
    # A goal-reach formal mission carries a seeded load (5..25 kg, user 2026-10-12); training draws per episode from the nominal-mass build.
    if goal_task(args) and record_dir is not None and not baseline and not preview:cfg.cargo_mass=goal_reach.formal_cargo_mass(seed)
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
    profile=task_profile(args)["profile"]
    cfg.sim.physics.solver_cfg.nconmax=profile["nconmax"];cfg.sim.physics.solver_cfg.njmax=profile["njmax"]
    cfg.sim.physics.load_visual_shapes=bool(args.gui or record_dir)
    device=getattr(args,"device",None)  # unset: the GPU default; the CPU viewer asks for "cpu" and the MuJoCo CPU solver
    if device:
        cfg.sim.device=device  # Warp CPU supports the contact API; native MuJoCo CPU does not
    cfg.scene.num_envs=1 if record_dir or preview else getattr(args,"num_envs",profile["num_envs"])
    cfg.sim.render_interval=4  # actual GPU state, one rendered frame per control step; physics remains 5ms
    if preview:
        cfg.sim.dt=.02;cfg.decimation=1;cfg.sim.render_interval=1  # display-only CPU approximation; learner/evidence keep 5ms physics
    cfg.scene.robot.actuators["legs"].armature=.01
    cfg.scene.env_spacing=8.
    cfg.mission_distance=args.distance
    # Every stage is one composite scene; only the unloaded gait baseline stays flat.
    if not baseline:
        from loadshift_q.mixed_terrain import CONTRACT,mixed_terrain
        cfg.terrain_contract=goal_reach.TERRAIN if goal_task(args) else CONTRACT
        cfg.goal_heading=random.Random(f"goal-heading:{seed}").uniform(-math.pi,math.pi)
        start_xy=(4.,4.);corner_route=False
        if args.distance>=5. and getattr(args,'diagnostic_distance',None) is None:
            corner_route=True
            from loadshift_q.goals import corner_mission
            route=corner_mission(seed,args.distance)
            start_xy=route['start_xy'];cfg.goal_heading=route['heading'];cfg.mission_distance=route['distance']
            cfg.mission_contract=route['contract'];cfg.mission_layout=route
            from loadshift_q.mission_speed import approach_deadline
            # goal-reach-v5/v6: the policy's settle phase (at most SETTLE_S) runs before the 3 s lowering and the 3 s wait.
            cfg.episode_length_s=math.ceil(approach_deadline(cfg.level,cfg.mission_distance)+8.+(goal_reach.SETTLE_S if goal_task(args) else 0.))
        from isaaclab import terrains as t
        from isaaclab.utils import configclass
        @configclass
        class MixedCfg(t.SubTerrainBaseCfg):
            function=mixed_terrain
            stage: float=1  # an int stage, or a curriculum stage such as 7.25 (trainlog 132)
            heading: float=0.
            distance: float=2.
            start_xy: tuple=(4.,4.)
            per_tile_route: bool=False
            contract: str=CONTRACT
        @configclass
        class LandingCfg(t.SubTerrainBaseCfg):
            function=landing_terrain
            route_cfg: t.SubTerrainBaseCfg=None
            landing_distance: float=2.
            landing_heading: float=0.
        import numpy as np,torch
        np.random.seed(seed);torch.manual_seed(seed)
        rows,cols=rough_tile_grid(cfg.scene.num_envs)
        # A training batch of corner missions: every tile draws its own corner route and every world spawns with a random yaw
        # (goals.ROUTE_SAMPLING). Single-world exams keep their one seeded route and the yaw-0 spawn.
        per_tile=rows*cols>1 and corner_route
        if per_tile:
            from loadshift_q.goals import ROUTE_SAMPLING
            from loadshift_q.mixed_terrain import batch_tile_seeds,tile_route
            from loadshift_q.mission_speed import approach_deadline
            cfg.tile_routes=[tile_route(s,args.distance) for s in batch_tile_seeds(seed,rows*cols)]
            cfg.route_sampling=ROUTE_SAMPLING
            cfg.episode_length_s=math.ceil(approach_deadline(cfg.level,max(r["distance"] for r in cfg.tile_routes))+8.)
            cfg.events.reset_base.params["pose_range"]={"yaw":(-math.pi,math.pi)}
        # trainlog 132: a training batch of a curriculum stage builds blended ground (goal_reach.TerrainCurriculum, args.terrain_blend kept
        # current by the trainer); formal missions, the validation batch and the preview always build the full stage.
        blend=getattr(args,'terrain_blend',None)
        training_batch=record_dir is None and not preview and not getattr(args,'validation_batch',False) and not getattr(args,'validation_family',None)
        cfg.terrain_blend=float(blend) if goal_task(args) and training_batch and blend is not None and float(blend)<1. and cfg.level==args.level else 1.
        cfg.terrain_stage=cfg.level+1 if cfg.terrain_blend>=1. else round(cfg.level+cfg.terrain_blend,4)
        sub=MixedCfg(stage=cfg.terrain_stage,heading=cfg.goal_heading,distance=args.distance if per_tile else cfg.mission_distance,
            start_xy=start_xy,per_tile_route=per_tile)
        if goal_task(args):sub.contract=goal_reach.TERRAIN
        sub.size=(8.,8.)
        sub=LandingCfg(route_cfg=sub,landing_distance=cfg.mission_distance,landing_heading=cfg.goal_heading)
        cfg.scene.terrain.terrain_type="generator"
        cfg.scene.terrain.max_init_terrain_level=0
        from loadshift_q.mixed_terrain import clear_prefetch
        if rows*cols>1:prefetch_batch_tiles(cfg.terrain_stage,rows*cols,cfg.goal_heading,args.distance if per_tile else cfg.mission_distance,start_xy,seed,per_tile,
            **({'contract':goal_reach.TERRAIN} if goal_task(args) else {}))
        else:clear_prefetch()  # a single world keeps the generator's global seed stream
        cfg.scene.terrain.terrain_generator=t.TerrainGeneratorCfg(seed=seed,size=(8.,8.),num_rows=rows,num_cols=cols,
            use_cache=False,curriculum=False,horizontal_scale=.1,vertical_scale=.002,
            sub_terrains={"mixed":sub},difficulty_range=(0.,0.),color_scheme="none")
        if rows*cols>1:
            from loadshift_q.isolated_terrain import IsolatedTerrainGenerator
            cfg.scene.terrain.terrain_generator.class_type=IsolatedTerrainGenerator
            gap=1.
            if goal_task(args):
                from loadshift_q.goal_terrain import tile_gap_m
                gap=tile_gap_m()  # v11: room for both neighbours' 3 m aprons
            IsolatedTerrainGenerator.tile_gap_m=gap
            cfg.terrain_batch_layout={"version":"isolated-8m-gap1-v1" if gap==1. else f"isolated-8m-gap{gap:g}-v1","tile_size_m":[8.,8.],"gap_m":gap,"pitch_m":[8.+gap,8.+gap],"tiles":[rows,cols]}
    if args.gui or record_dir:
        cfg.sim.visualizer_cfgs=[NewtonGLVisualizerCfg(headless=not args.gui,streaming_view=False,
            visible_env_indices=[0],randomly_sample_visible_envs=False,
            window_width=FRAME_SIZE[0],window_height=FRAME_SIZE[1],enable_picking=False,enable_live_plots=False,
            eye=(4.,-4.,3.),lookat=(1.,0.,.5))]
    else: cfg.sim.visualizer_cfgs=[]
    if record_dir:
        from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
        cfg.video_recorders=[VideoRecorderCfg(source="visualizer:newton",output_dir=str(record_dir),
            video_length=math.ceil(cfg.episode_length_s/.02) if args.distance>=5. else MISSION_STEPS,fps=25,frame_stride=2,output_filename_prefix="mission")]
    return cfg

def canonical_frame(frame,size=FRAME_SIZE):
    """RGB uint8 frame of exactly `size`. Any other GL framebuffer size is letterboxed, never stretched. Returns (frame, resized)."""
    import numpy as np
    from PIL import Image
    array=np.asarray(frame)
    if array.dtype!=np.uint8 or array.ndim!=3 or array.shape[2] not in (3,4) or 0 in array.shape:
        raise ValueError(f"Unusable GL frame {array.shape} {array.dtype}")
    array=np.ascontiguousarray(array[:,:,:3])
    height,width=array.shape[:2];target_width,target_height=size
    if (width,height)==(target_width,target_height):return array,False
    scale=min(target_width/width,target_height/height)
    new_width,new_height=min(target_width,max(1,round(width*scale))),min(target_height,max(1,round(height*scale)))
    resized=np.asarray(Image.fromarray(array).resize((new_width,new_height),Image.Resampling.LANCZOS))
    canvas=np.zeros((target_height,target_width,3),np.uint8)
    top,left=(target_height-new_height)//2,(target_width-new_width)//2
    canvas[top:top+new_height,left:left+new_width]=resized
    return canvas,True

def guard_capture(viewer):
    """Make Newton's lazily allocated capture buffer match the framebuffer as it is NOW, before `get_frame` reads it.

    ViewerGL.get_frame sizes its pixel buffer once, at the framebuffer size of the first capture. Only the window's resize
    callback frees it (ViewerGL._invalidate_pbo(), no arguments, GL context must be current); a size change that did not arrive
    through that callback would let glReadPixels and the CUDA map run past the old allocation. The size the buffer was last
    made for is remembered on the viewer; a different one frees the buffer so this capture allocates a fresh one. Returns True when it freed one.
    """
    renderer=viewer.renderer
    size=(int(renderer._screen_width),int(renderer._screen_height))
    freed=False
    if viewer._pbo is not None and getattr(viewer,"_loadshift_capture_size",None)!=size:
        renderer._make_current();viewer._invalidate_pbo();freed=True
    viewer._loadshift_capture_size=size
    return freed

def guard_shared_capture():
    """The guard for the one viewer every owned frame reader shares (evidence clips and the GUI preview); nothing to do without a viewer."""
    viewer=getattr(_shared_visualizer,"_viewer",None)
    return False if viewer is None else guard_capture(viewer)

def preview_frame(folder):
    """The native frame of the shared GL window as <folder>/gui-preview.png (the controller's first-frame check). The window is the user's to resize,
    so the capture buffer is guarded first. The CPU viewer calls this once at startup and reports a failure instead of dying of it."""
    import imageio.v2 as imageio
    viewer=_shared_visualizer._viewer;guard_capture(viewer)
    imageio.imwrite(Path(folder)/live_viewer.FRAME,viewer.get_frame().numpy())

class FrameAudit:
    """Counts native GL frames so canonical 1280x720 clips cannot hide resized, dropped or substituted captures."""
    def __init__(self,size=FRAME_SIZE):
        self.size=size;self.captured=0;self.resized=0;self.missing=0;self.sizes={};self.last=None;self.recorders=0;self.window=None

    def blank(self):
        import numpy as np
        return np.zeros((self.size[1],self.size[0],3),np.uint8)

    def wrap(self,recorder):
        """Replace the recorder's frame source with the same native GL capture, made canonical."""
        original=recorder._get_frame;self.recorders+=1
        def capture():
            guard_shared_capture()  # before the native read: the capture buffer must fit the framebuffer of this very frame
            frame=original()
            if frame is not None:
                shape=getattr(frame,"shape",None)
                key="x".join(str(v) for v in reversed(shape[:2])) if shape and len(shape)>=2 else "unknown"
                self.sizes[key]=self.sizes.get(key,0)+1
                try:canvas,resized=canonical_frame(frame,self.size)
                except ValueError:frame=None
            if frame is None:
                # Keep the clip aligned with the synchronized timeseries; the gap is counted and flagged, not hidden.
                self.missing+=1
                if self.last is None:self.last=self.blank()
                return self.last
            self.captured+=1;self.resized+=int(resized);self.last=canvas
            return canvas
        recorder._get_frame=capture

    def summary(self,steps,stride,length,video_frames,video_shape):
        expected=min(steps,length)//stride
        size_ok=tuple(video_shape)==(self.size[1],self.size[0],3)
        return {"canonical_size":list(self.size),"recorders":self.recorders,"frames_captured":self.captured,"frames_resized":self.resized,
            "frames_missing":self.missing,"source_sizes":dict(self.sizes),"frames_expected":expected,"frames_in_video":video_frames,
            "video_size_ok":size_ok,"window":self.window,
            # With the native window pinned every frame is already canonical: a resized or substituted frame means the pin failed.
            "complete":self.recorders>0 and self.missing==0 and self.resized==0 and video_frames==expected and size_ok}

def exact_image_sequence_clip(frames, fps):
    """Keep the encoder's floating end boundary outside the captured frame sequence.

    MoviePy 1.x can round N/fps upward and encode an extra final frame (253 native
    captures at25fps became254). The next float below the exact duration retains
    every input frame once; the unchanged audit still requires the exact count.
    """
    from moviepy.editor import ImageSequenceClip
    if not frames or not math.isfinite(fps) or fps<=0:
        raise ValueError("Captured frames and a finite positive fps are required")
    return ImageSequenceClip(frames,fps=fps).set_duration(math.nextafter(len(frames)/fps,0.))


def install_canonical_frames(env,size=FRAME_SIZE):
    from isaaclab.envs.utils import video_recorder
    video_recorder.ImageSequenceClip=exact_image_sequence_clip
    audit=FrameAudit(size)
    for recorder in getattr(env,"video_recorders",[]):audit.wrap(recorder)
    return audit

def win32_window_state(window):
    """(minimized, maximized) from the Win32 calls pyglet's own minimize()/maximize() wrap; pyglet 2.1 has no query and no restore()."""
    import ctypes
    from ctypes import wintypes
    user32=ctypes.windll.user32
    handle=wintypes.HWND(window._hwnd)
    return bool(user32.IsIconic(handle)),bool(user32.IsZoomed(handle))

def win32_window_restore(window):
    from pyglet.libs.win32 import _user32
    from pyglet.libs.win32.constants import SW_RESTORE
    _user32.ShowWindow(window._hwnd,SW_RESTORE)

def native_window_info(window):
    info=dict(visible=bool(window.visible),hwnd=int(getattr(window,'_hwnd',0) or 0))
    if sys.platform=='win32' and info['hwnd']:
        import ctypes
        from ctypes import wintypes as w
        u=ctypes.windll.user32;handle=w.HWND(info['hwnd']);pid=w.DWORD();rect=w.RECT()
        u.GetWindowThreadProcessId(handle,ctypes.byref(pid));u.GetWindowRect(handle,ctypes.byref(rect))
        u.GetForegroundWindow.restype=w.HWND
        info.update(os_visible=bool(u.IsWindowVisible(handle)),minimized=bool(u.IsIconic(handle)),
            pid=pid.value,rect=[rect.left,rect.top,rect.right,rect.bottom],foreground=u.GetForegroundWindow()==info['hwnd'])
    return info

class WindowPin:
    """Pins the shared native GL window so its framebuffer is exactly the canonical size while evidence is recorded.

    Newton reads the window's current framebuffer for every captured frame, and a user can maximize or drag the visible window
    mid-clip (a maximized window produced 2880x1659 frames). So before the first frame the window is restored from minimized or
    maximized, sized, verified against get_framebuffer_size() (physical pixels, which is what the capture reads on a high-DPI
    display) and locked with min = max. pyglet enforces min/max only while the user drags a border, hence the explicit
    restore and set_size. The previous constraints and size come back afterwards.
    """
    def __init__(self,size=FRAME_SIZE,state=win32_window_state,restore=win32_window_restore):
        self.size=tuple(size);self.state=state;self.restore=restore;self.window=None;self.saved=None

    @staticmethod
    def pump(window):
        try:window.dispatch_events()
        except Exception:pass

    def apply(self,window):
        """Safe to repeat before every mission. Raises when the framebuffer cannot be made exactly the canonical size."""
        if self.window is not window:
            self.window=window
            self.saved={"size":tuple(window.get_size()),"minimum":window._minimum_size,"maximum":window._maximum_size}
        report={"requested":list(self.size),"restored":False,"locked":False}
        # A hidden window (headless evidence) is never shown by a restore.
        if sys.platform=="win32" and getattr(window,"_hwnd",None) and window.visible:
            minimized,maximized=self.state(window)
            if minimized or maximized:
                self.restore(window);report["restored"]=True;self.pump(window)
        width,height=self.size
        window.set_size(width,height);self.pump(window)
        if tuple(window.get_framebuffer_size())!=self.size:self.fit(window)
        window.set_minimum_size(width,height);window.set_maximum_size(width,height)
        report.update(locked=True,framebuffer=list(window.get_framebuffer_size()),logical=list(window.get_size()),dpi_scale=float(getattr(window,"scale",1.0)))
        return report

    def fit(self,window):
        """The platform scales requested sizes (pyglet dpi_scaling scaled/stretch): search the logical size whose framebuffer is exact."""
        scale=float(getattr(window,"scale",1.0)) or 1.0
        for dw in (0,-1,1,-2,2):
            for dh in (0,-1,1,-2,2):
                window.set_size(max(1,round(self.size[0]/scale)+dw),max(1,round(self.size[1]/scale)+dh));self.pump(window)
                if tuple(window.get_framebuffer_size())==self.size:return
        raise RuntimeError(f"Cannot pin the native framebuffer to {self.size[0]}x{self.size[1]}: it is {tuple(window.get_framebuffer_size())} at DPI scale {scale}")

    def release(self):
        window,saved=self.window,self.saved
        if window is None:return
        self.window=self.saved=None
        try:
            # pyglet's setters cannot clear a constraint, so the previous values go back directly.
            window._minimum_size,window._maximum_size=saved["minimum"],saved["maximum"]
            window.set_size(*saved["size"])
        except Exception:pass  # the window may be gone (closed by the user); nothing is left to restore

_window_pin=None

def pin_recording_window(viz):
    global _window_pin
    if _window_pin is None:_window_pin=WindowPin()
    return _window_pin.apply(viz._viewer.renderer.window)

def release_recording_window():
    global _window_pin
    pin,_window_pin=_window_pin,None
    if pin is not None:pin.release()

class EpisodeEnv:
    """Native parallel resets on flat ground; fresh collision meshes on rough resets."""
    # ponytail: rough resets rebuild the whole batch (throughput ceiling, UNVERIFIED); native per-world mesh mutation can remove this cost later.
    entered=False  # True while open() holds an entered simulation context that close() still has to exit
    policy_updates=None  # completed PPO updates of the policy running the current rollout, stamped on its terminals; the trainer sets it (P0-B)
    def __init__(self,args,folder,baseline=False,record_dir=None):
        self.args=args;self.folder=Path(folder);self.baseline=baseline;self.record_dir=record_dir
        self.episode=getattr(args,"episode_start",0);self.history=[];self.control=folder/"control.json"
        self.last_camera="overview";self.completed_updates=0;self.is_open=False;self.audit=None
        self.settle_counts=[0,0]  # training episodes that ended their settle phase since the trainer last drained them: [settled, timed out]
        self.mission_counts=[0,0]  # trainlog 132: training missions since the trainer last drained them: [successes, ended]
        self.map_blend=None  # trainlog 132: the terrain-curriculum blend of the live map (1 = the full stage)
        self.deferred=False;self.held=None;self.fresh=None;self.rebuilt=False;self.window_report=None;self.glass=None
        self.env=None;self.wrapped=None;self.context=None
        self.pacer=GpuPacer(provenance()["runtime_mode"])
        self.open()

    def open(self):
        from isaaclab.app import launch_simulation
        # Preview worlds draw from the evaluation split too, so their maps never repeat a training batch's.
        seed=scenario_seed(self.args.seed,self.episode,"evaluation" if self.record_dir or getattr(self.args,"preview",False) else "train")
        cfg=make_cfg(self.args,seed,self.episode,self.record_dir,self.baseline)
        # Native NewtonGL.close deliberately leaves its GL viewer alive. Rebind one viewer instead of leaking a window/context every episode.
        if _shared_visualizer is not None:cfg.sim.visualizer_cfgs=[]
        self.env=None;self.wrapped=None  # nothing of an earlier open() is left for a failed one to close a second time
        import gc
        gc.collect()  # the closed batch (reference cycles) is freed now, before the next one is built: never two batches on the GPU
        self.context=launch_simulation(cfg,{"headless":not self.args.gui,"device":getattr(self.args,"device","cuda:0")})
        self.context.__enter__();self.entered=True
        try:self.build(cfg)
        except BaseException:
            # Whatever exists now (the environment if it got that far, and always the entered context) is released once; the caller sees the original error.
            try:self.close()
            except Exception as exc:print(f"Cleanup after a failed open also failed: {type(exc).__name__}: {exc}",file=sys.stderr,flush=True)
            raise

    def build(self,cfg):
        global _shared_visualizer
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from loadshift_q.isaac.delivery import DeliveryEnv
        if goal_task(self.args) and not self.baseline:
            from loadshift_q.isaac.goal_reach import GoalReachEnv
            self.env=GoalReachEnv(cfg)
        else:self.env=DeliveryEnv(cfg)
        self.deferred=bool(getattr(cfg,"defer_rough_reset",False));self.held=None;self.fresh=None;self.rebuilt=False
        self.restart_finished=self.deferred and bool(getattr(cfg,"restart_finished_worlds",False));self.finished_once=None;self.nonfinite=None
        self.terminal_actions=None
        if self.deferred and not hasattr(self.env,"rough_waiting"):
            raise RuntimeError("DeliveryEnv.rough_waiting is missing: the deferred rough reset is not integrated; refusing a silent same-map or truncating fallback")
        # Recorded clips always use the native GL capture, made canonical so a resized window cannot break or hide a clip.
        self.audit=install_canonical_frames(self.env) if self.record_dir else None
        # Only a world that is shown (the CPU preview) or recorded (evidence) is bound to the one GL window. The headless learner never is: rendering
        # its 8192 worlds there, after an evidence mission created the window, would stall the GPU job exactly as the shared visible window did.
        shows=bool(self.record_dir or self.args.gui)
        if shows and _shared_visualizer is None and self.env.sim.visualizers:
            _shared_visualizer=self.env.sim.visualizers[0]
            if self.args.gui:
                window=_shared_visualizer._viewer.renderer.window
                window.set_visible(True);window.set_location(80,80);window.activate()
        elif shows and _shared_visualizer is not None:
            from isaaclab_newton.physics.newton_manager import NewtonManager
            viz=_shared_visualizer
            viz._set_scene_data_provider(self.env.sim.get_scene_data_provider())
            viz._model=NewtonManager.get_model();viz._state=NewtonManager.get_state_0()
            viz._viewer.set_model(viz._model)
            # The controls already belong to this same viewer; do not register duplicates.
            viz._viewer.set_visible_worlds([0])
            viz._viewer.picking_enabled=False
            viz._apply_model_visualization_options()
            self.env.sim.visualizers.append(viz)
            # Native is_rendering resolves cfg types; retain it when reusing the existing window.
            self.env.sim.cfg.visualizer_cfgs=[viz.cfg]
            viz._viewer.register_ui_callback(self.env._ui,position="side")
            if self.args.gui:
                window=viz._viewer.renderer.window
                window.set_visible(True)
                if sys.platform=='win32' and getattr(window,'_hwnd',None):win32_window_restore(window)
                window.set_location(80,80);window.activate()
        if self.record_dir and _shared_visualizer is not None:
            # Recorded clips need an exactly canonical native framebuffer; pin the window before the first captured frame.
            self.window_report=pin_recording_window(_shared_visualizer)
            self.audit.window=self.window_report
        if _shared_visualizer is not None and shows:self.attach_glass()
        self.env.camera_mode=self.last_camera
        self.env.training_phase=getattr(self.args,"display_phase","initializing GPU batch")
        self.env.training_stage=self.args.level+1
        self.env.completed_updates=self.completed_updates
        if cfg.scene.terrain.terrain_generator and cfg.scene.num_envs>1:
            terrain=self.env.scene["terrain"]
            origins=terrain.terrain_origins.reshape(-1,3)
            terrain.env_origins[:]=origins[rough_tile_index(cfg.scene.num_envs,len(origins),origins.device)]
            if isinstance(getattr(cfg,"tile_routes",None),list):
                # The env maps world i to tile i mod tiles; the generator must have built exactly these routes in row-major order.
                from loadshift_q.mixed_terrain import built_routes
                built=built_routes()
                if len(built)!=len(origins) or len(cfg.tile_routes)!=len(origins) or any(
                        abs(b["heading"]-r["heading"])>1e-9 or abs(b["distance"]-r["distance"])>1e-9 or tuple(b["start_xy"])!=tuple(map(float,r["start_xy"]))
                        for b,r in zip(built,cfg.tile_routes)):
                    raise RuntimeError("Per-tile routes differ from the generated tiles; refusing goals that do not match their terrain")
        self.wrapped=RslRlVecEnvWrapper(self.env)
        self.env.last_episode=None
        terrain_hash="flat-plane"
        if cfg.perception:
            if not hasattr(self.env,"set_height_grid"):raise RuntimeError("DeliveryEnv.set_height_grid is missing; the perceptive layout is not integrated")
            self.env.set_height_grid(None)  # a flat plane has no grid; a generated terrain gets its own below
        if cfg.scene.terrain.terrain_generator:
            import numpy as np
            from pxr import UsdGeom
            mesh=UsdGeom.Mesh(self.env.sim.stage.GetPrimAtPath("/World/ground/terrain/mesh"))
            vertices=np.asarray(mesh.GetPointsAttr().Get(),dtype=np.float32)
            faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=np.int32)
            self.terrain_vertices=vertices;self.terrain_faces=faces.reshape(-1,3)
            terrain_hash=hashlib.sha256(vertices.tobytes()+faces.tobytes()).hexdigest()
            if cfg.perception:
                # The grid of this env's mesh, from the same arrays the goal ground is measured on, on the env device. Every rebuilt batch is a new env and gets
                # its own; the Warp mesh is gone when this returns.
                from loadshift_q.height_map import build_height_grid
                self.env.set_height_grid(build_height_grid(vertices,faces.reshape(-1,3),device=self.env.device))
            self.place_goals(vertices,faces.reshape(-1,3))
            if goal_task(self.args):
                from loadshift_q.mixed_terrain import built_goal_tiles
                self.env.set_geodesic(built_goal_tiles(),self.env.scene['terrain'].terrain_origins.reshape(-1,3))
            if shows and _shared_visualizer is not None and hasattr(cfg,'mission_layout'):
                from loadshift_q.terrain_visual import attach_terrain
                colors=np.asarray(mesh.GetDisplayColorPrimvar().Get(),dtype=np.float32)
                starts=self.env.route_start_xy.cpu().numpy() if getattr(self.env,"route_start_xy",None) is not None else cfg.mission_layout['start_xy']
                self.terrain_view=attach_terrain(_shared_visualizer._viewer,vertices,faces.reshape(-1,3),colors,
                    self.env.scene.env_origins.cpu().numpy(),starts)
        # The wrapper's initial reset ran before the grid and the goal ground existed: the first policy step must already see the terrain.
        if cfg.perception:self.env.obs_buf=self.env.observation_manager.compute()
        family=next(iter(cfg.scene.terrain.terrain_generator.sub_terrains)) if cfg.scene.terrain.terrain_generator else "flat"
        self.scenario={"episode":self.episode,"seed":cfg.seed,"level":cfg.level,"family":family,"terrain_sha256":terrain_hash,
            "goal_sampling":"random heading, fixed mission distance","goal_heading":cfg.goal_heading,
            "observation_layout":layout_for(self.args) if cfg.perception else LEGACY_LAYOUT}  # every terminal row carries it; the promotion rule counts one layout
        if family=="mixed":
            from loadshift_q.mixed_terrain import CONTRACT,prefetch_stats,terrain_parameters
            # trainlog 132: the ground this map was built on (a blended curriculum stage such as 7.25, else the stage itself)
            self.scenario.update(terrain_contract=CONTRACT,terrain_parameters=terrain_parameters(getattr(cfg,'terrain_stage',cfg.level+1)),
                                 terrain_blend=getattr(cfg,'terrain_blend',1.))
            self.map_blend=getattr(cfg,'terrain_blend',1.)
            if goal_task(self.args):self.scenario.update(task=goal_reach.TASK,schema=goal_reach.SCHEMA,terrain_contract=goal_reach.TERRAIN)
            if hasattr(cfg,"terrain_batch_layout"):self.scenario["terrain_batch_layout"]=cfg.terrain_batch_layout
            if cfg.scene.num_envs>1:self.scenario["terrain_prefetch"]={**prefetch_stats(),"workers":TILE_WORKERS}
            if self.args.distance>=5.:
                self.scenario.update(mission_contract=cfg.mission_contract,mission_layout=cfg.mission_layout)
                if isinstance(getattr(cfg,"tile_routes",None),list):
                    # Each world's own route is in its records (route_*); the batch has no single heading or layout.
                    routes=cfg.tile_routes
                    self.scenario.update(goal_sampling=cfg.route_sampling,goal_heading=None,route_sampling=cfg.route_sampling,
                        mission_layout={"contract":cfg.mission_contract,"sampling":cfg.route_sampling,"tiles":len(routes),
                            "corner_counts":[sum(r["corner"]==c for r in routes) for c in range(4)],
                            "distance_range_m":[min(r["distance"] for r in routes),max(r["distance"] for r in routes)],
                            "spawn_yaw":"uniform -pi..pi per world and restart"})
        if self.glass is not None:self.scenario["glass"]=self.glass
        if self.args.gui:
            self.scenario["gui"]={"is_rendering":bool(self.env.sim.is_rendering),
                "viewer_steps":_shared_visualizer._step_counter,
                "window_visible":bool(_shared_visualizer._viewer.renderer.window.visible),
                "visual_shapes":int(((_shared_visualizer._model.shape_flags.numpy() & 1)!=0).sum())}
        with (self.folder/"episodes.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(self.scenario)+"\n")
        self.num_envs=self.wrapped.num_envs;self.num_actions=self.wrapped.num_actions;self.device=self.wrapped.device
        self.env.runtime_mode=self.pacer.mode;self.env.runtime_duty_cycle=self.pacer.duty
        self.max_episode_length=self.wrapped.max_episode_length;self.cfg=cfg
        self.is_open=True

    def attach_glass(self):
        """The one visible world gets its glass look once the model is bound, after every build and rebind, in the shown preview and in
        recorded missions alike. The helper is imported lazily; one that is missing or fails leaves the plain view, recorded in the scenario."""
        try:
            from loadshift_q.glass_visual import attach_glass
            attach_glass(_shared_visualizer._viewer,self.env)
            self.glass="attached"
        except Exception as exc:
            self.glass=f"skipped: {type(exc).__name__}: {exc}"
            print(f"Glass visual {self.glass}",file=sys.stderr,flush=True)

    def count_settle(self,terminal):
        """goal-reach-v6 curriculum input: a training episode that ended its settle phase counts once, as settled or as timed out (a fall during the phase is neither)."""
        if goal_task(getattr(self,"args",None)) and terminal.get("training_sample_kind")=="transition-practice":return
        if terminal.get("settle_over"):self.settle_counts[0 if terminal.get("settled") else 1]+=1
        # trainlog 132 curriculum input: every training mission, a success as in Delivery/mission_success
        counts=self.__dict__.setdefault("mission_counts",[0,0])  # an env built without __init__ (CPU fakes) starts its counts here
        counts[1]+=1;counts[0]+=bool(terminal.get("arrived") and speed_ok(terminal) and not terminal.get("cargo_lost"))

    def log_mission_outcomes(self,log):
        missions=self.env.last_episodes
        if goal_task(getattr(self,"args",None)):
            practice=[t for t in missions if t.get("training_sample_kind")=="transition-practice"]
            if practice:
                log["Delivery/near_recovery_success"]=sum(t["arrived"] and not t["cargo_lost"] for t in practice)/len(practice)
            missions=[t for t in missions if t.get("training_sample_kind")!="transition-practice"]
        if missions:
            log["Delivery/mission_success"]=sum(t["arrived"] and speed_ok(t) and not t["cargo_lost"] for t in missions)/len(missions)

    def drain_mission_counts(self):
        """(successes, ended, map blend) of the training missions since the last call. The trainer reads them once per completed update."""
        counts=(*self.__dict__.get("mission_counts",(0,0)),getattr(self,"map_blend",None));self.mission_counts=[0,0]
        return counts

    def drain_settle_counts(self):
        """(settled, timed out) training episodes since the last call. The trainer reads them once per completed update."""
        counts=tuple(self.settle_counts);self.settle_counts=[0,0]
        return counts

    @property
    def unwrapped(self): return self.env
    @property
    def episode_length_buf(self): return self.wrapped.episode_length_buf
    def get_observations(self): return self.wrapped.get_observations()
    def step(self,actions):
        started=time.monotonic()
        if hasattr(self,"teacher"):
            import torch
            with torch.inference_mode():self.env.teacher_actions=self.teacher(self.get_observations())
        previous=None
        if self.deferred:
            previous=self.env.rough_waiting.clone()
            preceding_obs=self.get_observations().clone()
            if getattr(self,'terminal_actions',None) is None:self.terminal_actions=actions.clone()
            if bool(previous.any()):
                # Raw zero means default standing joint targets, not disabled motors.
                # Preserve the finite terminal target instead of abruptly unfolding a finished dock.
                actions=actions.clone();actions[previous]=self.terminal_actions[previous]
        result=self.wrapped.step(actions)
        if self.args.gui and not any(v.is_running() for v in self.env.sim.visualizers):
            raise KeyboardInterrupt("GUI window closed; preserve last completed PPO update")
        log=result[3].get("log",{})
        if "Metrics/success_rate" in log:
            log["Locomotion/velocity_tracking_rate"]=log.pop("Metrics/success_rate")
        if self.deferred:
            self.nonfinite=None
            result=self.terminate_nonfinite(result,previous,preceding_obs)
            fresh=result[2].bool()&~previous
            if bool(fresh.any()):self.terminal_actions[fresh]=actions[fresh]
            result=self.absorb(result,previous)
            self.pacer.pause(started)
            return result
        if bool(result[2].any()):
            for terminal in self.env.last_episodes:
                terminal.update(self.scenario,policy_completed_updates=self.policy_updates)
                self.history.append(terminal);self.count_settle(terminal)
            self.episode+=int(result[2].sum())
            self.log_mission_outcomes(result[3]["log"])
        self.pacer.pause(started)
        return result

    def terminate_nonfinite(self,result,previous,preceding_obs):
        """A numerically invalid world fails once; it cannot poison the whole PPO batch or count as a timeout/success."""
        import torch
        obs,reward,dones,extras=result
        bad=~torch.isfinite(reward)
        for value in obs.values():bad|=~torch.isfinite(value).flatten(1).all(1)
        bad&=~previous  # already absorbed rows are restored by absorb(), never counted twice
        if not bool(bad.any()):return result
        self.nonfinite=bad  # in restart mode these worlds wait for the rebuild instead of restarting
        ids=bad.nonzero().flatten()
        # A finite previous observation is a terminal placeholder, never a simulated measurement or bootstrap value.
        if any(not bool(torch.isfinite(value[ids]).all()) for value in preceding_obs.values()):
            raise ValueError("Numerical failure has no finite preceding observation")
        original_dones=dones.bool()
        terminals=self.env.snapshots(ids[~original_dones[ids]])
        self.env.last_episodes.extend(terminals)
        failures=[]
        for index in ids.tolist():
            failures.append({"env_index":index,"observation_components":{key:(~torch.isfinite(value[index])).nonzero().tolist()
                for key,value in obs.items()},"reward":float(reward[index])})
        failures_by_id={f["env_index"]:f for f in failures}
        for terminal in self.env.last_episodes:
            if terminal.get("env_index") in failures_by_id:
                terminal.update(numerical_failure=failures_by_id[terminal["env_index"]],arrived=False,docking_verified=False,speed_verified=False)
        print(json.dumps({"numerical_failure":jsonable(failures)}),flush=True)
        obs=obs.clone()
        for key in obs.keys():obs[key][bad]=preceding_obs[key][bad]
        reward=reward.clone();reward[bad]=-200.*self.env.step_dt  # existing delivery-failure cost, paid once
        dones=dones.clone();dones[bad]=1
        extras=dict(extras);timeouts=extras.get("time_outs")
        extras["time_outs"]=torch.zeros_like(previous) if timeouts is None else timeouts.clone()
        extras["time_outs"][bad]=False
        return obs,reward,dones,extras

    def absorb(self,result,previous):
        """Rough training batch. A world that finished (fell, arrived, timed out) keeps its terminal data and waits, absorbing and
        reward-free, until every world has finished; then one fresh map is built for the whole batch. No healthy mission is cut
        short when one world falls, and each world is counted once. ponytail: the global mesh rebuild per batch remains the
        cost ceiling (UNVERIFIED, unmeasured); per-world mesh mutation would remove it.

        Restart mode (restart_finished): the env has already restarted a finished world on its own tile, so it runs another episode
        instead of idling (stage 2 batches had idled 64 % of their simulated world-time). Only a numerically failed world waits. The
        map is still rebuilt once every world has ended its first episode; the worlds then mid-episode end there as time-outs
        (bootstrapped, not counted as episodes)."""
        import torch
        obs,reward,dones,extras=result
        extras.setdefault("log",{})
        fresh=dones.bool()&~previous  # the first terminal step of each world; the physics env captured only these rows
        obs=obs.clone()
        if self.held is None:self.held=obs.clone()
        if bool(fresh.any()):
            for terminal in self.env.last_episodes:
                terminal.update(self.scenario,policy_completed_updates=self.policy_updates);self.history.append(terminal);self.count_settle(terminal)
            if self.env.last_episodes:
                self.log_mission_outcomes(extras["log"])
            self.env.last_episodes=[]
            self.episode+=int(fresh.sum())
            for key in obs.keys():self.held[key][fresh]=obs[key][fresh]
        if bool(previous.any()):
            # Absorbing state: stale observation, no reward, still terminal, never a time-out (nothing to bootstrap).
            for key in obs.keys():obs[key][previous]=self.held[key][previous]
            reward=reward.clone();reward[previous]=0.
            dones=dones.clone();dones[previous]=1
            timeouts=extras.get("time_outs")
            extras=dict(extras);extras["time_outs"]=(torch.zeros_like(previous) if timeouts is None else timeouts.clone());extras["time_outs"][previous]=False
        restart=getattr(self,"restart_finished",False)
        if restart:
            nonfinite=self.nonfinite if getattr(self,"nonfinite",None) is not None else torch.zeros_like(fresh)
            waiting=previous|(fresh&nonfinite)
            self.finished_once=fresh.clone() if getattr(self,"finished_once",None) is None else self.finished_once|fresh
            complete=bool(self.finished_once.all())
        else:
            waiting=previous|fresh;complete=bool(waiting.all())
        self.env.rough_waiting[:]=waiting
        rebuilt=False
        if complete:
            if restart:
                running=~(fresh|previous)
                extras["log"]["Delivery/rebuild_truncated_share"]=float(running.float().mean())
                if bool(running.any()):
                    dones=dones.clone();dones[running]=1
                    timeouts=extras.get("time_outs")
                    extras=dict(extras);extras["time_outs"]=torch.zeros_like(running) if timeouts is None else timeouts.clone()
                    extras["time_outs"][running]=True
            # Every world finished: one fresh map for the whole batch, the closed one collected like an evidence suspension.
            # Why closed batches used to stay on the GPU: release_view_caches.
            obs=self.resume(self.suspend(collect=True));rebuilt=True
        elif self.args.gui:self.show_running_world(waiting)
        self.fresh=fresh;self.rebuilt=rebuilt  # after the rebuild: open() clears both, and the logger still needs this step's fresh mask
        return obs,reward,dones,extras

    def show_running_world(self,waiting):
        """The GUI shows one world; when it has finished, move the view to a world that is still running."""
        index=getattr(self.env,"gui_env_index",0)
        if _shared_visualizer is None or not bool(waiting[index]):return
        running=(~waiting).nonzero()
        if len(running):
            index=int(running[0]);self.env.gui_env_index=index
            _shared_visualizer._viewer.set_visible_worlds([index])
            if getattr(self,'terrain_view',None) is not None:self.terrain_view.show(index)
            self.env._show_goal()

    def place_goals(self,vertices,faces):
        """Ground height under every goal from one indexed batch query (not a scan of all faces per world), set through the env so the height reference and the marker agree."""
        from loadshift_q.terrain_lookup import surface_heights
        import torch
        if not hasattr(self.env,"set_goal_ground_height"):
            raise RuntimeError("DeliveryEnv.set_goal_ground_height is missing; the physics repair is not integrated")
        if getattr(self,"restart_finished",False):
            # A world restarting on its tile redraws practice (its start) or the full route: measure the ground under both goals now.
            import numpy as np
            from loadshift_q.goals import DOCK_PRACTICE_DISTANCE,goal_offsets
            cfg=self.env.cfg
            if cfg.goal_heading is None:raise RuntimeError("Restarting worlds need the batch route heading; refusing random goal directions")
            goals=self.env.goal[:,:2];distance=self.env.episode_distance
            per_world=getattr(self.env,"route_heading",None) is not None
            heading=self.env.route_heading if per_world else cfg.goal_heading
            existing_offsets=goal_offsets(distance,heading)
            if getattr(cfg,"bridge_practice",False):
                near=self.env.episode_sample_kind==2
                existing_offsets=torch.where(near[:,None],self.env.transition_goal_offsets[self.env.episode_transition_index.clamp_min(0),torch.arange(len(goals),device=self.env.device)],existing_offsets)
            start=goals-existing_offsets
            route=goal_offsets(self.env.route_distance.clone() if per_world else torch.full_like(distance,cfg.mission_distance),heading)
            points=[start+route,start]
            if getattr(cfg,"bridge_practice",False):
                from loadshift_q.learning_strategy import TRANSITION_DISTANCES
                points.extend(start+offset for offset in self.env.transition_goal_offsets)
            # Shared tiles repeat goal points: query each exact coordinate once,
            # then restore the original world order without changing height math.
            query=torch.cat(points).cpu().numpy()
            unique,inverse=np.unique(query,axis=0,return_inverse=True)
            measured=np.asarray(surface_heights(vertices,faces,unique,tile_size=(8.,8.)))[inverse].reshape(len(points),len(goals))
            full,practice=measured[:2]
            transition=measured[2:] if len(points)>2 else None
            if transition is None:
                self.env.set_restart_ground(full,practice)
                heights=np.where((distance==DOCK_PRACTICE_DISTANCE).cpu().numpy(),practice,full)
            else:
                self.env.set_restart_ground(full,practice,transition)
                from loadshift_q.learning_strategy import select_ground
                ids=torch.arange(len(goals),device=self.env.device)
                heights=select_ground(ids,self.env.episode_sample_kind,self.env.episode_transition_index,
                    self.env.restart_ground[0],self.env.restart_ground[1],self.env.restart_transition_ground)
        else:heights=surface_heights(vertices,faces,self.env.goal[:,:2].cpu().numpy(),tile_size=(8.,8.))
        self.env.set_goal_ground_height(None,torch.as_tensor(heights,dtype=torch.float32,device=self.env.device))
        self.env._show_goal()

    def suspend(self,collect=False):
        """Release the simulator but keep this object: episode counter, teacher, camera and a pending GUI stop survive."""
        state={"stop":self.env.stop_requested}
        self.last_camera=self.env.camera_mode
        self.close()
        if collect:
            import gc
            gc.collect()
            import torch
            if torch.cuda.is_available():torch.cuda.empty_cache()  # the closed env's cached blocks go back to the driver for the next Newton model
        return state

    def resume(self,state):
        """Rebuild the simulator (fresh episodes) and return valid observations for the rebound world."""
        self.open();self.env.stop_requested=state["stop"]
        return self.get_observations()

    def close(self):
        """Release what open() created: the environment (if it got that far) and the entered context, once. Safe after a failed open(); idempotent."""
        if not self.entered:return
        self.entered=False;self.is_open=False
        env,context=self.env,self.context
        try:
            if env is not None:
                if _shared_visualizer is not None and getattr(_shared_visualizer._viewer,"gui",None) is not None:
                    callbacks=_shared_visualizer._viewer.gui._ui_callbacks.get("side",[])
                    callbacks[:]=[cb for cb in callbacks if getattr(cb,"__self__",None) is not env]
                env.sim.visualizers.clear()
                env.close()
                if _shared_visualizer is not None:
                    # The shared GL viewer outlives this env. Let go of this env's model, state and scene now: held until the next open()
                    # rebinds the viewer, the closed batch could not be freed before the next one is built. After env.close(), so the
                    # environment is closed even if the viewer cannot be detached.
                    viz=_shared_visualizer
                    glass=getattr(viz._viewer.renderer,'_loadshift_glass',None)
                    if glass is not None:glass.env=None
                    terrain=getattr(viz._viewer.renderer,'_loadshift_terrain',None)
                    if terrain is not None:terrain.clear()
                    if hasattr(viz._viewer,"set_model"):viz._viewer.set_model(None)
                    viz._model=None;viz._state=None;viz._scene_data_provider=None
        finally:
            context.__exit__(None,None,None)
            release_view_caches()

class TeacherView:
    """The official teacher takes the first LEGACY_ACTOR_INPUTS columns of the policy observation. This one-world view of the env sizes its 49-input
    network and its buffers, so the teacher's runner does not allocate a second 12288-world rollout storage (it would be 472 MB at 300 inputs)."""
    def __init__(self,env,width):
        self.env=env;self.width=width;self.num_envs=1;self.num_actions=getattr(env,"num_actions",12)
        self.device=getattr(env,"device","cpu");self.cfg=getattr(env,"cfg",None);self.unwrapped=getattr(env,"unwrapped",env)

    def get_observations(self):
        from tensordict import TensorDict
        return TensorDict({key:value[:1,:self.width] for key,value in self.env.get_observations().items()},batch_size=[1])

def teacher_policy(policy,width=LEGACY_ACTOR_INPUTS):
    """The inference policy of a `width`-input network applied to the first `width` columns of a wider observation."""
    from tensordict import TensorDict
    return lambda obs:policy(TensorDict({"policy":obs["policy"][:,:width]},batch_size=[len(obs["policy"])]))

def runner_for(env,folder=None,learning_rate=3.e-4):
    from rsl_rl.runners import OnPolicyRunner
    from loadshift_q.isaac.rsl_rl_cfg import LoadShiftQPPORunnerCfg
    from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg
    cfg=LoadShiftQPPORunnerCfg()
    cfg.actor.hidden_dims=cfg.critic.hidden_dims=[128,128,128]
    if goal_task(getattr(env,'args',None)):
        cfg.actor.hidden_dims=cfg.critic.hidden_dims=[512,256,128]
        cfg.obs_groups={'actor':['policy'],'critic':['policy','privileged']}
    cfg.actor.obs_normalization=cfg.critic.obs_normalization=False
    profile=provenance()["profile"]
    cfg.num_steps_per_env=profile["num_steps_per_env"]
    for key in ("num_learning_epochs","num_mini_batches","learning_rate","schedule","entropy_coef","clip_param"):
        setattr(cfg.algorithm,key,profile[key])
    cfg.algorithm.desired_kl=None
    if goal_task(getattr(env,'args',None)):cfg.algorithm.gamma=goal_reach.ppo_gamma()  # trainlog 114: .995 for the approach skill
    from importlib.metadata import version
    cfg=handle_deprecated_rsl_rl_cfg(cfg,version("rsl-rl-lib")).to_dict()
    # the mirror loss stays with the 1114 layout: at 0.05 it raised falls and kept the bias (stage-7 2400); planned stepping has no mirror map
    if goal_task(getattr(env,"args",None)) and goal_reach.ONBOARD_PERCEPTION and not goal_reach.PLANNED_STEPPING and goal_reach.MIRROR_LOSS_COEFF>0 and hasattr(getattr(env,"env",None),"scene"):
        cfg["algorithm"]["symmetry_cfg"]=mirror_cfg(env)
    runner=OnPolicyRunner(env,cfg,log_dir=str(log_root(folder)) if folder else None,device=env.device)
    if getattr(runner.alg,"symmetry",None) is not None:
        import types
        from loadshift_q import mirror
        runner.alg.symmetry.compute_loss=types.MethodType(mirror.sampled_compute_loss(goal_reach.MIRROR_SAMPLE),runner.alg.symmetry)
    return runner

def mirror_cfg(env):
    """rsl_rl symmetry config: mirror loss only (2026-10-26; data augmentation would double the update batch, about 1 GB of GPU memory).
    Joint and foot names come from the running env: actions and the history follow the action term's joint order, the joint_pos and joint_vel
    observations their own asset_cfg order (2026-10-26: the action order [0, 3, 6, 9, ...] is not the articulation order)."""
    from loadshift_q import mirror
    inner=env.env;robot=inner.scene['robot'];names=list(robot.joint_names)
    order=lambda ids:list(range(len(names))) if ids is None or isinstance(ids,slice) else [int(i) for i in ids]
    action=[names[i] for i in order(inner.action_manager.get_term('joint_pos')._joint_ids)]
    observed=[]
    for term in ('joint_pos','joint_vel'):
        asset=getattr(inner.cfg.observations.policy,term).params.get('asset_cfg')
        observed.append([names[i] for i in order(getattr(asset,'joint_ids',None))])
    if observed[0]!=observed[1]:raise ValueError(f'mirror: joint_pos and joint_vel observe different orders {observed}')
    names=action
    sensor=inner.scene['contact_forces'];foot=getattr(inner,'foot_sensor_ids',None)
    foot=[int(i) for i in (foot.tolist() if hasattr(foot,'tolist') else foot)]
    maps=mirror.build(names,[sensor.body_names[i] for i in foot],goal_reach.scan_offsets('cpu').numpy(),goal_reach.scan_offsets('cpu',True).numpy(),observed_joint_names=observed[0])
    print(json.dumps({"mirror":{"version":mirror.VERSION,"coeff":goal_reach.MIRROR_LOSS_COEFF,"action_joints":names,"observed_joints":observed[0],"feet":[sensor.body_names[i] for i in foot]}}),flush=True)
    return dict(use_data_augmentation=False,use_mirror_loss=True,mirror_loss_coeff=goal_reach.MIRROR_LOSS_COEFF,data_augmentation_func=mirror.Mirror(maps,env.device))

def load_policy(runner,path,pretrained=False,upgrade=False):
    """Load a policy into the runner's network, whose input width (49 or 300) is the env's observation layout.

    The official teacher is padded to that width with zero input columns. A perceptive checkpoint loads with strict shapes into the 300-input network, a
    legacy one into the 49-input network (replaying and evaluating a frozen legacy policy), or, with upgrade (the one-time --perception-upgrade),
    into the 300-input network through expand_policy_inputs: same outputs, zero columns for the new inputs, optimizer moments padded to match."""
    import torch
    path=resolve_path(path)
    saved=torch.load(path,map_location=runner.device,weights_only=True)
    width=runner.alg.get_policy().obs_dim
    if pretrained:
        saved=goal_reach.expand_rough(saved) if width==goal_reach.INPUTS else convert_legacy_flat(saved,docking=runner.env.unwrapped.cfg.docking_required,inputs=width)
        runner.alg.load(saved,{"actor":True,"critic":True,"iteration":False},strict=True)
        runner.current_learning_iteration=0
        return saved
    schema=(saved.get("infos") or {}).get("schema")
    if width==goal_reach.INPUTS or schema==goal_reach.SCHEMA:
        if width!=goal_reach.INPUTS or schema!=goal_reach.SCHEMA:raise ValueError('Cannot mix delivery and goal-reach-v1 policies')
        widened=False
        if saved["actor_state_dict"]["mlp.0.weight"].shape[1] in goal_reach.WIDENABLE:
            # 2026-10-14: a 701- or 704-input goal-reach policy gets the missing near-goal inputs as zero columns (same actions and values), optimizer kept
            saved=goal_reach.expand_near_goal(saved);widened=True
            print(json.dumps({"near_goal_upgrade":{"checkpoint":str(path),"from_inputs":saved["infos"]["near_goal_upgrade"]["from"],"to_inputs":goal_reach.INPUTS_706}}),flush=True)
        if goal_reach.ONBOARD_PERCEPTION and saved["actor_state_dict"]["mlp.0.weight"].shape[1]==goal_reach.INPUTS_706:
            # 2026-10-23: the ground-truth policy becomes the onboard-perception student (known flags, ground truth to the critic only)
            saved=goal_reach.expand_onboard(saved);widened=True
            print(json.dumps({"onboard_upgrade":{"checkpoint":str(path),**saved["infos"]["onboard_upgrade"]}}),flush=True)
        if goal_reach.PLANNED_STEPPING and saved["actor_state_dict"]["mlp.0.weight"].shape[1]==goal_reach.INPUTS_1114:
            # 2026-10-28: the onboard student gets the planned route and footholds as zero columns (same actions and values)
            saved=goal_reach.expand_plan(saved);widened=True
            print(json.dumps({"plan_upgrade":{"checkpoint":str(path),**saved["infos"]["plan_upgrade"]}}),flush=True)
        if widened:
            runner.alg.load(saved,None,True)
            runner.current_learning_iteration=saved["iter"]
            return saved
        runner.load(str(path),map_location=runner.device)
        return saved
    if schema not in SCHEMAS:raise ValueError("Delivery checkpoint schema mismatch")
    if schema==LEGACY_SCHEMA and width==ACTOR_INPUTS:
        if not upgrade:raise ValueError(f"The checkpoint is a legacy {LEGACY_ACTOR_INPUTS}-input policy and this env gives the policy {width} inputs: migrate it once with "
            "--perception-upgrade (continue/correct), or evaluate it with perception off")
        saved=expand_policy_inputs(saved)
        runner.alg.load(saved,None,True)
        runner.current_learning_iteration=saved["iter"]
        return saved
    if (schema==SCHEMA)!=(width==ACTOR_INPUTS):raise ValueError(f"Delivery checkpoint schema {schema} does not fit an env whose policy takes {width} inputs")
    runner.load(str(path),map_location=runner.device)
    return saved

def approach_line(state):
    """The stage speed budget as the physics reported it with this snapshot; a budget that is not reported is shown as such, never assumed met."""
    spent,deadline,verified=(state.get(key) for key in SPEED_KEYS)
    if deadline is None:return "Approach speed: no stage budget reported"
    verdict="pending" if spent is None or verified is None else ("verified" if verified else "NOT verified")  # no supported stop yet: nothing to judge
    return f"Approach {'n/a' if spent is None else f'{spent:.1f}s'} of {deadline:.1f}s allowed | speed {verdict}"

def settle_tag(state):
    """Settle phase of one goal-reach row (v5) for the clip HUD: the stance offset while the policy tidies, then the scripted lowering."""
    if 'scripted_action' not in state:return 'n/a'  # a row of goal-reach-v4 or earlier has no settle phase
    offset=state.get('stance_offset_m')
    shown='' if offset is None else f" {offset:.2f}m"
    if state.get('scripted_action'):return 'done' if state.get('settled') else 'timeout'
    if state.get('settled'):return 'done'
    return 'active'+shown if state.get('arrived') else '-'

def hud_lines(checkpoint,level,seed,t,state):
    """The rows drawn over every frame of a labeled clip."""
    if state.get('task')==goal_reach.TASK:
        return [f"{Path(checkpoint).name} | Stage {level+1} | seed {seed} | {t:.2f}s | goal {state['distance']:.2f}m",
            f"Remaining {state['remaining_time_s']:.2f}s | geodesic {state['geodesic_distance_m']:.2f}m | alpha {state['alpha']:.3f}",
            f"Roll {state['roll_deg']:.1f} Pitch {state['pitch_deg']:.1f} | Cargo XYZ {state['cargo_relative']}",
            f"Arrival {state.get('arrival_time_s')} | {state.get('dock_phase','approach')} | settle {settle_tag(state)} | belly hold {'verified' if state.get('docking_verified') else 'not yet'}"]
    return [f"{Path(checkpoint).name} | Stage {level+1} | {state.get('dock_phase','gait')} | seed {seed} | {t:.2f}s | goal {state['distance']:.2f}m",
        "GREEN = commanded velocity   BLUE = actual velocity   YELLOW = destination",
        f"Roll {state['roll_deg']:.1f} Pitch {state['pitch_deg']:.1f} | Cargo XYZ "+str([round(v,3) for v in state['cargo_relative']]),approach_line(state),
        f"STOP: qualified {state.get('qualified_stop_s',0):.2f}/0.50s | diagnostic still feet {state.get('settled_feet_supported','?')}/4 | circle diagnostic inside {state.get('feet_in_goal','?')}/4 in-circle contact {state.get('supported_feet_in_goal','?')}/4",
        "Foot goal distances [m] "+str([round(v,3) for v in state.get('foot_goal_distances_m',[])])+" | contact "+str(state.get('foot_contacts',[]))]

PLAN_INSET_PX,PLAN_INSET_M=240,1.6  # planned stepping (2026-10-28): the top-view inset, metres from the base to its edge
PLAN_FOOT_COLORS=((31,119,180),(23,190,207),(214,39,40),(255,127,14))  # LF, LH, RF, RH

def draw_plan_inset(draw,state,corner):
    """Planned stepping: a base-centred top view (forward up) of the route waypoints (white), each foot's planned foothold (ring in the
    foot's colour; the swinging foot's frozen one; grey ring = not feasible) and the feet (dot, filled when in contact). Rows without the
    plan fields draw nothing. Returns True when drawn."""
    import math
    feet=state.get('feet_xyz');plan=state.get('plan_swing_footholds') or state.get('plan_footholds');base=state.get('position')
    if not feet or not plan or not base:return False
    yaw=state.get('base_yaw_rad') or 0.;c,s=math.cos(yaw),math.sin(yaw);x0,y0=corner;half=PLAN_INSET_PX/2;k=half/PLAN_INSET_M
    def px(p):
        dx,dy=p[0]-base[0],p[1]-base[1];fx,fy=c*dx+s*dy,-s*dx+c*dy  # base yaw frame: forward fx, left fy
        return x0+half-fy*k,y0+half-fx*k
    draw.rectangle((x0,y0,x0+PLAN_INSET_PX,y0+PLAN_INSET_PX),fill=(15,20,28),outline=(90,90,90))
    way=[px(w) for w in state.get('plan_waypoints') or []]
    if way:draw.line([px(base)]+way,fill=(235,235,235),width=2)
    feasible=state.get('plan_feasible') or [True]*4;contacts=state.get('foot_contacts') or [True]*4
    for f in range(4):
        u,v=px(plan[f]);r=7;draw.ellipse((u-r,v-r,u+r,v+r),outline=PLAN_FOOT_COLORS[f] if feasible[f] else (120,120,120),width=2)
        a,b=px(feet[f]);r=5;draw.ellipse((a-r,b-r,a+r,b+r),fill=PLAN_FOOT_COLORS[f] if contacts[f] else None,outline=PLAN_FOOT_COLORS[f],width=2)
    u,v=px(base);draw.polygon([(u,v-9),(u-6,v+6),(u+6,v+6)],outline=(255,215,0))
    return True

def annotate_video(video,rows,checkpoint,level,seed):
    """Label renderer frames with their synchronized state; preserve the raw recorder clip."""
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    from moviepy.editor import VideoFileClip
    try:font=ImageFont.truetype("C:/Windows/Fonts/consola.ttf",19)
    except OSError:font=ImageFont.load_default()
    def label(get_frame,t):
        frame=Image.fromarray(get_frame(t));draw=ImageDraw.Draw(frame)
        lines=hud_lines(checkpoint,level,seed,t,rows[min(int(t/.02),len(rows)-1)])
        draw.rectangle((0,0,frame.width,7+23*len(lines)),fill=(15,20,28))
        for row,text in enumerate(lines):draw.text((12,6+23*row),text,font=font,fill="white")
        draw_plan_inset(draw,rows[min(int(t/.02),len(rows)-1)],(frame.width-PLAN_INSET_PX-12,frame.height-PLAN_INSET_PX-12))
        return np.asarray(frame)
    target=video.with_name("mission-labeled.mp4")
    with VideoFileClip(str(video)) as clip:
        labeled=clip.fl(label)
        labeled.write_videofile(str(target),codec="libx264",audio=False,logger=None)
        labeled.close()
    return target

def clamp_dock_std(runner):
    """Skill policies: keep the action std at or under goal_reach.DOCK_SKILL_STD_MAX (dock skill, 6112) or goal_reach.APPROACH_STD_MAX
    (approach skill, stage-4 1000); no-op otherwise."""
    limit=goal_reach.DOCK_SKILL_STD_MAX if goal_reach.DOCK_SKILL else goal_reach.APPROACH_STD_MAX if goal_reach.APPROACH_SKILL else None
    if limit is None:return
    import torch
    with torch.no_grad():runner.alg.actor.distribution.std_param.clamp_(max=limit)


VALIDATION_STEPS=1000  # dock-skill boundary validation: the step cap until the first step sets the mission time limits (validation_steps)


def validation_steps(env):
    """Step cap of a boundary validation batch (stage-4 600 review, 2026-10-16): the longest formal time limit in the batch (reach_limit: the
    approach deadline + margin of the criteria) + the docking time + 1 s. The earlier 20 s cap was not a criterion and stopped missions whose
    formal deadline was 33-52 s. The loop still ends early when every world has finished its first mission (env.rebuilt)."""
    import math
    limit=getattr(env,'reach_limit',None)
    if limit is None:return VALIDATION_STEPS
    return int(math.ceil((float(limit.max())+goal_reach.DOCK_TIME_S+1.)/env.step_dt))


def save_stop_bank(env,folder,completed):
    """Dock skill (2026-10-14): write the qualified full-mission stop poses the training env collected to stop-states.pt (no-op without any)."""
    import torch
    inner=getattr(getattr(env,"env",None),"unwrapped",getattr(env,"env",None))
    count=int(getattr(inner,"stop_bank_count",0) or 0)
    if not count:return None
    bank=inner.stop_bank[:min(count,len(inner.stop_bank))].detach().cpu()
    path=Path(folder)/"stop-states.pt";torch.save({"joint_pos":bank,"joint_names":list(inner.scene["robot"].joint_names),"count":count,
        "policy_completed_updates":completed},path)
    return path


def dock_skill_record():
    """infos.dock_skill of a docking-skill checkpoint: the frozen locomotion policy (repo-relative path, SHA-256) and the start-pose bank."""
    approach,bank=ROOT/goal_reach.DOCK_SKILL_APPROACH,ROOT/goal_reach.DOCK_SKILL_BANK
    return {"approach":goal_reach.DOCK_SKILL_APPROACH,"approach_sha256":digest(approach),"bank":goal_reach.DOCK_SKILL_BANK,"bank_sha256":digest(bank),
            "mix":list(goal_reach.DOCK_SKILL_MIX)}


def approach_skill_record():
    """infos.approach_skill (2026-10-15): this checkpoint is the approach policy; the frozen docking policy runs after the qualified stop."""
    dock=ROOT/goal_reach.DOCK_SKILL_POLICY
    return {"dock":goal_reach.DOCK_SKILL_POLICY,"dock_sha256":digest(dock)}


def approach_policy(env,saved):
    """Skill pair of a checkpoint: (partner policy, role of the checkpoint) or (None, None) for an ordinary single-policy checkpoint.
    infos.dock_skill (2026-10-14): the checkpoint docks, its frozen approach policy runs until the qualified stop. infos.approach_skill
    (2026-10-15): the checkpoint approaches, its frozen docking policy runs after the qualified stop."""
    infos=((saved or {}).get("infos") or {}) if isinstance(saved,dict) else {}
    for key,role,field in (("dock_skill","dock","approach"),("approach_skill","approach","dock")):
        skill=infos.get(key)
        if skill:
            path=ROOT/skill[field]
            if digest(path)!=skill[field+"_sha256"]:raise ValueError(f"Partner policy {path} does not match the checkpoint's {key} record")
            runner=runner_for(env);load_policy(runner,path,False)
            return runner.get_inference_policy(env.device),role
    return None,None


def run_trial(local,trial,checkpoint,pretrained,baseline,round_index,abort=None):
    """One recorded full mission of the frozen policy in a single world. Raises on any capture or recording failure."""
    import torch
    import imageio.v2 as imageio
    import numpy as np
    trial.mkdir(parents=True,exist_ok=False)
    env=EpisodeEnv(local,trial,baseline=baseline,record_dir=trial)
    env.env.completed_updates=getattr(local,"display_completed",0)
    try:
        runner=runner_for(env);saved=load_policy(runner,checkpoint,pretrained)
        policy=runner.get_inference_policy(env.device)
        partner,role=approach_policy(env,saved)
        rows=[];teacher_obs=[];teacher_actions=[];teacher_applied=[];env.env.camera_mode="overview"
        with torch.inference_mode():
            for step in range(env.max_episode_length if local.distance>=5. else MISSION_STEPS):
                if env.env.stop_requested or (abort is not None and abort()):raise KeyboardInterrupt("Stop requested during evidence generation")
                obs=env.get_observations()
                if partner is None:action=policy(obs)
                else:action=policy(obs) if bool(env.env.dock.phase[0]>=2)==(role=='dock') else partner(obs)  # skill pair: switch at the qualified stop
                if not baseline:
                    teacher_obs.append(obs["policy"][0].detach().cpu().numpy().copy())
                    teacher_actions.append(action[0].detach().cpu().numpy().copy())
                result=env.step(action)
                if not baseline:teacher_applied.append(env.env.action_manager.action[0].detach().cpu().numpy().copy())
                snapshot=env.history[-1] if bool(result[2][0]) else env.env.snapshot()
                if hasattr(env,'terrain_vertices') and snapshot.get('belly_bottom_position'):
                    from loadshift_q.terrain_lookup import surface_heights
                    import numpy as np
                    points=np.asarray([snapshot['belly_bottom_position'],*snapshot.get('foot_positions_w',[])])
                    try:
                        heights=surface_heights(env.terrain_vertices,env.terrain_faces,points[:,:2],tile_size=(8.,8.)).tolist()
                    except ValueError:
                        heights=[]
                        for point in points:
                            try:height=float(surface_heights(env.terrain_vertices,env.terrain_faces,point[None,:2],tile_size=(8.,8.))[0])
                            except ValueError:height=None  # actual void/outside mesh, never fake a ground height
                            heights.append(height)
                    snapshot['belly_local_ground_m']=heights[0]
                    snapshot['belly_clearance_local_m']=None if heights[0] is None else float(points[0,2]-heights[0])
                    snapshot['foot_local_ground_m']=heights[1:]
                rows.append(snapshot)
                # Capture multiple views at fixed times, including failures.
                env.env.camera_mode="follow" if snapshot.get("dock_phase") in ("lower","hold","done") else "overview"
                env.env._camera()
                if bool(result[2][0]): break
        steps=step+1;scenario=env.scenario;audit=env.audit
        manager=env.env.termination_manager  # the terms of the final step, read before the env closes (P0-C)
        termination=dict(ended_by_termination=bool(result[2][0]),terms={name:bool(manager.get_term(name)[0]) for name in manager.active_terms})
        recorder=env.cfg.video_recorders[0]
    finally:env.close()
    outcome=rows[-1];seed=scenario["seed"];level=local.level
    video=trial/"mission_0000.mp4"
    if not video.is_file():raise RuntimeError("Evaluation video missing")
    reader=imageio.get_reader(video);raw_frames=reader.count_frames();raw_shape=reader.get_data(0).shape;reader.close()
    recording=audit.summary(steps,recorder.frame_stride,recorder.video_length,raw_frames,raw_shape)
    record={"seed":seed,"round":round_index,
        "success":outcome["arrived"] and speed_ok(outcome) and not outcome.get("unsafe_body_contact",False) and (baseline or not outcome["cargo_lost"]),
        "fall":outcome.get("unsafe_body_contact",False) or max(abs(outcome["roll_deg"]),abs(outcome["pitch_deg"]))>45,
        "cargo_loss":False if baseline else outcome["cargo_lost"],"final_distance":outcome["distance"],
        "max_tilt_deg":max(max(abs(r["roll_deg"]),abs(r["pitch_deg"])) for r in rows),
        "duration_s":steps*.02,"scenario":scenario,"mission_distance":rows[0].get('mission_distance',local.distance),
        **({"cargo_mass":rows[0].get('cargo_mass')} if goal_task(local) else {})}
    record.update({key:outcome[key] for key in ("docking_required","docking_verified","hold_s","touchdown_speed")})
    record.update({key:outcome.get(key) for key in ("docking_contract","belly_clearance_m","belly_bottom_position")})
    record.update({key:outcome.get(key) for key in ('qualified_stop_s','feet_in_goal','supported_feet_in_goal','settled_feet_in_goal','settled_feet_supported','foot_measurement_valid')})
    # Formal evidence must carry the speed fields: a snapshot without them fails here, loudly, not as a READY set no gate can accept.
    record.update({key:outcome.get(key) if baseline else outcome[key] for key in SPEED_KEYS})
    if goal_task(local):
        # Transport fields cover the rows up to the first arrival (P0-A). The scripted belly lowering after it (gating under goal-reach-v2,
        # a diagnostic under v3): its fall, cargo loss and verified 1 s hold are recorded beside the transport fields.
        # goal-reach-v5: between the arrival and the scripted lowering the policy runs the settle phase. Its fall and cargo loss are recorded
        # apart (settle_*, a diagnostic; the success rule stays v4's), so they are not mistaken for a scripted-lowering fall (docking_fall).
        transport,settle,docking=(goal_reach.phase_outcome(part) for part in goal_reach.split_phases(rows))
        record.update(fall=transport['fall'],cargo_loss=transport['cargo_loss'],max_tilt_deg=transport['max_tilt_deg'],body_contact=transport['body_contact'])
        record.update({key:outcome.get(key) for key in (*goal_reach.METRICS,'arrived','time_limit_s','alpha')})
        record['docking_diagnostic']={**(outcome.get('docking_diagnostic') or {}),'post_arrival':docking,'settle':settle}
        record.update(goal_reach.settle_summary(rows))
        record.update(docking_fall=docking['fall'],docking_cargo_loss=docking['cargo_loss'],docking_verified=any(r.get('docking_verified') for r in rows))
        record.update(task=goal_reach.TASK,success=goal_reach.numeric_success(record,rows))
    series=trial/"timeseries.json";write_json(series,rows,sanitize=True)
    from loadshift_q.learning_diagnostics import diagnose_mission
    record['learning_diagnostics']=diagnose_mission(rows,record)
    if not recording["complete"]:
        # A resized, substituted or short clip can never certify anything and must not get a READY marker: keep it as a partial, retry later.
        write_json(trial/"recording-incomplete.json",recording)
        raise RuntimeError("Recording incomplete (kept as a partial, retried later): "+json.dumps({key:recording[key] for key in
            ("frames_resized","frames_missing","source_sizes","frames_expected","frames_in_video","video_size_ok","window")}))
    if teacher_obs:
        # Every formal mission keeps the policy's actual inputs and actions, failures included, so a failure can be traced to what the
        # policy saw, what it commanded and what ended the mission (P0-C). Only a numeric pass also gets the teacher manifest below.
        data_path=trial/"policy-io.npz"
        np.savez_compressed(data_path,actor_observation=np.asarray(teacher_obs,dtype=np.float32),
            raw_policy_action=np.asarray(teacher_actions,dtype=np.float32),applied_normalized_action=np.asarray(teacher_applied,dtype=np.float32),
            measured_time_s=np.asarray([r['time_s'] for r in rows],dtype=np.float64))
        sha=digest(data_path)
        phases=[(r['time_s'],r.get('dock_phase')) for i,r in enumerate(rows) if i==0 or r.get('dock_phase')!=rows[i-1].get('dock_phase')]
        write_json(trial/"policy-io.json",dict(schema=f"actor{teacher_obs[0].shape[0]}-action12-policy-io-v1",checkpoint_sha256=digest(checkpoint),
            purpose="diagnostic record of every formal mission; not teacher data",samples=len(teacher_obs),control_steps=steps,
            actor_observation_dim=int(teacher_obs[0].shape[0]),action_dim=int(teacher_actions[0].shape[0]),control_dt=.02,
            actor_observation_normalization=False,deterministic_policy=True,numeric_success=record["success"],termination=termination,
            dock_phase_changes=phases,timeseries=series.name,dataset=data_path.name,dataset_sha256=sha))
        record["policy_io"]={"path":data_path.relative_to(trial.parent).as_posix(),"sha256":sha,"samples":len(teacher_obs),"termination":termination}
    if teacher_obs and record["success"]:
        write_json(trial/"teacher-trajectory.json",dict(schema=f"actor{teacher_obs[0].shape[0]}-action12-trajectory-v1",checkpoint_sha256=digest(checkpoint),
            samples=len(teacher_obs),actor_observation_dim=int(teacher_obs[0].shape[0]),action_dim=int(teacher_actions[0].shape[0]),
            control_dt=.02,actor_observation_normalization=False,deterministic_policy=True,mission_distance=record["mission_distance"],
            passed_numeric_contract=record["success"],visual_review="pending",dataset=data_path.name,dataset_sha256=sha))
        record["teacher_trajectory"]={"path":data_path.relative_to(trial.parent).as_posix(),"sha256":sha,"numeric_success":record["success"]}
    labeled=annotate_video(video,rows,checkpoint,level,seed)
    # Paths are relative to the evidence directory so published copies verify themselves.
    relative=lambda path:path.relative_to(trial.parent).as_posix()
    record.update(video=relative(labeled),video_sha256=digest(labeled),raw_video=relative(video),raw_video_sha256=digest(video),
        timeseries=relative(series),timeseries_sha256=digest(series),recording=recording)
    # Publish sampled frames for Codex visual review; video remains the authoritative clip.
    reader=imageio.get_reader(labeled)
    total=reader.count_frames()
    for frame in sorted(set(range(0,total,25))|{total-1}):imageio.imwrite(trial/f"frame-{frame:04d}.png",reader.get_data(frame))
    reader.close()
    return record

def fresh_partial(folder):
    folder=Path(folder);index=1
    while (folder.with_name(f"{folder.name}.partial-{index}")).exists():index+=1
    return folder.with_name(f"{folder.name}.partial-{index}")

def publish_evidence(partial,target):
    """Rename a finished directory into place. Complete evidence is never overwritten; leftovers are never deleted."""
    partial=Path(partial);target=Path(target)
    if target.exists():
        if (target/"READY.json").exists() or any(target.iterdir()):raise FileExistsError(f"Evidence already exists, not overwritten: {target}")
        target.rmdir()
    replace(partial,target)

def evaluate(args,checkpoint,folder,pretrained=False,baseline=False,scope=CURRENT_STAGE,freeze_path=None,abort=None,completed=None):
    """Write one complete, hash-marked evidence directory at `folder`. Any failure leaves only a *.partial-N directory and raises."""
    import torch
    from checkpoint_workflow import prepare_hidden_gl
    if not args.gui:prepare_hidden_gl()
    provenance()
    checkpoint=resolve_path(checkpoint);folder=resolve_path(folder);schedule=getattr(args,"schedule",None) or Schedule()
    infos=torch.load(checkpoint,map_location="cpu",weights_only=True).get("infos") or {}
    if infos.get('schema')==goal_reach.SCHEMA:select_task(args,infos)
    settle_offset=goal_reach.curriculum_offset(infos) if goal_task(args) else None  # goal-reach-v6: the settle target of this checkpoint; one without it was trained to 0.12 m
    if completed is None:completed=0 if baseline or pretrained else stage_counter(infos)["stage_updates"]
    # A perceptive checkpoint is exam-ed in the 300-input world, with the grid of the exam terrain exactly as training builds it; a frozen legacy policy
    # and the official teacher keep the 49 (48) inputs they were trained on.
    perception=not (baseline or pretrained) and infos.get("schema") in (SCHEMA,goal_reach.SCHEMA)
    sha=digest(checkpoint);freeze_sha=None
    if freeze_path is not None:
        freeze=read_json(freeze_path) or {}
        if freeze.get("checkpoint_sha256")!=sha or freeze.get("completed_updates")!=completed:raise ValueError("Freeze record does not describe this checkpoint")
        freeze_sha=digest(freeze_path)
    kind="baseline" if baseline else scope
    missions=[(None,0)]*3 if baseline else mission_schedule(scope,args.level)
    seeds=evidence_seeds(sha,args.seed,completed,kind,len(missions))
    partial=fresh_partial(folder);partial.mkdir(parents=True)
    write_json(partial/"WRITING.json",{"pid":os.getpid(),"started_at":stamp(),"scope":kind,"checkpoint_sha256":sha,"missions":len(missions)})
    started=stamp();trials=[]
    try:
        try:
            for index,(round_index,level) in enumerate(missions):
                if abort is not None and abort():raise KeyboardInterrupt("Stop requested during evidence generation")
                local=argparse.Namespace(**vars(args));local.seed=seeds[index];local.level=level;local.episode_start=0;local.perception=perception
                if settle_offset is not None:local.settle_offset=settle_offset
                local.display_phase=(f"diagnostic {args.distance:g}m, source policy {completed}; not training" if getattr(args,"diagnostic_distance",None) is not None else f"boundary video: {kind} frozen {completed}; rollout paused");local.display_completed=completed
                trials.append(run_trial(local,partial/f"trial-{index}",checkpoint,pretrained,baseline,round_index,abort))
        finally:release_recording_window()
        report=jsonable({**task_fields(args,completed,evaluation=True),"schema":schema_for(args),"pipeline":PIPELINE,"observation_layout":layout_for(args) if perception else LEGACY_LAYOUT,"evidence_scope":kind,
            "gate_scope":"manual-full-sweep" if getattr(args,"manual_promotion_exam",False) else gate_scope(schedule,scope,completed,frozen=freeze_path is not None,baseline=baseline),
            "manual_promotion_exam":bool(getattr(args,"manual_promotion_exam",False)),
            "diagnostic_distance_m":getattr(args,"diagnostic_distance",None),
            "checkpoint":str(checkpoint.resolve()),"checkpoint_name":checkpoint.name,"checkpoint_sha256":sha,"freeze_sha256":freeze_sha,
            **({"settle_offset_m":settle_offset,"settle_offset_ref_m":goal_reach.SETTLE_OFFSET_REF,"stop_radius_m":goal_reach.STOP_RADIUS} if settle_offset is not None else {}),
            "level":args.level,"stage":args.level+1,"baseline":baseline,"trials":trials,"cargo_mass":args.cargo_mass,
            "mission_distance":args.distance,"mission_contract":"corner-5to8-v1" if args.distance>=5. else None,"docking_contract":contract_for(args),
            "master_seed":args.seed,"completed_updates":completed,"counter_scope":"stage",
            "smoke":schedule.smoke,"boundary_interval":schedule.interval,"sweep_interval":schedule.sweep,
            "generation":{"started_at":started,"finished_at":stamp(),"code_sha256":code_hashes(args),"code_drift":provenance_drift(args) if goal_task(args) else provenance_drift(),
                "profile_sha256":task_profile(args)["profile_sha256"],"asset_sha256":provenance()["asset_sha256"],"frame_size":list(FRAME_SIZE),"missions":len(missions)}})
        report["evaluation_sha256"]=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()
        write_json(partial/"evaluation.json",report)
        write_json(partial/"visual-review.json",{"checkpoint_sha256":sha,"evaluation_sha256":report["evaluation_sha256"],"scope":kind,
            "verdict":"pending","reviewer":"","evidence":[],"criteria":(["goal arrival within deadline","no fall","cargo retention","supported stop inside the destination circle (goal-reach-v10; training: the stop bonus scales with centring and stance, a continuous pull to the centre, a stall cost at every distance, the stop qualifies only in the nominal stance)","settle phase: the policy tidies its stance after the stop (diagnostic; target = the checkpoint's curriculum value, 0.12 m result beside it)","scripted belly lowering and 1 s hold, gait: diagnostic"] if goal_task(args) else ["goal-directed walking","supported stop before lowering",f"controlled leg folding; measured belly clearance within {BELLY_CLEARANCE_MAX*100:g}cm inside circle","cargo retention","stable near-ground hold for 1s; contact optional"]),
            "required":"Review full success/failure clips and synchronized timeseries; never approve on metrics alone"})
        (partial/"WRITING.json").unlink()
        write_ready(partial,scope=kind,gate_scope=report["gate_scope"],checkpoint_name=checkpoint.name,checkpoint_sha256=sha,freeze_sha256=freeze_sha,
            completed_updates=completed,level=args.level,evaluation_sha256=report["evaluation_sha256"],missions=len(missions),
            recording_complete=all((t.get("recording") or {}).get("complete") is True for t in trials),**task_fields(args,completed,evaluation=True))
        publish_evidence(partial,folder)
    except KeyboardInterrupt as exc:
        write_json(partial/"INTERRUPTED.json",{"at":stamp(),"reason":str(exc),"missions_done":len(trials)})
        raise
    except Exception as exc:
        write_json(partial/"FAILED.json",{"at":stamp(),"error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc()[-6000:],"missions_done":len(trials)})
        raise
    return report

class Trainer:
    """Persistent stage-local PPO loop on one GPU. Only a human stop, an applied repair or an applied stage change ends it.

    Every stage-local update count that the schedule marks (500n full sweep) freezes model_N.pt and generates
    evidence from that exact file on the same GPU, then learning continues. Evidence failures are recorded and retried.
    """
    def __init__(self,args,folder,checkpoint,pretrained=False):
        self.args=args;self.folder=resolve_path(folder);self.checkpoint=resolve_path(checkpoint);self.pretrained=pretrained
        self.schedule=getattr(args,"schedule",None) or Schedule()
        self.queue=EvidenceQueue();self.rejected=set()
        self.env=None;self.runner=None;self.obs=None;self.safe_state=None;self.source_hash=None
        self.completed=0;self.window_from=0;self.window_skip=0;self.phase="training"
        self.stage_request=None;self.pid=os.getpid();self.live_version=0;self.viewer=None
        self.settle_curriculum=goal_reach.SettleCurriculum()  # goal-reach-v6; prepare() takes the checkpoint's saved value
        self.terrain_curriculum=goal_reach.TerrainCurriculum(args.level+1)  # trainlog 132; prepare() takes the checkpoint's saved value
        self.gamma_rewarm=False;self.gamma_rewarm_until=None  # trainlog 114
        self.distill=None;self.teacher_params=None  # 2026-10-26 teacher-student distillation (goal_reach.DISTILL_UPDATES)
        self.init_durable()  # from args.rollback and the start count, before anything that can fail: an early failed start still records restored vs actual

    # -- native setup and per-update work (replaced by fakes in CPU tests) --
    def prepare(self):
        import torch
        args=self.args
        fixed=task_profile(args)  # code, fixed profile and asset are hashed once, here, before the lazily imported modules load
        saved=torch.load(self.checkpoint,map_location="cpu",weights_only=True)
        saved_profile=(saved.get("infos") or {}).get("profile_sha256")
        if not profile_matches(saved_profile,fixed["profile_sha256"],getattr(args,"profile_change",None)):
            raise ValueError("Frozen training profile changed; restore the saved profile before recovery, or record the user's change with --profile-change")
        if getattr(args,"episode_start",None) is None:
            args.episode_start=0 if self.pretrained else saved["infos"].get("next_episode",0)
        self.source_hash=digest(self.checkpoint)
        if goal_task(args):  # goal-reach-v6: the settle target and its window travel with the weights (continue, correct, rollback, stage change)
            self.settle_curriculum=goal_reach.SettleCurriculum.from_infos(saved.get("infos"));args.settle_offset=self.settle_curriculum.offset
            # trainlog 132: the terrain blend of this stage travels with the weights; another stage's (or none) starts the stage's curriculum
            self.terrain_curriculum=goal_reach.TerrainCurriculum.from_infos(saved.get("infos"),args.level+1);args.terrain_blend=self.terrain_curriculum.blend
            # trainlog 114: a checkpoint trained with another discount re-warms the critic (its values have the old scale)
            self.gamma_rewarm=float((saved.get("infos") or {}).get("ppo_gamma",.99))!=goal_reach.ppo_gamma()
            # 2026-10-23: the switch to onboard perception re-warms the critic longer (new ground-truth inputs start at zero weight)
            self.rewarm_updates=goal_reach.ONBOARD_REWARM_UPDATES if (saved.get("infos") or {}).get("observation_layout")!=goal_reach.LAYOUT and goal_reach.ONBOARD_PERCEPTION else goal_reach.GAMMA_REWARM_UPDATES
            self.gamma_rewarm=self.gamma_rewarm or self.rewarm_updates==goal_reach.ONBOARD_REWARM_UPDATES
            # 2026-10-26: distillation starts at the switch to onboard perception and travels with the checkpoint (infos.distill)
            infos=saved.get("infos") or {};switching=goal_reach.ONBOARD_PERCEPTION and infos.get("observation_layout")!=goal_reach.LAYOUT
            self.distill=dict(infos.get("distill") or {}) or ({"start":None,"teacher":str(self.checkpoint),"teacher_sha256":self.source_hash} if switching and goal_reach.DISTILL_UPDATES>0 else None)
            # trainlog 136: an earlier distillation record restarts once as DAgger (student executes, teacher labels, full stage ground)
            # trainlog 137: a record from another stage's checkpoint (alternative B: stage-7 model_5400) is over, not a DAgger restart
            if infos.get("distill") and not switching:self.distill=goal_reach.carried_distill(self.distill,infos.get("level"),args.level)
            if goal_reach.dagger_full_ground(self.distill):args.terrain_blend=1.
        self.init_durable((saved.get("infos") or {}).get("completed_updates"))
        if not self.schedule.smoke:  # a smoke or probe run never writes (or refreshes) the production pointer
            write_json(ROOT/"runs/delivery/active-run.json",{**task_fields(args,args.start_completed or 0),"schema":schema_for(args),"pipeline":PIPELINE,"run":str(self.folder.resolve()),"pid":os.getpid(),
                "logical_run":str(run_root(self.folder)),"session_id":getattr(args,"session_id",None),
                "level":args.level,"stage":args.level+1,"operation":args.mode,"started_at":stamp()})
        self.write_artifact_paths()  # where everything of this run will be generated, before anything below can fail
        torch.set_num_threads(fixed["profile"]["cpu_threads"])
        # A frozen boundary checkpoint this run continues from may still lack evidence; finish it before learning resumes.
        self.startup_evidence()
        self.env=EpisodeEnv(args,self.folder)
        self.write_manifest()
        upgrade=(getattr(args,"migration",None) or {}).get("kind")=="perception-upgrade"  # only a legacy source needs it; a perceptive one loads strictly
        self.runner=runner_for(self.env,self.folder,args.learning_rate);loaded=load_policy(self.runner,self.checkpoint,self.pretrained,**({"upgrade":True} if upgrade else {}))
        if not self.pretrained:
            def tensor_fingerprint(value):
                import hashlib
                h=hashlib.sha256()
                def add(x):
                    if torch.is_tensor(x):h.update(str(tuple(x.shape)).encode());h.update(str(x.dtype).encode());h.update(x.detach().cpu().contiguous().numpy().tobytes())
                    elif isinstance(x,dict):
                        for k in sorted(x,key=str):h.update(str(k).encode());add(x[k])
                    elif isinstance(x,(list,tuple)):
                        for v in x:add(v)
                    else:h.update(repr(x).encode())
                add(value);return h.hexdigest()
            restored=self.runner.alg.save()
            checks={k:tensor_fingerprint(loaded[k])==tensor_fingerprint(restored[k]) for k in ('actor_state_dict','critic_state_dict','optimizer_state_dict')}
            if not all(checks.values()):raise ValueError('Continuation did not preserve policy/critic/optimizer exactly')
            write_json(self.folder/'startup-preservation.json',dict(source_checkpoint=str(self.checkpoint),source_sha256=self.source_hash,
                exact_tensor_and_optimizer_checks=checks,start_completed_updates=args.start_completed,master_seed=args.seed,next_episode=args.episode_start,
                actor_observation_dim=goal_reach.INPUTS if goal_task(args) else ACTOR_INPUTS,headless=not bool(args.gui),learning_strategy=getattr(args,'learning_strategy',None)))
        if not goal_task(args):
            teacher=runner_for(TeacherView(self.env,LEGACY_ACTOR_INPUTS));load_policy(teacher,ROOT/"assets/pretrained/anymal-c-flat-official.pt",True)
            teacher.alg.eval_mode();self.env.teacher=teacher_policy(teacher.get_inference_policy(self.env.device))
        if self.pretrained and not goal_task(args):
            with torch.no_grad():self.runner.alg.actor.distribution.std_param.fill_(.15)
        if args.start_completed is not None:
            self.runner.current_learning_iteration=args.start_completed
        self.runner.alg.learning_rate=args.learning_rate
        for group in self.runner.alg.optimizer.param_groups:group["lr"]=args.learning_rate
        self.runner.logger.init_logging_writer()
        self.completed=self.window_from=self.runner.current_learning_iteration
        # 2026-11-02: any earlier run of this logical run counts; runs 113 and 114 each repeated the 4800 batch (1.75 h of GPU) because only their own folder was checked
        if goal_task(self.args) and (goal_reach.DOCK_SKILL or goal_reach.APPROACH_SKILL) and not self.schedule.smoke and self.schedule.scopes(self.args.start_completed or 0) and \
                not stage_validation_exists(self.folder,self.args.level,self.args.start_completed) and \
                (boundary_root(self.folder,self.args.level,self.args.start_completed)/f'model_{self.args.start_completed}.pt').exists():
            self.validate(self.args.start_completed)
        if goal_task(self.args) and goal_reach.APPROACH_SKILL and getattr(self.args,"validate_pair_at",None) and getattr(self.args,"validation_noise",None):
            # 2026-10-17 (stage-5 400 review): action-noise diagnostic. The same batch type runs with the approach policy's mean action plus
            # Gaussian noise of each std; each writes validation-<N>-noise<std>.json, which promotion_rule never reads.
            for noise in self.args.validation_noise:self.validate(self.args.validate_pair_at,noise=noise)
        elif goal_task(self.args) and goal_reach.APPROACH_SKILL and getattr(self.args,"validate_pair_at",None):
            # 2026-10-15: re-measure a docking boundary's pair (this approach checkpoint + the frozen docking policy) before learning starts
            self.validate(self.args.validate_pair_at)
        self.runner.alg.train_mode();self.obs=self.env.get_observations()
        self.snapshot_safe()
        if args.gui:
            self.gui_hook=self.runner.alg.optimizer.register_step_post_hook(lambda *_:self.render_actual_gui("PPO optimization (physics held)"))
            self.render_actual_gui("rollout",capture=True)

    def write_manifest(self):
        from loadshift_q.learning_strategy import strategy_metadata
        args=self.args;fixed=task_profile(args);run=self.folder.resolve()
        sampling=None
        if hasattr(self.env.env,'episode_sample_kind'):
            import torch
            e=self.env.env
            public=torch.where(e.episode_sample_kind==1,0,torch.where(e.episode_sample_kind==0,1,e.episode_transition_index+2))
            from loadshift_q.learning_strategy import TRANSITION_DISTANCES
            distances=getattr(self.env.cfg,'transition_distances',None) or TRANSITION_DISTANCES
            kind_order=['full-mission','goal0m',*(f'near{d:.2f}m' for d in distances)]
            sampling=dict(public_episode_kind_counts=torch.bincount(public,minlength=len(kind_order)).cpu().tolist(),kind_order=kind_order)
        write_json(self.folder/"manifest.json",{**task_fields(args,args.start_completed or 0),"schema":schema_for(args),"pipeline":PIPELINE,"controller":"PPO initialized from reviewed ANYmal C gait",
            "physics":"Newton/MJWarp","physics_dt":.005,"control_dt":.02,"num_envs":self.env.num_envs,"level":args.level,"stage":args.level+1,
            "operation":args.mode,"counter_scope":"stage","start_completed":args.start_completed,"docking_contract":contract_for(args),"power_mode":getattr(args,"power_mode_record",None),"frozen_profile":fixed["profile"],"profile_sha256":fixed["profile_sha256"],
            "runtime_mode":fixed["runtime_mode"],"runtime_sha256":fixed["runtime_sha256"],
            "source_run":str(args.source_run) if getattr(args,"source_run",None) is not None else None,"session_id":getattr(args,"session_id",None),
            "mass":args.cargo_mass,"mission_distance":args.distance,"source_checkpoint_sha256":self.source_hash,
            "learning_strategy":strategy_for(args),
            "terrain_batch_layout":getattr(self.env.cfg,"terrain_batch_layout",None),
            "initial_sampling":sampling,
            "migration":getattr(args,"migration",None),"stage_entry":getattr(args,"stage_entry",None),"rollback":getattr(args,"rollback",None),
            "retry_episode":getattr(args,"retry_episode",None),
            "artifact_paths":str(run/"artifact-paths.json"),"evidence_index":str(run/"evidence-index.json"),
            "live_gui":{"requested":bool(args.gui),"gpu_jobs":1,"source":"actual GPU learning batch state","selected_env":0,"separate_physics":False,"policy_replay":False},
            "locked_stage_smoke":bool(getattr(args,"smoke_allow_locked_stage",False)),
            "asset_sha256":fixed["asset_sha256"],"code_drift":provenance_drift(args) if goal_task(args) else provenance_drift(),
            "evidence":{"interval":self.schedule.interval,"sweep_interval":self.schedule.sweep,"smoke":self.schedule.smoke,
                CURRENT_STAGE:"two fresh-seed full-route missions of this stage at every stage-local interval",
                FULL_SWEEP:"stages 1..current twice, same frozen checkpoint, at every sweep interval; promotion-eligible only after human-agent review"},
            "rough_terrain":"whole-batch collision-mesh rebuild at each rough reset; throughput ceiling UNVERIFIED and unmeasured",
            "actor_observations":("701 inputs: official 48 + fine 187 + goal 4 + remaining 1 + coarse 221 + history 240; critic shares policy and adds privileged 17" if goal_task(args) else f"{ACTOR_INPUTS} inputs ({OBSERVATION_LAYOUT}): 49 legacy inputs + goal_relative 4 + noisy height_scan 247 (sensor-like), simulator base velocity"),
            "code_sha256":fixed["code"],"code_sha256_meaning":"hashed once at process start, before the lazily imported modules loaded; later disk edits are code_drift"})

    def update(self):
        """One rollout plus PPO update; returns (loss, collect seconds, learn seconds)."""
        import torch
        from rsl_rl.utils import check_nan
        runner=self.runner;start=time.monotonic();clamp_dock_std(runner)
        distill=self.distill_active();teacher_actions=[];beta=goal_reach.distill_beta(self.completed,self.distill["start"],self.distill) if distill else 0.;executed=0.
        self.env.policy_updates=self.completed  # stamped on every episode that ends in this rollout (promotion_rule.tail_rows)
        if goal_task(self.args):
            if self.gamma_rewarm and self.gamma_rewarm_until is None:
                self.gamma_rewarm_until=self.completed+getattr(self,'rewarm_updates',goal_reach.GAMMA_REWARM_UPDATES)
                print(json.dumps({"gamma_rewarm":{"gamma":goal_reach.ppo_gamma(),"critic_only_until":self.gamma_rewarm_until}}),flush=True)
            goal_reach.critic_warmup(runner.alg,self.completed,new_stage=self.args.level==0,rewarm_until=self.gamma_rewarm_until)
            if distill:goal_reach.critic_warmup(runner.alg,0,new_stage=True)  # the actor learns only by imitation while distilling
            # A batch rebuilt during the last rollout made its env tensors inside inference mode; in-place writes to them must stay there (2026-10-11, update 37 crash).
            with torch.inference_mode():
                self.env.env.completed_updates=self.completed;self.env.env.settle_offset=self.settle_curriculum.offset;self.env.env._command()
                self.env.env.obs_buf=self.env.env.observation_manager.compute()
                self.obs=self.env.get_observations()
        with torch.inference_mode():
            for rollout_index in range(runner.cfg["num_steps_per_env"]):
                if self.args.gui:
                    self.env.env.training_phase="rollout"
                    self.env.env.rollout_step=rollout_index+1
                actions=runner.alg.act(self.obs)
                if distill:
                    labels=self.teacher_act(self.obs);teacher_actions.append(labels)
                    if beta>0:
                        chosen=torch.rand(len(actions),1,device=actions.device)<beta;executed+=float(chosen.float().mean())
                        actions=torch.where(chosen,labels,actions)
                self.obs,reward,dones,extras=self.env.step(actions)
                check_nan(self.obs,reward,dones)
                runner.alg.process_env_step(self.obs,reward,dones,extras)
                self.log_step(reward,dones,extras)
            collected=time.monotonic()-start
            runner.alg.compute_returns(self.obs)
        self.render_actual_gui("PPO optimization (physics held)")
        bc=self.imitate(teacher_actions) if distill else None
        start=time.monotonic();loss=runner.alg.update();learned=time.monotonic()-start
        if bc is not None:
            loss.update(distill_bc=bc,distill_beta=beta,distill_teacher_executed=executed/max(1,len(teacher_actions)))
        clamp_dock_std(runner)
        if goal_task(self.args):loss.update(alpha=goal_reach.alpha(self.completed,level=self.args.level),critic_warmup=float((self.completed<100 and self.args.level==0) or (self.gamma_rewarm_until is not None and self.completed<self.gamma_rewarm_until)))
        self.env.pacer.pause(start)
        if not all(bool(torch.isfinite(p).all()) for p in runner.alg.actor.parameters()):raise ValueError("Nonfinite actor weights")
        return loss,collected,learned

    def distill_active(self):
        d=getattr(self,"distill",None)
        if not (goal_task(self.args) and d) or d.get("done"):return False
        if d.get("start") is None:d.update(start=self.completed,level=self.args.level)  # the first update of the switch, in this stage's count
        if goal_reach.distill_finished(d,self.completed,self.args.level):  # trainlog 133: an old stage's or a passed window never runs again
            d["done"]=True;print(json.dumps({"distill_done":{**d,"completed":self.completed,"current_level":self.args.level}}),flush=True)
            # trainlog 134: while distilling the critic fitted the teacher's returns; it alone re-fits on the student's rollouts first
            self.gamma_rewarm=True;self.gamma_rewarm_until=None;self.rewarm_updates=goal_reach.ONBOARD_REWARM_UPDATES
            return False
        return goal_reach.distilling(self.completed,d["start"],d)

    def teacher_act(self,obs):
        """The ground-truth teacher's mean action on obs (2026-10-26): its 706-input actor, padded with zero columns for the onboard flags,
        run through the student's module on the student's observations with the ground-truth scans put back."""
        import torch
        from tensordict import TensorDict
        if self.teacher_params is None:
            saved=torch.load(self.distill["teacher"],map_location=self.env.device,weights_only=False)
            params={k:v.to(self.env.device) for k,v in saved["actor_state_dict"].items()}
            self.teacher_params=goal_reach.pad_partner(params,self.runner.alg.actor.state_dict()["mlp.0.weight"].shape[1])
            window,beta0,beta_updates=goal_reach.distill_schedule(self.distill)
            print(json.dumps({"distill":{**self.distill,"until":self.distill["start"]+window,"beta0":beta0,"beta_updates":beta_updates}}),flush=True)
        view=goal_reach.teacher_view(obs["policy"],obs["privileged"])
        return torch.func.functional_call(self.runner.alg.actor,self.teacher_params,(TensorDict({"policy":view},batch_size=[len(view)]),))

    def imitate(self,teacher_actions):
        """Behaviour cloning of the rollout: the student's mean action on its own stored observations regresses onto the teacher's labels."""
        import torch
        from tensordict import TensorDict
        actor=self.runner.alg.actor;params=[p for p in actor.parameters()]
        for p in params:p.requires_grad_(True)
        if getattr(self,"bc_optimizer",None) is None:self.bc_optimizer=torch.optim.Adam(params,lr=goal_reach.DISTILL_LR)
        stored=self.runner.alg.storage.observations["policy"];obs=stored.reshape(-1,stored.shape[-1]).clone()
        labels=torch.stack(teacher_actions).reshape(-1,teacher_actions[0].shape[-1]).clone()
        size=len(obs)//goal_reach.DISTILL_MINIBATCHES;total=0.;steps=0
        for _ in range(goal_reach.DISTILL_EPOCHS):
            order=torch.randperm(len(obs),device=obs.device)
            for k in range(goal_reach.DISTILL_MINIBATCHES):
                index=order[k*size:(k+1)*size]
                mean=actor(TensorDict({"policy":obs[index]},batch_size=[len(index)]))
                loss=(mean-labels[index]).square().mean()
                self.bc_optimizer.zero_grad(set_to_none=True);loss.backward();self.bc_optimizer.step()
                total+=float(loss);steps+=1
        for p in params:p.requires_grad_(False);p.grad=None
        return total/max(1,steps)

    def log_step(self,reward,dones,extras):
        """Logging counts each finished rough world once, as the real episode it was (absorbed steps are not episodes), and starts clean after a batch rebuild."""
        logger=self.runner.logger;fresh=getattr(self.env,"fresh",None)
        logger.process_env_step(reward,dones if fresh is None else fresh.long(),extras,None)
        if getattr(self.env,"rebuilt",False):
            logger.cur_reward_sum[:]=0;logger.cur_episode_length[:]=0

    def snapshot_safe(self):
        """Weights and optimizer after the last completed update. Taken before the counter advances, so count and state never disagree."""
        import copy
        self.safe_state=copy.deepcopy(self.runner.alg.save())

    def commit(self,loss,collected,learned):
        """Record a completed update: logs, the live viewer's policy snapshot and the console line."""
        import torch
        runner=self.runner;env=self.env;completed=self.completed
        runner.current_learning_iteration=completed
        runner.logger.log(it=completed,start_it=0,total_it=self.schedule.next(completed),collect_time=collected,learn_time=learned,
            loss_dict=loss,learning_rate=runner.alg.learning_rate,action_std=runner.alg.get_policy().output_std,rnd_weight=None)
        env.completed_updates=env.env.completed_updates=completed
        if goal_task(self.args):self.advance_settle_curriculum(completed);self.advance_terrain_curriculum(completed)
        self.render_actual_gui("rollout",capture=True)
        print(json.dumps({"completed_updates":completed,"boundary":self.schedule.next(completed),"next_sweep":self.schedule.next(completed,FULL_SWEEP),
            "loss":loss,"collect_s":collected,"learn_s":learned,"transitions_per_s":env.num_envs*runner.cfg["num_steps_per_env"]/(collected+learned),
            "vram_peak_mib":torch.cuda.max_memory_reserved()/2**20,
            **({"settle_offset":self.settle_curriculum.offset,"terrain_blend":self.terrain_curriculum.blend,"map_terrain_blend":getattr(self.args,"terrain_blend",None)} if goal_task(self.args) else {})}),flush=True)

    def advance_terrain_curriculum(self,completed):
        """trainlog 132: the training missions that ended in the update that just completed feed the terrain curriculum. A raised blend reaches
        the next rebuilt map (args.terrain_blend, read by make_cfg); the live map keeps its ground until every world has ended its mission."""
        curriculum=self.terrain_curriculum;before=curriculum.blend
        drain=getattr(self.env,"drain_mission_counts",None)
        successes,ended,map_blend=drain() if drain else (0,0,None)
        d=getattr(self,"distill",None)
        if d and d.get("start") is not None and not d.get("done"):successes,ended=0,0  # trainlog 135: the teacher's missions never raise it
        raised=curriculum.record(successes,ended,map_blend)
        self.args.terrain_blend=1. if goal_reach.dagger_full_ground(d) else curriculum.blend  # trainlog 136: DAgger trains on full stage ground
        writer=self.runner.logger.writer
        if writer is not None:
            writer.add_scalar("Curriculum/terrain_blend",curriculum.blend,completed)
            if curriculum.last_rate is not None:writer.add_scalar("Curriculum/terrain_rate",curriculum.last_rate,completed)
        if raised:print(json.dumps({"terrain_curriculum":{"completed_updates":completed,"from":before,"to":curriculum.blend,"rate":curriculum.last_rate,
            "terrain_stage":curriculum.terrain_stage}}),flush=True)

    def advance_settle_curriculum(self,completed):
        """goal-reach-v6: the update that just completed feeds the settle-target curriculum. The training episodes that ended settled or at the settle time
        limit in it are counted; when the target falls, the live env and every rebuilt batch (args.settle_offset, read by make_cfg) follow. The rollouts
        of this update ran on the old target; the next update's run on the new one, and so does every checkpoint saved from here on."""
        curriculum=self.settle_curriculum;before=curriculum.offset
        settled,timeout=self.env.drain_settle_counts()
        lowered=curriculum.record(settled,timeout)
        self.args.settle_offset=curriculum.offset;self.env.env.settle_offset=curriculum.offset
        writer=self.runner.logger.writer
        if writer is not None and curriculum.last_rate is not None:writer.add_scalar("Curriculum/settle_rate",curriculum.last_rate,completed)  # the rate the decision was taken on
        if lowered:print(json.dumps({"settle_curriculum":{"completed_updates":completed,"from":before,"to":curriculum.offset,"rate":curriculum.last_rate,
            "window_updates":goal_reach.SETTLE_WINDOW}}),flush=True)

    def render_actual_gui(self,phase,capture=False):
        if not self.args.gui or self.env is None:return
        env=self.env.env
        env.training_phase=phase;env.training_stage=self.args.level+1;env.completed_updates=self.completed
        env.sim.render()  # render only: never step physics or infer a second policy
        if capture:
            index=int(env.gui_env_index);sample=env.snapshot(index)
            preview_frame(self.folder)
            write_json(self.folder/"viewer-status.json",{"schema":SCHEMA,"kind":"actual-gpu-learning-env","state":"running","pid":os.getpid(),
                "learner_updates":self.completed,"stage":self.args.level+1,"env_index":index,"worlds":env.num_envs,"phase":phase,
                "rollout_step":getattr(env,"rollout_step",0),"physics_dt":.005,"control_dt":.02,"same_training_state":True,
                "policy_replay":False,"separate_physics":False,"first_frame":"gui-preview.png","window":native_window_info(env.sim.visualizers[0]._viewer.renderer.window),"updated_at":stamp(),"sample":sample})

    def publish_live_policy(self):
        """The learner's newest weights for the CPU viewer: a NONBOUNDARY snapshot (save_checkpoint, temporary name, rename) and then its version record
        (write_json, atomic), which names the file's hash so a reader never mixes the two. It is no model_N.pt, never state.json's durable checkpoint
        and no evidence: recovery, review and promotion cannot see it."""
        gui=self.folder/live_viewer.GUI;gui.mkdir(exist_ok=True)
        path=gui/live_viewer.POLICY;temporary=gui/f".{path.name}.tmp"
        self.save_checkpoint(temporary,{**self.infos(self.completed),"live_preview":True,"nonboundary":True})
        replace(temporary,path)
        self.live_version+=1;args=self.args
        write_json(gui/live_viewer.VERSION,{"schema":SCHEMA,"kind":"live-policy","nonboundary":True,"recovery_source":False,"version":self.live_version,
            "completed_updates":self.completed,"stage":args.level+1,"level":args.level,"cargo_mass":args.cargo_mass,"mission_distance":args.distance,
            "master_seed":args.seed,"sha256":digest(path),"bytes":path.stat().st_size,"published_at":stamp()})

    def publish_live(self):
        """The viewer is a view of the learner, never part of it: a failed snapshot is reported and learning goes on."""
        try:self.publish_live_policy()
        except Exception as exc:print(f"Live policy not published: {type(exc).__name__}: {exc}",file=sys.stderr,flush=True)

    def start_preview(self):
        """--gui: the first snapshot, then the one independent CPU viewer through the native launcher. GPU learning itself is always headless."""
        if not getattr(self.args,"viewer",False):return
        try:
            self.publish_live_policy()
            self.viewer=live_viewer.launch(self.folder)
            print(json.dumps({"live_preview":self.viewer.get("status"),"pid":self.viewer.get("pid"),"policy_version":self.live_version}),flush=True)
        except Exception as exc:print(f"Live preview not started: {type(exc).__name__}: {exc}",file=sys.stderr,flush=True)

    def stop_preview(self):
        """The learner ends normally, for a repair or for a promotion: the viewer closes with it and no stop is written (only the viewer's own window
        or save-stop button is a human stop)."""
        if not getattr(self.args,"viewer",False):return
        try:live_viewer.request_exit(self.folder)
        except Exception as exc:print(f"Live preview not closed: {type(exc).__name__}: {exc}",file=sys.stderr,flush=True)

    def artifact_paths(self):
        """Every place this run generates something, absolute. {N} is the stage-local update count of a frozen model, {i} a trial index."""
        run=self.folder.resolve();args=self.args;stage=stage_root(run,args.level);start=args.start_completed or 0;gui=run/live_viewer.GUI
        def scope(name):
            base=stage/"model_{N}"/name
            return {"dir":str(base),"video":str(base/"trial-{i}"/"mission-labeled.mp4"),"raw_video":str(base/"trial-{i}"/"mission_0000.mp4"),
                "timeseries":str(base/"trial-{i}"/"timeseries.json"),"evaluation":str(base/"evaluation.json"),"ready":str(base/"READY.json"),
                "trials":len(mission_schedule(name,args.level))}
        following=self.schedule.next(start)
        return {**task_fields(args,start),"schema":schema_for(args),"pipeline":PIPELINE,"kind":"artifact-paths","run":str(run),"run_name":run.name,"stage":args.level+1,"level":args.level,
            "counter_scope":"stage","start_completed":start,"written_at":stamp(),
            "logical_run":str(run_root(run)),"stage_root":str(stage),"log_dir":str(log_root(run)),
            "frozen_checkpoint":str(stage/"model_{N}"/"model_{N}.pt"),"freeze_record":str(stage/"model_{N}"/"freeze.json"),"interrupt_checkpoint":str(run/"interrupt_{N}.pt"),
            CURRENT_STAGE:scope(FULL_SWEEP if self.schedule.interval==self.schedule.sweep else CURRENT_STAGE),FULL_SWEEP:scope(FULL_SWEEP),
            "next_boundary":{"stage_updates":following,"checkpoint":str(stage/f"model_{following}"/f"model_{following}.pt"),"current_stage_dir":str(stage/f"model_{following}"/(FULL_SWEEP if self.schedule.interval==self.schedule.sweep else CURRENT_STAGE)),
                "full_sweep_dir":str(stage/f"model_{self.schedule.next(start,FULL_SWEEP)}"/FULL_SWEEP)},
            "state":str(run/"state.json"),"manifest":str(run/"manifest.json"),"evidence_index":str(run/"evidence-index.json"),
            "gui":{"source":"actual GPU batch","selected_env":0,"viewer_status":str(run/"viewer-status.json"),"first_frame":str(run/"gui-preview.png"),"separate_physics":False,"policy_replay":False},
            # Published copy for people (2026-10-11): training/<run>/stage<S>/u<NNNN>-v<trainlog>/, written by scripts/training_tree.py publish.
            "git_archive_relative":f"training/{training_tree.RUNS.get(getattr(args,'session_id',None) or run.name,(run.name,))[0]}/stage{args.level+1}/u<NNNN>-v<trainlog>/",
            "formal_evidence_root":"<logical_run>/stage_<S>/model_<N>/<scope>; all executions share one logical run"}

    def write_artifact_paths(self):
        write_json(self.folder/"artifact-paths.json",self.artifact_paths())

    def restore(self):
        self.runner.alg.load(self.safe_state,{"actor":True,"critic":True,"optimizer":True},strict=True)
        self.runner.current_learning_iteration=self.completed

    def save_checkpoint(self,path,infos):
        self.runner.save(str(path),infos=infos)

    def stop_writer(self):
        self.runner.logger.stop_logging_writer()

    def generate(self,job):
        """Evidence from the exact frozen file on this GPU; the training world is suspended meanwhile."""
        target=Path(job.freeze).parent/job.scope
        self.publish_state(activity=f"evidence:{job.scope}@{job.stage_updates}")
        print(json.dumps({"evidence":"start","scope":job.scope,"stage_updates":job.stage_updates,"attempt":job.attempts+1}),flush=True)
        report=evaluate(self.args,job.checkpoint,target,scope=job.scope,freeze_path=job.freeze,abort=self.stop_requested,completed=job.stage_updates)
        print(json.dumps({"evidence":"complete","scope":job.scope,"stage_updates":job.stage_updates,"dir":str(target)}),flush=True)
        if not self.schedule.smoke and job.scope==FULL_SWEEP:
            try:
                from loadshift_q.review_events import enqueue
                event=enqueue(target)
                if event:print(json.dumps({"review_event":str(event),"stage_updates":job.stage_updates}),flush=True)
            except Exception as exc:
                print(f"READY review dispatch failed; complete evidence preserved: {exc}",file=sys.stderr,flush=True)
        return report

    def suspend(self):
        return self.env.suspend(collect=True) if self.env is not None else None

    def resume(self,state):
        if self.env is not None:self.obs=self.env.resume(state)

    def close(self):
        self.stop_preview()
        if self.env is not None:self.env.close()

    # -- orchestration (pure Python; exercised on CPU with fakes) --
    def episode(self):
        return self.env.episode

    def infos(self,completed):
        from loadshift_q.learning_strategy import strategy_metadata
        args=self.args;fixed=task_profile(args)
        return {**task_fields(args,completed),"schema":schema_for(args),"pipeline":PIPELINE,"counter_scope":"stage","completed_updates":completed,"level":args.level,"stage":args.level+1,
            "recovery_attempts":args.recovery_attempts,"cargo_mass":args.cargo_mass,"mission_distance":args.distance,
            "mission_contract":"corner-5to8-v1" if args.distance>=5. else None,"docking_contract":contract_for(args),"next_episode":self.episode()+1,
            "master_seed":args.seed,"frozen_profile":fixed["profile"],"profile_sha256":fixed["profile_sha256"],
            "learning_strategy":strategy_for(args),
            "terrain_batch_layout":getattr(getattr(self.env,"cfg",None),"terrain_batch_layout",None),
            "runtime_mode":fixed["runtime_mode"],"runtime_sha256":fixed["runtime_sha256"],
            "asset_sha256":fixed["asset_sha256"],"source_checkpoint_sha256":self.source_hash,
            "boundary":{"interval":self.schedule.interval,"sweep_interval":self.schedule.sweep},"smoke":self.schedule.smoke,
            "source_run":str(args.source_run) if getattr(args,"source_run",None) is not None else None,"session_id":getattr(args,"session_id",None),
            "migration":getattr(args,"migration",None),"stage_entry":getattr(args,"stage_entry",None),"rollback":getattr(args,"rollback",None),
            "profile_change":getattr(args,"profile_change",None),
            **({"settle_curriculum":self.settle_curriculum.state(),"terrain_curriculum":self.terrain_curriculum.state(),"ppo_gamma":goal_reach.ppo_gamma()} if goal_task(args) else {}),
            **({"distill":self.distill} if goal_task(args) and getattr(self,"distill",None) else {}),
            **({"mirror_loss_coeff":goal_reach.MIRROR_LOSS_COEFF} if goal_task(args) and goal_reach.ONBOARD_PERCEPTION and not goal_reach.PLANNED_STEPPING else {}),
            **({"planned_stepping":{"route_field":__import__("loadshift_q.route_field",fromlist=["VERSION"]).VERSION,"foothold_weight":goal_reach.FOOTHOLD_WEIGHT,
                                    "plan_period":goal_reach.PLAN_PERIOD,"foothold_precise_sigma_m":goal_reach.FOOTHOLD_PRECISE_SIGMA_M,
                                    "foothold_precise_share":goal_reach.FOOTHOLD_PRECISE_SHARE,"min_step_m":goal_reach.MIN_STEP_M,
                                    "foot_slip_weight":goal_reach.FOOT_SLIP_WEIGHT}} if goal_task(args) and goal_reach.PLANNED_STEPPING else {}),
            **({"dock_skill":dock_skill_record()} if goal_task(args) and goal_reach.DOCK_SKILL else {}),
            **({"approach_skill":approach_skill_record()} if goal_task(args) and goal_reach.APPROACH_SKILL else {})}

    def init_durable(self,raw_count=None):
        """The latest durable policy file and how many of THIS stage's updates its weights embody. After a rollback that is less than the actual count."""
        self.lost_offset=int((getattr(self.args,"rollback",None) or {}).get("lost_policy_updates",0))
        self.durable={"path":self.checkpoint,"raw_count":raw_count,"restored":max(0,(self.args.start_completed or 0)-self.lost_offset),"sha256":self.source_hash}

    def autosave(self,completed):
        """Make `completed` the durable recovery point between boundaries; older autosaves of this run are removed."""
        if completed%AUTOSAVE_INTERVAL or self.schedule.smoke or self.schedule.scopes(completed):return None
        path=self.folder/f"autosave_{completed}.pt";temporary=self.folder/f".autosave_{completed}.pt.tmp"
        self.save_checkpoint(temporary,self.infos(completed))
        replace(temporary,path)  # complete or absent, never half-written
        self.set_durable(path,completed,digest(path));self.publish_state()
        for older in self.folder.glob("autosave_*.pt"):
            if older.name!=path.name:
                try:older.unlink()
                except OSError:pass  # an extra old autosave is harmless; the state names the current one
        return path

    def set_durable(self,path,completed,sha):
        self.durable={"path":Path(path),"raw_count":completed,"restored":max(0,completed-self.lost_offset),"sha256":sha}

    def next_episode(self):
        return self.episode()+1 if self.env is not None else (self.args.episode_start or 0)

    def lineage(self):
        args=self.args
        return {**task_fields(args,self.completed),"level":args.level,"cargo_mass":args.cargo_mass,"mission_distance":args.distance,"master_seed":args.seed,
            "recovery_attempts":args.recovery_attempts,"next_episode":self.next_episode(),"migration":getattr(args,"migration",None),
            "stage_entry":getattr(args,"stage_entry",None),"rollback":getattr(args,"rollback",None),"profile_change":getattr(args,"profile_change",None)}

    def durable_fields(self):
        """What recovery needs from state alone: the durable checkpoint and the weights' own count, beside the actual count and lineage."""
        durable=self.durable
        return {"checkpoint":str(Path(durable["path"]).resolve()),"checkpoint_sha256":durable["sha256"],"checkpoint_completed_updates":durable["raw_count"],
            "restored_policy_count":durable["restored"],"rollback":getattr(self.args,"rollback",None),"next_episode":self.next_episode(),"lineage":self.lineage(),"pid":self.pid,
            **({"settle_offset":self.settle_curriculum.offset} if goal_task(self.args) else {})}

    def publish_state(self,status=None,**fields):
        args=self.args
        write_json(self.folder/"state.json",{"status":status or self.phase,"completed_updates":self.completed,"next_boundary":self.schedule.next(self.completed),
            "next_sweep":self.schedule.next(self.completed,FULL_SWEEP),**task_fields(args,self.completed),"schema":schema_for(args),"pipeline":PIPELINE,"level":args.level,"stage":args.level+1,
            "counter_scope":"stage","recovery_attempts":args.recovery_attempts,"evidence_pending":self.queue.summary(),**self.durable_fields(),**fields})

    def lineage_runs(self):
        """Same-stage runs this one restarted from: where earlier frozen checkpoints and their evidence live.

        A new stage (resume) or a fresh run (train) restarts the lineage: the previous stage's evidence is never this stage's.
        """
        source=getattr(self.args,"source_run",None)
        if source is None and self.args.mode in ("continue","correct"):source=self.checkpoint.parent
        return [] if source is None else [run for run in lineage_runs(source) if run!=self.folder.resolve()]

    def refresh_index(self,owners=()):
        """Each run that owns evidence gets its own index; this run's index and the production pointer carry the combined latest-complete."""
        here=self.folder.resolve();lineage=self.lineage_runs()
        for run in dict.fromkeys(Path(o).resolve() for o in owners):
            if run!=here:write_json(run/"evidence-index.json",scan_evidence(run),sanitize=True)
        combined=combined_latest([here,*lineage])
        index=scan_evidence(here);index.update(lineage_runs=[str(run) for run in lineage],lineage_latest_complete=combined)
        write_json(self.folder/"evidence-index.json",index,sanitize=True)
        active=ROOT/"runs/delivery/active-run.json";pointer=read_json(active)
        if not self.schedule.smoke and isinstance(pointer,dict) and pointer.get("run")==str(here):
            newest=max((v for v in combined.values() if v),key=lambda v:v["completed_updates"],default=None)
            pointer.update(evidence_index=str(self.folder/"evidence-index.json"),latest_complete=combined,
                **({"evaluation":str(Path(newest["run"])/newest["dir"])} if newest else {}))
            write_json(active,pointer)

    def snapshot_window(self,completed):
        """Episode history is written once per window at a boundary or stop, never per optimizer step, then trimmed.

        The last 10 episodes stay in memory for the correction signal; they were already written, so the next window skips them.
        """
        if completed<=self.window_from:return None
        history=self.env.history;fresh=history[self.window_skip:]
        save_stop_bank(self.env,self.folder,completed)
        path=self.folder/"training-windows"/f"episodes-{self.window_from}-{completed}.json"
        write_json(path,fresh,indent=None,sanitize=True)
        window={"path":path.relative_to(self.folder).as_posix(),"sha256":digest(path),"episodes":len(fresh),"from_updates":self.window_from,"to_updates":completed}
        self.window_from=completed
        history[:]=history[-10:];self.window_skip=len(history)
        return window

    def freeze(self,completed):
        """Save the exact model_N.pt once (atomic, then read-only) with its provenance; it is never rewritten while training continues."""
        import torch
        name=f"model_{completed}.pt";folder=boundary_root(self.folder,self.args.level,completed);folder.mkdir(parents=True,exist_ok=True)
        path=folder/name;freeze_path=folder/"freeze.json"
        if path.exists() and freeze_path.is_file():return path,freeze_path
        if not path.exists():
            temporary=folder/f".{name}.tmp"
            self.save_checkpoint(temporary,self.infos(completed))
            replace(temporary,path)
        saved=torch.load(path,map_location="cpu",weights_only=True);infos=saved.get("infos") or {}
        if saved.get("iter")!=completed or infos.get("completed_updates")!=completed or infos.get("level")!=self.args.level:
            raise ValueError("Saved checkpoint does not match the completed update it freezes")
        args=self.args;fixed=task_profile(args);sha=digest(path)
        write_json(freeze_path,{**task_fields(args,completed),"schema":schema_for(args),"pipeline":PIPELINE,"kind":"frozen-checkpoint","checkpoint_name":name,"checkpoint_sha256":sha,
            "checkpoint_bytes":path.stat().st_size,"completed_updates":completed,"stage":args.level+1,"level":args.level,"counter_scope":"stage",
            "scopes_due":list(self.schedule.scopes(completed)),"boundary":{"interval":self.schedule.interval,"sweep_interval":self.schedule.sweep},
            "smoke":self.schedule.smoke,"run":str(self.folder.resolve()),"logical_run":str(run_root(self.folder)),"evidence_root":str(folder),"checkpoint_path":str(path),
            "session_id":getattr(args,"session_id",None),"recovery_attempts":args.recovery_attempts,"master_seed":args.seed,
            "next_episode":self.episode()+1,"cargo_mass":args.cargo_mass,"mission_distance":args.distance,"source_checkpoint_sha256":self.source_hash,
            "profile_sha256":fixed["profile_sha256"],"asset_sha256":fixed["asset_sha256"],"code_sha256":fixed["code"],"code_drift":provenance_drift(args) if goal_task(args) else provenance_drift(),
            "migration":getattr(args,"migration",None),"stage_entry":getattr(args,"stage_entry",None),"rollback":getattr(args,"rollback",None),
            "training_window":self.snapshot_window(completed),"frozen_at":stamp(),"frozen_by":"pipeline"})
        try:os.chmod(path,stat.S_IREAD)
        except OSError:pass
        self.set_durable(path,completed,sha);self.publish_state()  # a crash from here on restarts from this frozen file
        return path,freeze_path

    def startup_evidence(self):
        """Evidence an earlier run of this stage still owes (stop, crash or failure at any count, not only at a boundary).

        It is generated into each frozen checkpoint's own directory, never overwriting complete evidence, before learning resumes.
        """
        jobs=pending_evidence(self.lineage_runs(),self.args.level,self.schedule.smoke)
        if not jobs:return
        start=self.args.start_completed or 0
        for freeze_path,scope,checkpoint,count in jobs:self.queue.add(EvidenceJob(scope,str(freeze_path),str(checkpoint),count,due_at=start))
        self.completed=start;self.phase="starting"
        try:self.drain(start)
        finally:self.phase="training"

    def stop_requested(self):
        request=read_json(self.folder/"control.json",{})
        return isinstance(request,dict) and request.get("action")=="stop"

    def record_failure(self,job,exc):
        entry={"at":stamp(),"scope":job.scope,"checkpoint":Path(job.checkpoint).name,"stage_updates":job.stage_updates,"attempt":job.attempts,
            "retry_at_update":job.due_at,"error":f"{type(exc).__name__}: {exc}","traceback":"".join(traceback.format_exception(exc))[-4000:]}
        with (self.folder/"evidence-failures.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(entry)+"\n")
        print(f"Evidence failed, recorded and rescheduled: {entry['scope']}@{entry['stage_updates']} attempt {entry['attempt']}: {entry['error']}",file=sys.stderr,flush=True)

    def drain(self,completed):
        results=drain_evidence(self.queue,completed,self.generate,self.suspend,self.resume,self.record_failure)
        if results:
            self.refresh_index(owners=[resolve_path((read_json(job.freeze) or {}).get("run",self.folder)) for job,_ in results]);self.publish_state()
        return results

    def boundary(self,completed):
        scopes=self.schedule.scopes(completed)
        if scopes and goal_task(self.args) and (goal_reach.DOCK_SKILL or goal_reach.APPROACH_SKILL) and not self.schedule.smoke:self.validate(completed)
        if scopes:
            path,freeze_path=self.freeze(completed)
            for scope in scopes:self.queue.add(EvidenceJob(scope,str(freeze_path),str(path),completed,due_at=completed))
            self.refresh_index()
        self.drain(completed)

    def validate(self,completed,noise=0.):
        """Skill pair (2026-10-15; approach mode: the learner approaches, the frozen docking policy docks). Dock skill: the training rows are 0 m docking practice only, so stage-gate-v2 has no full-mission training statistics.
        At each 200n boundary one fresh batch runs full missions in every world with the deterministic two-policy pipeline of a formal mission
        (frozen approach policy until the qualified stop, this docking policy after it); the first episode of each world is one validation
        mission. A world still running after VALIDATION_STEPS counts as not delivered. The rows go to validation-windows/validation-<N>.json,
        not to the training windows, and promotion_rule reads them for the checkpoint N. PPO does not learn from this batch."""
        import torch
        learner=self.runner.get_inference_policy(self.env.device)
        approach_mode=goal_reach.APPROACH_SKILL  # 2026-10-15: the learner approaches and the frozen docking policy docks
        approach_path=ROOT/(goal_reach.DOCK_SKILL_POLICY if approach_mode else goal_reach.DOCK_SKILL_APPROACH)
        dock=learner
        if getattr(self,"approach_params",None) is None:
            # The approach policy runs through the same module with its own weights (torch.func.functional_call). deepcopy of the actor fails at
            # 6000: tensors created under inference mode are not graph leaves (2026-10-15 crash).
            saved=torch.load(approach_path,map_location=self.env.device,weights_only=False)
            shapes={k:tuple(v.shape) for k,v in list(dock.named_parameters())+list(dock.named_buffers())}
            if "mlp.0.weight" in shapes:
                # 2026-10-26 (s7 2000) and 2026-10-28 (s7 3600) crashes: the frozen 706-input partner reads the onboard (1114) and planned-stepping
                # (1136) layouts through zero columns at the end, as load_policy does
                saved["actor_state_dict"]=goal_reach.pad_partner(saved["actor_state_dict"],shapes["mlp.0.weight"][1])
            if {k:tuple(v.shape) for k,v in saved["actor_state_dict"].items()}!=shapes:raise ValueError("Partner policy does not match the learner's network (names or shapes)")
            self.approach_params={k:v.to(self.env.device) for k,v in saved["actor_state_dict"].items()}
        partner=lambda obs:torch.func.functional_call(learner,self.approach_params,(obs,))
        approach,dock=(learner,partner) if approach_mode else (partner,learner)
        if noise>0:
            mean=approach;approach=lambda obs:(lambda a:a+noise*torch.randn_like(a))(mean(obs))  # diagnostic only: noisy approach actions
        started=time.monotonic();self.args.validation_batch=True
        try:
            self.env.resume(self.env.suspend(collect=True))
        finally:self.args.validation_batch=False  # the batch after this one trains again
        mark=len(self.env.history);self.env.policy_updates=completed;finished=False;cap=VALIDATION_STEPS;step=0
        with torch.inference_mode():
            while step<cap:
                obs=self.env.get_observations();docking=(self.env.env.dock.phase>=2)[:,None]
                self.env.step(torch.where(docking,dock(obs),approach(obs)));step+=1
                if step==1:cap=validation_steps(self.env.env)  # the formal time limits are set once the batch has stepped
                if self.env.rebuilt:finished=True;break
        rows=self.env.history[mark:];del self.env.history[mark:]
        first,seen=[],set()
        for row in rows:
            key=row.get("env_index")
            if key in seen or row.get("training_sample_kind")!="full-mission":continue
            seen.add(key);row.update(validation=True,policy_completed_updates=completed);first.append(row)
        worlds=self.env.env.num_envs;running=0
        if not finished:
            # 6200 (2026-10-15): a world still running at the step cap is recorded as it stands (unfinished=True). A world that already made the
            # supported stop and is still docking is a transport success under the stop gate; counting every running world as a failure was a
            # measurement error (895 of 8,192 at 6200).
            ids=torch.tensor([i for i in range(worlds) if i not in seen],dtype=torch.long,device=self.env.device)
            for row in self.env.env.snapshots(ids):
                row.update(getattr(self.env,"scenario",None) or {});row.update(validation=True,unfinished=True,policy_completed_updates=completed);first.append(row)
                running+=1
            self.env.resume(self.env.suspend(collect=True))
        missing=worlds-len(first)
        path=self.folder/"validation-windows"/(f"validation-{completed}-noise{noise:g}.json" if noise>0 else f"validation-{completed}.json");path.parent.mkdir(parents=True,exist_ok=True)
        startup=completed==(getattr(self.args,"start_completed",None) or 0)  # the learner still holds exactly the checkpoint this run started from
        write_json(path,{"completed_updates":completed,"worlds":worlds,"unfinished":running,"missing":missing,"steps_cap":cap,"steps":step,"finished":finished,
                         "learner_checkpoint_sha256":digest(self.checkpoint) if startup and getattr(self,"checkpoint",None) else None,
                         "learner_role":"approach" if approach_mode else "dock","partner":str(approach_path.relative_to(ROOT)).replace("\\","/"),
                         "partner_sha256":digest(approach_path),"rows":first},indent=None,sanitize=True)
        delivered=sum(bool(r.get("docked")) and not r.get("unsafe_body_contact") and not r.get("cargo_lost") for r in first)
        stopped=sum(bool(r.get("arrived")) and not r.get("unsafe_body_contact") and not r.get("cargo_lost") for r in first)
        print(json.dumps({"validation":{"completed_updates":completed,"missions":worlds,"recorded":len(first),"unfinished":running,"missing":missing,
            "stop_rate":stopped/max(worlds,1),"delivered_rate":delivered/max(worlds,1),"seconds":round(time.monotonic()-started,1)}}),flush=True)
        self.env.mission_counts=[0,0]  # trainlog 132: validation missions never feed the training terrain curriculum
        self.runner.alg.train_mode()

    def promotion_problem(self,promotion):
        cert=promotion.get("certified") or {}
        if promotion.get("from_level")!=self.args.level or promotion.get("to_level")!=self.args.level+1:return "promotion is for another stage"
        certified_run=resolve_path(str(promotion.get("run","")))
        if not descends(certified_run,self.folder,self.args.mode):return "certified policy is not an ancestor of this run's policy"
        checkpoint=certified_checkpoint(promotion)
        if not checkpoint.is_file() or digest(checkpoint)!=cert.get("checkpoint_sha256"):return "certified checkpoint missing or changed"
        if not isinstance(cert.get("stage_updates"),int) or cert["stage_updates"]>self.completed:return "certified count is ahead of this run"
        schema=saved_schema(checkpoint)  # a certificate of the legacy 49-input layout does not promote a perceptive policy
        if schema is not None and schema!=schema_for(self.args):return "certified policy has another observation layout than this run's policy"
        return None

    def promotion_reason(self,request):
        if request.get("action")!="promote":return None
        promotion=request.get("request") or {}
        problem=self.promotion_problem(promotion)
        if problem:
            key=(promotion.get("certified") or {}).get("evaluation_sha256")
            if key not in self.rejected:
                self.rejected.add(key)
                with (self.folder/"control-rejected.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps({"at":stamp(),"problem":problem,"promotion":promotion})+"\n")
            return None
        self.stage_request=promotion  # validated here; finish() must not depend on a control file that may have changed since
        return "Explicit promotion applied; stage change handoff"

    def poll(self,completed,limit):
        """After each update: the only reasons to end are a human stop, an applied repair, an applied promotion or a smoke limit."""
        request=read_json(self.env.control,{})
        request=request if isinstance(request,dict) else {}
        signal=training_signal(self.env.history,request.get("action",""),self.env.env.stop_requested)
        self.publish_state(**signal)
        if signal["user_stopped"]:return "User requested safe stop","user"
        if signal["maintenance"]:return "Repair handoff; automatic correction/restart required","repair"
        reason=self.promotion_reason(request)
        if reason:return reason,"stage"
        if limit is not None and completed>=limit:return "Smoke verification limit reached","smoke"
        return None

    def late_stop(self):
        """A human stop that arrived after the last poll, while the run was already ending."""
        gui=getattr(getattr(self.env,"env",None),"stop_requested",False)
        return bool(gui) or self.stop_requested()

    def finish(self,stop,traceback_text=None):
        reason,kind=stop;args=self.args;completed=self.completed
        if kind!="user" and self.late_stop():reason,kind="User requested safe stop (it arrived while the run was ending)","user"
        # At a boundary this run actually trained to, the final save IS the frozen model_N.pt; otherwise it is an interrupt checkpoint.
        if completed>(args.start_completed or 0) and self.schedule.scopes(completed):
            checkpoint,_=self.freeze(completed)
        else:
            checkpoint=self.folder/f"interrupt_{completed}.pt"
            temporary=self.folder/f".interrupt_{completed}.pt.tmp"
            self.save_checkpoint(temporary,self.infos(completed))
            replace(temporary,checkpoint)  # the recovery source is either complete or absent, never half-written
            self.set_durable(checkpoint,completed,digest(checkpoint))
            self.snapshot_window(completed)
        self.stop_writer()
        status={"user":"stopped","repair":"awaiting_correction","error":"awaiting_correction","stage":"awaiting_stage_change","smoke":"smoke_complete"}[kind]
        extra={}
        if kind=="stage":
            try:
                handoff=stage_handoff(self.stage_request,
                    {"checkpoint":str(checkpoint.resolve()),"checkpoint_sha256":digest(checkpoint),"stage_updates":completed,"level":args.level,
                     "actual_updates":completed,"restored_updates":self.durable["restored"]},
                    {"master_seed":args.seed,"next_episode":self.episode()+1,"cargo_mass":args.cargo_mass,"mission_distance":args.distance})
                handoff["rollback"]=getattr(args,"rollback",None)
                write_json(self.folder/"stage-handoff.json",handoff)
                extra["stage_handoff"]="stage-handoff.json"
            except (KeyError,TypeError,ValueError) as exc:
                status="awaiting_correction";reason=f"Stage handoff could not be formed: {exc}"
        if traceback_text:extra["error_traceback"]=traceback_text[-4000:]
        write_json(self.folder/"lineage.json",{"source_checkpoint":str(args.checkpoint or ROOT/"assets/pretrained/anymal-c-flat-official.pt"),
            "source_run":str(args.source_run) if getattr(args,"source_run",None) is not None else None,"session_id":getattr(args,"session_id",None),
            "source_sha256":self.source_hash,"completed_updates":completed,"level":args.level,"stage":args.level+1,"counter_scope":"stage",
            "learning_rate":args.learning_rate,"operation":args.mode,"recovery_attempts":args.recovery_attempts,
            "migration":getattr(args,"migration",None),"stage_entry":getattr(args,"stage_entry",None),"rollback":getattr(args,"rollback",None),
            "final_checkpoint":checkpoint.name})
        write_json(self.folder/"state.json",{"status":status,"completed_updates":completed,"stop_reason":reason,
            **task_fields(args,completed),"schema":schema_for(args),"pipeline":PIPELINE,"level":args.level,"stage":args.level+1,"counter_scope":"stage","recovery_attempts":args.recovery_attempts,
            "user_stopped":kind=="user","stage_change":status=="awaiting_stage_change","evidence_pending":self.queue.summary(),**self.durable_fields(),**extra})
        self.refresh_index()
        return checkpoint,completed

    def stopped_before_learning(self,status,reason,**fields):
        """No update happened: the source checkpoint stays the latest and the start count the actual count, so recovery needs nothing else."""
        args=self.args;completed=args.start_completed or 0
        write_json(self.folder/"state.json",{"status":status,"completed_updates":completed,"stop_reason":reason,**task_fields(args,completed),"schema":schema_for(args),"pipeline":PIPELINE,
            "level":args.level,"stage":args.level+1,"counter_scope":"stage","recovery_attempts":args.recovery_attempts,"stage_change":False,
            "evidence_pending":self.queue.summary(),**self.durable_fields(),**fields})
        return self.checkpoint,completed

    def abort_startup(self,exc):
        """A human stop while starting (for example during startup evidence)."""
        return self.stopped_before_learning("stopped",f"Interrupted during startup: KeyboardInterrupt: {exc}",user_stopped=True)

    def bootstrap_failure(self,exc,trace):
        """The run could not start (physics audit, environment build, terrain, GL...). Recoverable from state alone; the error is re-raised by run()."""
        return self.stopped_before_learning("awaiting_correction",f"Startup failed: {type(exc).__name__}: {exc}",user_stopped=False,bootstrap_failed=True,error_traceback=trace[-4000:])

    def run(self):
        try:self.prepare()
        except KeyboardInterrupt as exc:return self.abort_startup(exc)
        except Exception as exc:
            trace=traceback.format_exc();print(trace,file=sys.stderr,flush=True)
            self.bootstrap_failure(exc,trace)
            raise
        args=self.args
        limit=self.completed+args.smoke_updates if args.smoke_updates else None
        stop=None;trace=None
        try:
            self.publish_state()
            while True:
                loss,collected,learned=self.update()
                self.snapshot_safe()
                self.completed+=1
                self.commit(loss,collected,learned)
                stop=self.poll(self.completed,limit)
                if stop:break
                self.boundary(self.completed)
                self.autosave(self.completed)
        except KeyboardInterrupt as exc:
            stop=(f"Interrupted/error: KeyboardInterrupt: {exc}","user");self.restore()
        except Exception as exc:
            stop=(f"Interrupted/error: {type(exc).__name__}: {exc}","error");trace=traceback.format_exc()
            print(trace,file=sys.stderr,flush=True);self.restore()
        return self.finish(stop,trace)

def train(args,folder,checkpoint,pretrained=False):
    trainer=Trainer(args,folder,checkpoint,pretrained)
    try:return trainer.run()
    finally:trainer.close()

def find_evidence(path):
    """The directory holding evaluation.json: `path` itself or its only evidence child."""
    path=resolve_path(path)
    if (path/"evaluation.json").is_file():return path
    found=sorted(p.parent for p in path.glob("*/evaluation.json"))
    if len(found)==1:return found[0]
    raise ValueError(f"Expected exactly one evidence directory under {path}; found {[str(p) for p in found]}")

def review_gate(report,review,base):
    """Fail-closed review of one evidence directory. Only a human-agent reviewer runs this; the pipeline never does."""
    base=Path(base);baseline=bool(report.get("baseline"))
    scope=report.get("evidence_scope") or ("baseline" if baseline else "legacy")
    verified,reason=(True,"") if baseline else verify_frozen_evidence(base,report)
    checkpoint=locate_checkpoint(report,base)
    assessment=gate_assessment(report,review,base)
    metrics_and_review=assessment["passed"]
    if baseline:passed=metrics_and_review and checkpoint is not None
    elif scope==FULL_SWEEP:
        passed=verified and checkpoint is not None and promotion_gate(report,review,base)
        if passed:
            import torch
            infos=torch.load(checkpoint,map_location="cpu",weights_only=True).get("infos") or {}
            passed=infos.get("schema") in SUPPORTED_SCHEMAS and infos.get("completed_updates")==report["completed_updates"] and infos.get("level")==report["level"]
    else:passed=None  # current-stage evidence informs maintain/repair decisions; it can never certify promotion
    return {"passed":passed,"scope":scope,"gate_scope":report.get("gate_scope"),"promotion_eligible_scope":scope==FULL_SWEEP,
        "evidence_verified":verified,"evidence_reason":reason,"checkpoint_intact":checkpoint is not None,"metrics_and_review_pass":metrics_and_review,"assessment":assessment,
        "checkpoint_sha256":report.get("checkpoint_sha256"),"evaluation_sha256":report.get("evaluation_sha256"),"review":review}

def gpu_job_live():
    """True while a pipeline process holds the GPU lock (proved by failing to take it). Also the only liveness check a crash needs: a recovery that holds the lock has no live source."""
    from filelock import FileLock,Timeout
    lock=FileLock(str(ROOT/"runs/delivery/gpu.lock"))
    try:lock.acquire(timeout=0)
    except Timeout:return True
    lock.release()
    return False

def correct_rollback(checkpoint,infos,level,actual):
    """An explicit rollback is recorded: the weights embody fewer of this stage's updates than the count that continues."""
    try:counted=stage_counter(infos)["stage_updates"] if infos and infos.get("level")==level else 0
    except ValueError:counted=0
    # 2026-10-29: a correct from the newest policy discards nothing; it keeps the lineage's earlier rollback (as continue does) instead of
    # recording that rollback's lost updates as a new one (the 3947 correct dropped 3601..3946 from the promotion statistics).
    if counted>=actual:return (infos or {}).get("rollback")
    restored=min(max(0,counted-int(((infos or {}).get("rollback") or {}).get("lost_policy_updates",0))),actual)
    if restored>=actual:return None
    return {"kind":"correct-rollback","actual_count":actual,"restored_policy_count":restored,"lost_policy_updates":actual-restored,"checkpoint":str(checkpoint),
        "checkpoint_stage_updates":counted,"note":"Weights restart from the rollback checkpoint; the completed count stays the actual count."}

def promotion_source(path):
    """The run `resume` starts from. A request that only an ancestor holds is delivered to `path` when `path` is the newest same-stage run."""
    path=execution_path(path);holder=promotion_run(path)
    if holder==path:return path
    newest,continues=newest_same_stage_run(holder)
    if newest==path and continues:
        write_json(path/"promotion-request.json",read_json(holder/"promotion-request.json"))
        return path
    return holder

def promotion_run(path):
    """The training run that holds a promotion request: `path` itself or an evidence directory beneath it."""
    path=resolve_path(path)
    freeze=read_json(path.parent/"freeze.json") or read_json(path/"freeze.json") or {}
    if freeze.get("run") and (resolve_path(freeze["run"])/"promotion-request.json").is_file():return resolve_path(freeze["run"])
    for candidate in (path,path.parent,path.parent.parent):
        if (candidate/"promotion-request.json").is_file():return candidate
    raise ValueError("No promotion request found; promote a reviewed 500-update full sweep first")

def load_handoff(run):
    """Validated stage handoff of a promoted run: the live pipeline's own record, else derived from its latest saved checkpoint."""
    import torch
    run=execution_path(run);request=read_json(run/"promotion-request.json")
    if not isinstance(request,dict) or request.get("kind")!="promotion-request":raise ValueError("Invalid promotion request")
    cert=request["certified"];certified=certified_checkpoint(request)
    if not certified.is_file() or digest(certified)!=cert["checkpoint_sha256"]:raise ValueError("Certified checkpoint missing or changed")
    handoff=read_json(run/"stage-handoff.json")
    if isinstance(handoff,dict) and handoff.get("certified",{}).get("evaluation_sha256")==cert["evaluation_sha256"]:
        path=resolve_path(handoff["start"]["checkpoint"])
        if not path.is_file() or digest(path)!=handoff["start"]["checkpoint_sha256"]:raise ValueError("Handoff checkpoint missing or changed")
        return handoff
    state=read_json(run/"state.json",{}) or {}
    if not state.get("checkpoint"):raise ValueError("Promoted run has no saved checkpoint to continue from")
    path=resolve_path(state["checkpoint"])
    infos=torch.load(path,map_location="cpu",weights_only=True).get("infos") or {}
    counter=stage_counter(infos);lineage=state.get("lineage") or {}
    actual=max(state["completed_updates"] if isinstance(state.get("completed_updates"),int) else 0,counter["stage_updates"])
    restored=state.get("restored_policy_count")
    restored=restored if isinstance(restored,int) and not isinstance(restored,bool) and 0<=restored<=actual else counter["stage_updates"]
    # The saved policy starts the next stage; the actual count and episode of a crashed run are kept, the lost weight updates are recorded.
    handoff=stage_handoff(request,{"checkpoint":str(path.resolve()),"checkpoint_sha256":digest(path),"stage_updates":counter["stage_updates"],"level":infos["level"],
            "actual_updates":actual,"restored_updates":restored},
        {"master_seed":lineage.get("master_seed",infos.get("master_seed",20260930)),"next_episode":lineage.get("next_episode",infos.get("next_episode",0)),
         "cargo_mass":lineage.get("cargo_mass",infos["cargo_mass"]),"mission_distance":lineage.get("mission_distance",infos["mission_distance"])})
    handoff["rollback"]=lineage.get("rollback")
    write_json(run/"stage-handoff.json",handoff)
    return handoff

def retry_episode(handoff_next,consumer):
    """(episode a retried zero-update stage child starts at, the record of where that number came from).

    The child that already consumed the handoff may have used episodes before it stopped, failed to start or crashed hard, so the retry never goes
    back to the handoff's own number: it keeps max(handoff next_episode, the child's state.lineage.next_episode, else its state.next_episode).
    """
    state=read_json(Path(consumer)/"state.json") or {}
    lineage=state.get("lineage") if isinstance(state.get("lineage"),dict) else {}
    valid=lambda value:isinstance(value,int) and not isinstance(value,bool) and value>=0
    seen,source=lineage.get("next_episode"),"consumer state.lineage.next_episode"
    if not valid(seen):seen,source=state.get("next_episode"),"consumer state.next_episode"
    chosen,origin=handoff_next,"handoff lineage.next_episode"
    if valid(seen) and seen>chosen:chosen,origin=seen,source
    return chosen,{"episode_start":chosen,"source":origin,"handoff_next_episode":handoff_next,"consumer_next_episode":seen if valid(seen) else None,"consumer":str(consumer)}

def execution_name(runtime, operation, stage, start):
    """Readable execution folder: <order>-<operation>-s<stage>-u<start>, e.g. 03-continue-s1-u1312 (user request 2026-10-11; was <operation>-s1-u1312-<time_ns>)."""
    runtime=Path(runtime);order=1+sum(1 for p in runtime.iterdir() if p.is_dir()) if runtime.is_dir() else 1
    name=f"{order:02d}-{operation}-s{stage}-u{int(start or 0):04d}"
    while (runtime/name).exists():order+=1;name=f"{order:02d}-{operation}-s{stage}-u{int(start or 0):04d}"
    return name

def create_execution(args, operation):
    """One logical run owns evidence; restarts add sibling metadata records only."""
    # A fresh train owns the folder it was given: runs/delivery/<time> by default, runs/experiments/<topic> for a smoke or benchmark.
    # Restarts and stage changes stay in their session's logical run.
    logical=resolve_path(args.run) if args.mode=="train" else ROOT/"runs/delivery"/args.session_id
    execution_id=execution_name(logical/"runtime",operation,args.level+1,args.start_completed if args.mode!="train" else 0)
    folder=logical/"runtime"/execution_id;folder.mkdir(parents=True,exist_ok=False)
    args.run=folder
    write_json(folder/"run-link.json",{"session_id":args.session_id,"logical_run":str(logical),"execution_id":execution_id,
        "source_run":str(args.source_run) if args.source_run else None,"operation":args.mode,"level":args.level,"stage":args.level+1,
        "stage_root":str(logical/f"stage_{args.level+1}")})
    # A smoke or benchmark restart never takes the production pointer (2026-10-26: three smoke corrects left run.json on a smoke folder,
    # and the next production correct refused the smoke checkpoint it then found).
    if not args.smoke_updates:
        write_json(logical/"run.json",{**task_fields(args,args.start_completed or 0),"session_id":args.session_id,"active_execution":str(folder),"stage":args.level+1,"updated_at":stamp()})
    return folder

def _main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","evaluate","baseline","review","verify","stop","repair","resume","continue","correct","promote"))
    p.add_argument("--run",type=Path,default=ROOT/"runs/delivery"/time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--checkpoint",type=Path)
    p.add_argument('--task',choices=('delivery',goal_reach.TASK),default=None,help='New training task; saved runs remember it')
    p.add_argument("--gui",action="store_true",help="Display the selected actual GPU batch environment; no CPU policy replay")
    p.add_argument("--seed",type=int,default=20260930)
    p.add_argument("--level",type=int,choices=range(STAGE_COUNT),help="Internal 0..8; user-facing stages are 1..9")
    p.add_argument("--stage",type=int,choices=range(1,STAGE_COUNT+1),help="User-facing static terrain difficulty 1..9")
    p.add_argument("--cargo-mass",type=float,default=8.)
    p.add_argument("--distance",type=float,default=8.,help="Maximum full distance; 5..8m corner sampling for the current contract")
    p.add_argument("--mission-upgrade",action="store_true",help="Apply the explicitly requested 5..8m corner contract while preserving saved policy/optimizer/count")
    p.add_argument("--diagnostic-distance",type=float,help="evaluate/current-stage only: near-goal lowering test, never promotion evidence")
    p.add_argument("--smoke-updates",type=int,default=0,help="Verification only; the run ends after N updates and is never promotion evidence")
    p.add_argument("--smoke-boundary",type=int,help="Verification only, needs --smoke-updates: evidence every N updates, a sweep every 2N")
    p.add_argument("--learning-rate",type=float,default=None,help="Must match the frozen project profile")
    p.add_argument("--learning-strategy",choices=("legacy-goal0m-v1","phase-bridge-v1"),help="Versioned training-only sampler; continuation inherits the saved strategy")
    p.add_argument("--num-envs",type=int,help="Benchmark override, allowed only with --smoke-updates")
    p.add_argument("--benchmark-checkpoint",type=Path,help="Finite train smoke under runs/experiments only: compare hardware with one durable policy/optimizer, never a production training source")
    p.add_argument("--profile-change",dest="profile_change_request",help="continue/correct only: the user's instruction that changed configs/gui_learning.json; the restart records it with both hashes")
    p.add_argument("--scope",choices=("auto",CURRENT_STAGE,FULL_SWEEP,"both"),default="auto",help="evaluate: evidence scope; auto is what the stage-local count is due for")
    p.add_argument("--legacy-stage-updates",type=int,help="Explicit stage-local count for a legacy later-stage checkpoint whose saved count may include earlier stages")
    p.add_argument("--smoke-allow-locked-stage",action="store_true",help="Verification only, train with --smoke-updates: allow a terrain stage that is not unlocked. The run stays a never-promotable smoke run and touches neither the production pointer nor the unlock state; refused for production")
    p.add_argument("--validation",action="store_true",help="Compatibility alias; evidence scopes are selected by --scope")
    p.add_argument("--manual-promotion-exam",action="store_true",help="Only after an explicit user request: review/promote a separately frozen all-stage exam outside the 500 schedule")
    p.add_argument("--resume-user-stop",action="store_true",help="Only use after an explicit user request to resume a user-stopped run")
    p.add_argument("--perception-upgrade",action="store_true",help=f"continue/correct only, once: migrate a legacy {LEGACY_SCHEMA} policy to the {ACTOR_INPUTS}-input perceptive layout "
        "(zero input columns keep its behaviour; Adam moments padded, the second at its row mean; count, lineage and seeds continue as in a normal continue)")
    p.add_argument("--validation-noise",type=float,nargs="+",help="with --validate-pair-at: diagnostic validation batches with the approach policy's mean action plus Gaussian noise of each std (validation-N-noise<std>.json, not read by the promotion rule)")
    p.add_argument("--validate-pair-at",type=int,help="correct/continue in approach mode only: before learning, run the boundary validation batch for count N with this checkpoint and the frozen docking policy")
    p.add_argument("--power-mode",default=os.environ.get("LOADSHIFT_POWER_MODE"),help="고성능모드 or 저소음모드 (configs/power-modes.json): tile workers only; the PPO profile never changes")
    args=p.parse_args();args.run=resolve_path(args.run)
    task_infos=None
    if args.mode in ('continue','correct','resume','evaluate','review','promote','verify'):
        pointer=read_json(execution_path(args.run)/'state.json',{}) or read_json(args.run/'run.json',{})
        if pointer.get('task') or pointer.get('schema') in SUPPORTED_SCHEMAS:
            try:args.task=goal_reach.resolve_task(args.task,pointer)
            except ValueError as exc:p.error(str(exc))
        source=args.checkpoint or pointer.get('checkpoint')
        if source and Path(resolve_path(source)).is_file():
            import torch
            try:task_infos=torch.load(resolve_path(source),map_location='cpu',weights_only=True).get('infos') or {}
            except Exception:task_infos=None  # the existing loader reports unreadable policies after task routing
        elif pointer.get('task')==goal_reach.TASK:task_infos={'task':goal_reach.TASK,'schema':goal_reach.SCHEMA}
        if task_infos is None and pointer.get('schema') in SUPPORTED_SCHEMAS:task_infos=pointer
        if args.mode in ('review','promote','verify') and task_infos is None:
            try:task_infos=read_json(find_evidence(args.run)/'evaluation.json')
            except ValueError:pass
    try:select_task(args,task_infos)
    except ValueError as exc:p.error(str(exc))
    if goal_task(args) and (args.perception_upgrade or args.mission_upgrade or args.learning_strategy=='phase-bridge-v1' or args.diagnostic_distance is not None):
        p.error('goal-reach-v1 requires its own 701-input full-mission task; delivery migration/practice options cannot be mixed')
    args.power_mode_record=None
    if args.power_mode:
        global TILE_WORKERS
        from loadshift_q.power_mode import check,resolve
        try:mode=resolve(args.power_mode)
        except ValueError as exc:p.error(str(exc))
        if args.num_envs and args.num_envs!=(goal_reach.NUM_ENVS if goal_task(args) else mode["num_envs"]) and not args.smoke_updates:p.error("A power mode keeps the frozen num_envs")
        TILE_WORKERS=mode["tile_workers"];args.power_mode_record=check(mode)
        print(json.dumps({"power_mode":args.power_mode_record},ensure_ascii=False),flush=True)
        if not args.power_mode_record["os_mode_matches"]:
            print(f"Warning: GPU power limit {args.power_mode_record['gpu_power_limit_w']} W does not match {mode['name']}; set the OS performance mode",file=sys.stderr,flush=True)
    mission_maximum=args.distance
    if args.mission_upgrade and (args.mode not in ('continue','resume') or not 5.<=mission_maximum<=8.):
        p.error('mission-upgrade requires continue/resume and a maximum distance of 5..8m')
    if args.profile_change_request and args.mode not in ("continue","correct"):p.error("--profile-change applies to continue/correct only")
    if args.perception_upgrade and args.mode not in ("continue","correct"):p.error("--perception-upgrade applies to continue/correct only")
    if args.mode not in ("train","baseline","evaluate","verify","review","promote"):args.run=execution_path(args.run)
    if args.checkpoint:args.checkpoint=resolve_path(args.checkpoint)
    if args.diagnostic_distance is not None:
        if args.mode!="evaluate" or args.scope!=CURRENT_STAGE or args.manual_promotion_exam or not math.isfinite(args.diagnostic_distance) or not 0<=args.diagnostic_distance<=.25:
            p.error("diagnostic-distance requires evaluate/current-stage, 0..0.25m, and cannot be promotion evidence")
    if args.manual_promotion_exam and (args.mode not in ("evaluate","review","promote") or args.smoke_updates):p.error("Manual promotion exams are for evaluate/review/promote only, never smoke training")
    # --gui shows the selected actual GPU learning environment. CPU replay is disabled.
    args.viewer=False
    # Only modes that create a run may create its folder; a mistyped --run must not silently become a new empty run.
    # `evaluate` writes beside its checkpoint, or creates --run itself when the result is diagnostic: no empty default folder.
    if args.mode in ("train","baseline"):args.run.mkdir(parents=True,exist_ok=True)
    elif args.mode!="evaluate" and not args.run.is_dir():p.error(f"--run does not exist: {args.run}")
    profile=task_profile(args)["profile"]  # hashed once here, at process start, and reused by every record and rebuild
    if args.learning_rate is not None and args.learning_rate!=profile["learning_rate"]:p.error("Learning rate is frozen in configs/gui_learning.json")
    args.learning_rate=profile["learning_rate"]
    if args.num_envs is not None and (not args.smoke_updates or args.num_envs<1):p.error("num-envs override is for positive-count smoke benchmarks only")
    args.num_envs=args.num_envs or profile["num_envs"]
    args.schedule=Schedule(smoke=bool(args.smoke_updates))
    if args.smoke_boundary is not None:
        if not args.smoke_updates or args.smoke_boundary<1:p.error("--smoke-boundary needs --smoke-updates and a positive boundary")
        args.schedule=Schedule(args.smoke_boundary,2*args.smoke_boundary,smoke=True)
    args.start_completed=None
    args.recovery_attempts=0
    args.episode_start=None
    args.migration=None
    args.perception=True  # every training mode uses the perceptive layout; evaluate() decides per checkpoint, the baseline never does
    args.profile_change=None
    args.stage_entry=None
    args.rollback=None
    args.source_run=None
    args.session_id=args.run.name
    if args.smoke_allow_locked_stage and (args.mode!="train" or not args.smoke_updates):p.error("--smoke-allow-locked-stage is a verification option: train with --smoke-updates only")
    requested_level=args.level is not None or args.stage is not None
    if args.stage is not None and args.level is not None and args.stage!=args.level+1:p.error("stage and level disagree")
    args.level=args.stage-1 if args.stage is not None else (args.level or 0)
    if goal_task(args) and args.mode=='train' and (args.level!=0 or args.checkpoint or args.benchmark_checkpoint):p.error('goal-reach-v1 train starts at stage 1 from the official rough checkpoint')
    if goal_task(args) and (args.cargo_mass!=8. or not 5.<=args.distance<=8.):p.error('goal-reach-v1 requires nominal 8kg cargo and full 5..8m missions')
    if args.benchmark_checkpoint:
        if args.mode!='train' or args.smoke_updates<=0 or args.checkpoint:p.error('benchmark-checkpoint requires finite train smoke without --checkpoint')
        try:args.run.resolve().relative_to((ROOT/'runs/experiments').resolve())
        except ValueError:p.error('benchmark-checkpoint output must stay under runs/experiments')
        args.checkpoint=resolve_path(args.benchmark_checkpoint)
        import torch
        try:metadata=benchmark_metadata(torch.load(args.checkpoint,map_location='cpu',weights_only=True).get('infos') or {})
        except (ValueError,KeyError) as exc:p.error(str(exc))
        if requested_level and args.level!=metadata['level']:p.error('Benchmark must keep the checkpoint stage')
        for key,value in metadata.items():setattr(args,key,value)
    if args.mode=="train" and ((args.run/"state.json").exists() or (args.run/"run.json").exists()):p.error("Run already contains state; use resume/correct or a fresh run")
    if not (0<args.cargo_mass<float('inf') and 0<args.distance<float('inf') and 0<args.learning_rate<=.001) or args.smoke_updates<0:p.error("finite positive mass/distance and learning rate <=0.001 required")
    if args.mode in ("stop","repair"):
        merged=write_control(args.run,args.mode)
        # A run that is not alive can no longer read control.json: stamp the human stop on its state too, so recovery honors it from state alone.
        stamped=args.mode=="stop" and merged["action"]=="stop" and not gpu_job_live() and stamp_user_stop(args.run)
        print(json.dumps({**merged,"state_stamped":bool(stamped)}));return
    if args.mode=="verify":
        # Read-only integrity check: one evidence directory (READY manifest + frozen checkpoint) or every checkpoint of a run.
        if (args.run/"evaluation.json").is_file():
            ok,reason=verify_frozen_evidence(args.run,json.loads((args.run/"evaluation.json").read_text(encoding="utf-8")))
            print(json.dumps({"complete":ok,"reason":reason,"evidence":str(args.run)}));raise SystemExit(0 if ok else 1)
        print(json.dumps(scan_evidence(args.run,verify=True)));return
    if args.mode in ("review","promote"):
        try:base=find_evidence(args.run)
        except ValueError as exc:p.error(str(exc))
        report=json.loads((base/"evaluation.json").read_text(encoding="utf-8"));review=json.loads((base/"visual-review.json").read_text(encoding="utf-8"))
        gate=review_gate(report,review,base)
        write_json(base/"gate.json",gate)
        if args.mode=="promote":
            if report.get("manual_promotion_exam") and not args.manual_promotion_exam:p.error("Manual exam promotion requires explicit --manual-promotion-exam user authorization")
            if gate["passed"] is not True:p.error("Only a complete, reviewed 500-update full sweep (stages 1..current twice, one frozen checkpoint, complete 1280x720 clips) can promote")
            if report["level"]>=STAGE_COUNT-1:p.error("Final implemented terrain stage; further tasks remain locked")
            curriculum=curriculum_path(args)
            if report["level"]>task_unlocked(args):p.error("Cannot skip a locked stage")
            freeze=read_json(base.parent/"freeze.json") or {}
            run=resolve_path(freeze.get("run",base.parent.parent))
            newest,continues=newest_same_stage_run(run)
            if not continues:p.error(f"The newest run of this stage ({newest}) is a rollback that does not continue the certified policy; it keeps learning, and a later full sweep of its own policy can be promoted")
            promoted=handoff_consumer(newest,None) or handoff_consumer(run,None)
            if promoted is not None:p.error(f"This stage was already promoted into {promoted}")
            request=promotion_request(report,base,review);request["run"]=str(run)
            # Delivered to the newest same-stage run whether or not it is alive: a live process applies it at its next update,
            # a stopped or crashed one is started into the next stage by `resume --run` on exactly this folder.
            for target in dict.fromkeys((run,newest)):write_json(target/"promotion-request.json",request)
            write_json(curriculum,curriculum_with_pending(read_json(curriculum,{}),request,newest/"promotion-request.json"))
            control=write_control(newest,"promote",request=request)
            print(json.dumps({"passed":True,"promotion_request":str(newest/"promotion-request.json"),"target_run":str(newest),"resume_run":str(newest),
                "live_process":gpu_job_live(),"control_action":control["action"],"human_stop":control["action"]=="stop",
                "unlock":"pending: committed only when resume starts the next stage from a valid handoff"}));return
        print(json.dumps({"passed":gate["passed"],"scope":gate["scope"],"promotion_eligible_scope":gate["promotion_eligible_scope"]}));return
    if args.level>0 and args.mode in ("train","continue","correct") and args.level>task_unlocked(args):
        if not args.smoke_allow_locked_stage:p.error("This terrain difficulty is locked; promotion evidence is required")
        print("Locked terrain stage allowed for a smoke run only: it stays non-promotable and writes no production state.",flush=True)
    from filelock import FileLock,Timeout
    gpu_lock=FileLock(str(ROOT/"runs/delivery/gpu.lock"))
    try:gpu_lock.acquire(timeout=0)
    except Timeout:p.error("Another delivery GPU run is active; wait for its handoff or a human stop")
    pretrained=setup(goal_reach.TASK) if goal_task(args) else setup()
    if args.mode=="train" and args.checkpoint and digest(args.checkpoint)!=digest(pretrained) and not args.benchmark_checkpoint:
        p.error("train --checkpoint accepts only the official teacher; resume a delivery policy with continue, correct or resume (they keep its stage-local count, lineage and the human-stop gate)")
    if args.mode=="baseline":
        evaluate(args,pretrained,args.run,True,True,scope="baseline")
        write_json(ROOT/"runs/delivery/baseline-reference.json",{"run":str(args.run)})
        return
    if args.mode=="evaluate":
        if not args.checkpoint:p.error("evaluate requires --checkpoint")
        import torch
        infos=torch.load(args.checkpoint,map_location="cpu",weights_only=True).get("infos") or {}
        if not requested_level:args.level=infos.get("level",0)
        args.cargo_mass=infos.get("cargo_mass",args.cargo_mass)
        args.distance=infos.get("mission_distance",args.distance)
        if args.learning_strategy is None:args.learning_strategy=(infos.get("learning_strategy") or {}).get("version","legacy-goal0m-v1")
        if args.diagnostic_distance is not None:
            args.distance=args.diagnostic_distance;args.schedule=Schedule(smoke=True)
        try:completed=stage_counter(infos,args.legacy_stage_updates)["stage_updates"]
        except ValueError as exc:p.error(str(exc))
        scopes={"both":(CURRENT_STAGE,FULL_SWEEP),CURRENT_STAGE:(CURRENT_STAGE,),FULL_SWEEP:(FULL_SWEEP,)}.get(args.scope) or args.schedule.scopes(completed) or (CURRENT_STAGE,)
        freeze_path=args.checkpoint.parent/"freeze.json"
        if not freeze_path.is_file():freeze_path=args.checkpoint.parent/f"model_{completed}"/"freeze.json"
        freeze=read_json(freeze_path) or {}
        frozen=args.checkpoint.name==f"model_{completed}.pt" and freeze.get("checkpoint_sha256")==digest(args.checkpoint)
        if args.diagnostic_distance is not None:frozen=False
        if args.manual_promotion_exam:
            if args.scope!=FULL_SWEEP or args.distance!=2.:p.error("Manual promotion exam requires full-sweep and the complete 2m mission")
            args.run.mkdir(parents=True,exist_ok=True);freeze_path=args.run/"freeze.json"
            freeze={**task_fields(args,completed),"schema":schema_for(args),"run":str(args.checkpoint.parent.resolve()),"checkpoint_name":args.checkpoint.name,
                "checkpoint_sha256":digest(args.checkpoint),"completed_updates":completed,"level":args.level,
                "scopes_due":[FULL_SWEEP],"manual_promotion_exam":True,"requested_by":"user","created_at":stamp()}
            if freeze_path.exists():
                freeze=read_json(freeze_path)
                if freeze.get("checkpoint_sha256")!=digest(args.checkpoint):p.error("Manual freeze already names a different checkpoint")
            else:write_json(freeze_path,freeze)
            frozen=True
        if frozen:
            boundary=freeze.get("boundary") or {}
            args.schedule=Schedule(boundary.get("interval",args.schedule.interval),boundary.get("sweep_interval",args.schedule.sweep),smoke=bool(freeze.get("smoke")))
            if args.scope=="auto":scopes=tuple(freeze.get("scopes_due") or scopes)
        for scope in scopes:
            # The evidence of a frozen checkpoint belongs in its own model_<N>/<scope> directory, where it verifies and promotes; anything else is diagnostic under --run.
            canonical=frozen and scope in (freeze.get("scopes_due") or ())
            target=freeze_path.parent/scope if canonical else args.run/scope
            if (target/"READY.json").is_file():
                print(json.dumps({"skipped":str(target),"reason":"complete evidence is never overwritten"}));continue
            evaluate(args,args.checkpoint,target,scope=scope,freeze_path=freeze_path if frozen else None,completed=completed)
            print(json.dumps({"evidence":"complete","scope":scope,"dir":str(target),"canonical":bool(canonical)}))
        return
    if args.mode=="resume":
        # Explicit stage change: the stage-local counter resets here and nowhere else.
        try:
            source=promotion_source(args.run)
            state=read_json(source/"state.json",{}) or {}
            if human_stop(state,read_json(source/"control.json")) and not args.resume_user_stop:raise ValueError("A user-stopped run requires an explicit user resume request")
            if same_stage_descendants(source) and not (source/"stage-handoff.json").exists():
                raise ValueError(f"This run was continued after its certificate; resume from its newest run instead: {newest_same_stage_run(source)[0]}")
            handoff=load_handoff(source)
            consumer=handoff_consumer(source,handoff)
            if consumer is not None and run_has_progress(consumer):
                raise ValueError(f"This handoff was already resumed into {consumer}; continue that run instead (a second resume would reset its stage counter)")
            # A zero-progress consumer may be retried when its start failed, never when the user stopped it (state or control file): that stop is not
            # lifted by asking the parent again. Only an explicit user resume retries it, and the consumed handoff keeps naming every earlier consumer.
            if consumer is not None and human_stop(read_json(consumer/"state.json") or {},read_json(consumer/"control.json")) and not args.resume_user_stop:
                raise ValueError(f"The stage run {consumer} that consumed this handoff was stopped by the user before its first update; it is not started again implicitly "
                    "(an explicit user resume request may retry it with --resume-user-stop)")
        except ValueError as exc:p.error(str(exc))
        if requested_level and args.level!=handoff["to_level"]:p.error("Resume advances exactly one stage; level/stage must match the promotion")
        if handoff["from_level"]>task_unlocked(args):p.error("The promoted stage itself is not unlocked")
        lineage=handoff["lineage"]
        args.level=handoff["to_level"];args.checkpoint=resolve_path(handoff["start"]["checkpoint"])
        args.cargo_mass=lineage["cargo_mass"];args.distance=lineage["mission_distance"];args.seed=lineage["master_seed"];args.episode_start=lineage["next_episode"]
        if args.learning_strategy is None:
            import torch  # resume reaches here before the continue/correct branch imports it
            saved_strategy=torch.load(args.checkpoint,map_location="cpu",weights_only=True).get("infos",{}).get("learning_strategy") or {}
            args.learning_strategy=saved_strategy.get("version","legacy-goal0m-v1")
        if args.mission_upgrade:
            args.migration={"kind":"mission-contract-upgrade","from_distance":args.distance,"to_range":[5.,mission_maximum]}
            args.distance=mission_maximum
        args.retry_episode=None
        # A retry (the consumer made no update, whatever ended it: user stop, failed start or hard crash) never replays the episodes it already used.
        if consumer is not None:args.episode_start,args.retry_episode=retry_episode(lineage["next_episode"],consumer)
        # The stage change is committed below: refuse a legacy start policy before the handoff is consumed (the flag migrates continue/correct only).
        if saved_schema(args.checkpoint)==LEGACY_SCHEMA:p.error(f"The promoted policy has the legacy {LEGACY_ACTOR_INPUTS}-input layout ({LEGACY_SCHEMA}); this code trains the {ACTOR_INPUTS}-input layout. "
            "Resume with the code that trained it, or migrate a continue/correct run of that stage first")
        args.start_completed=0;args.recovery_attempts=0;args.stage_entry=stage_entry(handoff)
        args.session_id=session_name(source)
        args.source_run=source
        create_execution(args,"stage")
        # Only now, with a valid handoff and its child folder, is the handoff consumed and the next stage unlocked.
        mark_consumed(source,handoff,args.run)
        curriculum=curriculum_path(args)
        write_json(curriculum,curriculum_committed(read_json(curriculum,{}),handoff,args.run,source/"promotion-request.json"))
    if args.mode in ("continue","correct"):
        state_path=args.run/"state.json"
        state=json.loads((state_path if state_path.exists() else args.run/"evaluation.json").read_text(encoding="utf-8"))
        if state.get("stage_change") or state.get("status")=="awaiting_stage_change":p.error("This run applied a promotion handoff; use resume for the next stage")
        promoted=handoff_consumer(args.run,None)
        if promoted is not None:p.error(f"This run was promoted into {promoted}; continue or resume that stage run instead")
        if not state.get("checkpoint"):p.error("This run recorded no durable checkpoint (state written by older code, or it never started); it cannot be recovered through the CLI")
        failed_checkpoint=resolve_path(state["checkpoint"])
        if not failed_checkpoint.is_file():p.error(f"Durable checkpoint is missing: {failed_checkpoint}")
        import torch
        infos=torch.load(failed_checkpoint,map_location="cpu",weights_only=True).get("infos") or {}
        if infos.get("smoke") and not args.smoke_updates:p.error("The saved policy comes from a smoke run (verification only, possibly on a stage that is not unlocked); it cannot seed a production restart")
        if infos.get("live_preview"):p.error("The saved policy is a live GUI preview snapshot (nonboundary); it is never a recovery source")
        # A stop written after the process ended is in control.json only; it is a human stop all the same. The GPU lock held here proves no source process is alive.
        try:metadata=recovery_metadata(state,infos,args.resume_user_stop,args.legacy_stage_updates,read_json(args.run/"control.json"))
        except ValueError as exc:p.error(str(exc))
        if requested_level and args.level!=metadata["level"]:p.error("Correction/continuation cannot change difficulty")
        for key,value in metadata.items():setattr(args,key,value)
        if args.learning_strategy is None:args.learning_strategy=(infos.get("learning_strategy") or {}).get("version","legacy-goal0m-v1")
        if args.mission_upgrade:
            args.migration={"kind":"mission-contract-upgrade","from_distance":args.distance,"to_range":[5.,mission_maximum]}
            args.distance=mission_maximum
        if args.profile_change_request:
            # The fixed profile changes only on the user's word, once, recorded with both hashes; the restart then saves under the new one.
            fixed=task_profile(args)  # 2026-10-26: goal-reach overrides num_envs (goal_reach.NUM_ENVS); prepare() checks against this profile
            source=infos
            if args.mode=="correct" and args.checkpoint:  # 2026-10-26: a rollback restarts from --checkpoint, whose profile prepare() compares
                source=torch.load(resolve_path(args.checkpoint),map_location="cpu",weights_only=True).get("infos") or {}
            if source.get("profile_sha256")==fixed["profile_sha256"]:p.error("--profile-change was given but the training profile is unchanged")
            args.profile_change={"kind":"profile-change","requested_by":"user","instruction":args.profile_change_request,"recorded_at":stamp(),
                "from_profile_sha256":source.get("profile_sha256"),"to_profile_sha256":fixed["profile_sha256"],
                "from_profile":source.get("frozen_profile"),"to_profile":fixed["profile"]}
        args.source_run=args.run  # frozen checkpoints and evidence of this stage live here and in the runs it restarted from
        args.session_id=session_name(args.source_run)
        if args.mode=="continue":args.checkpoint=failed_checkpoint
        elif not args.checkpoint:p.error("correct requires a rollback --checkpoint")
        source_infos=None
        if digest(args.checkpoint)!=digest(pretrained):
            source_infos=torch.load(args.checkpoint,map_location="cpu",weights_only=True).get("infos") or {}
            if source_infos.get("schema") not in SUPPORTED_SCHEMAS:p.error("Rollback policy must be the official teacher or current-schema policy")
            try:goal_reach.resolve_task(args.task,source_infos)
            except ValueError as exc:p.error(str(exc))
            if source_infos.get("schema")==LEGACY_SCHEMA and not args.perception_upgrade:
                p.error(f"The policy has the legacy {LEGACY_ACTOR_INPUTS}-input layout ({LEGACY_SCHEMA}); this code trains the {ACTOR_INPUTS}-input layout. "
                    "Pass --perception-upgrade once to migrate it (zero input columns, same outputs, optimizer kept), or continue it with the code that trained it")
            if source_infos.get("smoke") and not args.smoke_updates:p.error("The rollback policy comes from a smoke run (verification only); it cannot seed a production restart")
            if source_infos.get("live_preview"):p.error("The rollback policy is a live GUI preview snapshot (nonboundary); it is never a recovery source")
        if args.perception_upgrade:
            if (source_infos or {}).get("schema")!=LEGACY_SCHEMA:p.error(f"--perception-upgrade applies only to a {LEGACY_SCHEMA} policy; this source is "
                f"{(source_infos or {}).get('schema') or 'the official teacher'}")
            # One migration record per restart: an earlier one (the mission-contract upgrade, or this one before a first save) is kept under "previous".
            earlier=args.migration if isinstance(args.migration,dict) else None
            if earlier and earlier.get("kind")=="perception-upgrade":earlier=earlier.get("previous")
            args.migration={"kind":"perception-upgrade","from_schema":LEGACY_SCHEMA,"to_schema":SCHEMA,"from_actor_inputs":LEGACY_ACTOR_INPUTS,"to_actor_inputs":ACTOR_INPUTS,
                "added":["goal_relative:4","height_scan:247"],"init":"zero input columns, Adam exp_avg zero, exp_avg_sq row mean of the old columns","progress_cap":"speed_for_level","recorded_at":stamp(),
                **({"previous":earlier} if earlier else {})}
        if args.mode=="correct":args.rollback=correct_rollback(args.checkpoint,source_infos,args.level,args.start_completed)
        create_execution(args,args.mode)
    if args.mode=="train":create_execution(args,"train")
    source=args.checkpoint or pretrained
    checkpoint,completed=train(args,args.run,source,digest(source)==digest(pretrained))
    final=read_json(args.run/"state.json",{}) or {}
    print(json.dumps({"status":final.get("status"),"completed_updates":completed,"checkpoint":str(checkpoint),"stop_reason":final.get("stop_reason")}))

def close_shared_viewer():
    """Close the shared GL window once, while Python callbacks still exist."""
    global _shared_visualizer
    if _shared_visualizer is not None:
        viewer=_shared_visualizer._viewer
        _shared_visualizer=None
        if viewer is not None:viewer.close()

def main():
    try:
        return _main()
    finally:
        close_shared_viewer()
        if len(sys.argv)>1 and sys.argv[1] in ('train','continue','correct','resume'):
            try:
                from loadshift_q.review_events import enqueue_recovery
                enqueue_recovery()
            except Exception as exc:print(f'Recovery event enqueue failed: {exc}',file=sys.stderr,flush=True)

if __name__=="__main__":main()
