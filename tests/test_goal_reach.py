"""Goal-reach-v1 CPU contracts; no simulator or workflow mode is launched (2026-10-11)."""
import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import pytest
import torch
from tensordict import TensorDict
from loadshift_q import goal_reach as task
from loadshift_q.geodesic import distance_field, GeodesicGrid, sample_distances
from loadshift_q.goal_terrain import obstacle_parameters, draw_obstacles, rectangle

ROOT=Path(__file__).resolve().parents[1]
OFFICIAL=Path('C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/assets/pretrained/anymal-c-rough-official.pt')
V4_UNTOUCHED_SHA256='0c74ecf625006f05fe54de1f02197e580438a6c95e60eb92012f45060c5ed96c'


def test_wall_detour_border_and_bilinear():
    wall={'xy':[4.,4.],'yaw':math.pi/2,'length':3.,'width':.2}
    field=distance_field((6.,4.),[wall])
    assert field[20,40]>4.5
    assert np.isinf(field[:5]).all() and np.isinf(field[:,:5]).all() and np.isinf(field[-5:]).all()
    grid=GeodesicGrid(torch.tensor([[[0.,2.],[1.,3.]]]),torch.tensor([[10.,20.]]),1.)
    assert sample_distances(grid,torch.tensor([[10.25,20.5]]),torch.tensor([0])).item()==1.25
    assert torch.isinf(sample_distances(grid,torch.tensor([[9.,20.]]),torch.tensor([0]))).all()
    grid=GeodesicGrid(torch.from_numpy(field[None]),torch.zeros(1,2))
    assert torch.isfinite(sample_distances(grid,torch.tensor([[2.,4.]]),torch.tensor([0]))).all()
    assert torch.isinf(sample_distances(grid,torch.tensor([[4.,4.]]),torch.tensor([0]))).all()


@pytest.mark.parametrize('stage',range(1,10))
def test_obstacle_counts_sizes_clear_zones_and_reachability(stage):
    p=obstacle_parameters(stage);start=np.array([1.,1.]);goal=np.array([6.5,6.5])
    objects,field,redraws=draw_obstacles(stage,17,start,goal)
    for kind,lo,hi in (('boxes',p[0],p[1]),('trenches',p[4],p[5]),('walls',p[8],p[9])):
        selected=[o for o in objects if o['component']==kind];assert lo<=len(selected)<=hi
        for o in selected:
            assert np.linalg.norm(np.array(o['xy'])-start)>.65+np.hypot(o['length'],o['width'])/2
            assert (rectangle(o)>=.4).all() and (rectangle(o)<=7.6).all()
            if kind=='boxes':assert .6<=o['length']<=1.2 and o['length']==o['width'] and p[2]<=o['height_m']<=p[3]
            elif kind=='trenches':assert o['height_m']==-.4 and p[6]<=o['width']<=p[7] and 1<=o['length']<=2.5
            else:assert o['height_m']==1. and o['width']==.2 and 1<=o['length']<=3.
    assert np.isfinite(field[10,10]) and redraws<100


def test_obstacles_are_redrawn_when_the_geodesic_check_fails(monkeypatch):
    import loadshift_q.goal_terrain as terrain
    actual=terrain.distance_field;calls=[]
    def check(*a,**kw):
        calls.append(1)
        return np.full((81,81),np.inf) if len(calls)==1 else actual(*a,**kw)
    monkeypatch.setattr(terrain,'distance_field',check)
    _,field,redraws=terrain.draw_obstacles(4,17,[1.,1.],[6.5,6.5])
    assert redraws==1 and np.isfinite(field[10,10])


def test_a_tile_whose_walls_never_fit_falls_back_to_a_wall_free_draw(monkeypatch):
    # s7 3947 restart (2026-10-29): one tile failed all 100 redraws and stopped the training; the 101st draw leaves the walls out
    import loadshift_q.goal_terrain as terrain
    actual=terrain.distance_field
    def check(goal,walls,**kw):return np.full((81,81),np.inf) if walls else actual(goal,walls,**kw)
    monkeypatch.setattr(terrain,'distance_field',check)
    objects,field,redraws=terrain.draw_obstacles(7,17,[1.,1.],[6.5,6.5])
    assert redraws==100 and not any(o['component']=='walls' for o in objects) and np.isfinite(field[10,10])
    monkeypatch.setattr(terrain,'distance_field',lambda *a,**kw:np.full((81,81),np.inf))
    with pytest.raises(ValueError,match='stage 7, seed 17'):terrain.draw_obstacles(7,17,[1.,1.],[6.5,6.5])


def test_v5_mesh_has_a_real_trench_and_default_v4_matches_the_untouched_export():
    from loadshift_q.mixed_terrain import build_scene,CONTRACT,OBSTACLE_CONTRACT
    from loadshift_q.terrain_lookup import surface_heights
    import trimesh
    args=(4,17,math.pi/4,6.,(8.,8.),(1.,1.))
    meshes,origin,meta=build_scene(*args,contract=OBSTACLE_CONTRACT)
    assert meta['contract']==task.TERRAIN and len(meta['wall_footprints'])==1
    trench=next(o for o in meta['obstacles'] if o['component']=='trenches')
    v4=build_scene(*args)[0]
    point=np.array([trench['xy']]);old=surface_heights(v4[0].vertices,v4[0].faces,point)
    new=surface_heights(meshes[0].vertices,meshes[0].faces,point)
    assert .35<old[0]-new[0]<.45
    centre=meshes[0].triangles_center;tile=((centre[:,:2]>=0)&(centre[:,:2]<=8)).all(1)
    assert tile.sum()<5000  # no dense whole-tile subdivision for one narrow trench (the welded apron lies outside the tile)
    # v4 mesh of these arguments from the code before goal-reach (da8512b^, src/loadshift_q/mixed_terrain.py), hashed 2026-10-11.
    # It replaces a comparison with an external goal-head checkout that no longer exists.
    m=trimesh.util.concatenate(v4)
    assert CONTRACT=='mixed-natural-initial-v4' and hashlib.sha256(m.vertices.tobytes()+m.faces.tobytes()).hexdigest()==V4_UNTOUCHED_SHA256


def test_scan_order_matches_official_grid_pattern_and_coarse_order():
    from isaaclab.sensors.ray_caster.patterns import GridPatternCfg, grid_pattern
    points,_=grid_pattern(GridPatternCfg(resolution=.1,size=[1.6,1.0],ordering='xy'),device='cpu')
    torch.testing.assert_close(task.scan_offsets(),points[:,:2],atol=2e-7,rtol=1e-5)
    coarse=task.scan_offsets(coarse=True)
    assert coarse.shape==(221,2) and coarse[0].tolist()==[-1.,-1.5] and coarse[16].tolist()==[3.,-1.5] and coarse[17].tolist()==[-1.,-1.25]


def test_real_observation_manager_fixed_701_order_and_training_only_noise():
    from test_perception_observations import fake_env
    from loadshift_q.isaac.goal_reach import GoalReachCfg, height_scan
    from isaaclab.managers import ObservationManager, ObservationTermCfg
    env=fake_env([[0,0,.7]],[0],[[6,0,.08]],goal_ground=[.2]);env.cfg=GoalReachCfg(evaluation=True)
    env.episode_length_buf=torch.tensor([2]);env.episode_distance=torch.tensor([6.]);env.step_dt=.02
    env.proprio_history=torch.arange(240.).reshape(1,8,30)
    manager=ObservationManager(env.cfg.observations,env);obs=manager.compute()
    assert obs['policy'].shape==(1,task.INPUTS) and obs['privileged'].shape==(1,task.PRIVILEGED)
    names=[n for n,t in env.cfg.observations.policy.__dict__.items() if isinstance(t,ObservationTermCfg)]
    assert names==['base_lin_vel','base_ang_vel','projected_gravity','velocity_commands','joint_pos','joint_vel','actions','height_scan','goal_relative','remaining_time','coarse_scan','history','near_goal']+(['scan_known'] if task.ONBOARD_PERCEPTION else [])
    assert torch.allclose(obs['policy'][:,48:235],torch.full((1,187),.2))
    assert obs['policy'][0,235:239].tolist()==pytest.approx([.75,0.,.75,.1])
    assert 0<obs['policy'][0,239]<=1 and torch.allclose(obs['policy'][:,240:461],torch.full((1,221),.1))
    assert torch.equal(obs['policy'][:,461:701],env.proprio_history.flatten(1))
    assert obs['policy'][0,701:706].tolist()==pytest.approx([1.,0.,1.,0.,0.])  # near-goal inputs (704-v2): 6 m ahead clips to 1; v12f: no stop yet
    if task.ONBOARD_PERCEPTION:assert torch.equal(obs['policy'][:,706:],torch.ones(1,task.ONBOARD_INPUTS))  # no onboard map on this fake env: the ground-truth scan, all known
    assert torch.equal(height_scan(env),height_scan(env))
    env.cfg.evaluation=False;noisy=height_scan(env)
    assert not torch.equal(noisy,height_scan(env)) and (noisy-.2).abs().max()<=.100001


def test_official_checkpoint_expansion_equals_mean_on_1000_random_inputs():
    torch.set_num_threads(2)
    saved=torch.load(OFFICIAL,map_location='cpu',weights_only=True);expanded=task.expand_rough(saved)
    model=saved['model_state_dict']
    def actor(width):return torch.nn.Sequential(torch.nn.Linear(width,512),torch.nn.ELU(),torch.nn.Linear(512,256),torch.nn.ELU(),torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,12))
    old,new=actor(235),actor(task.INPUTS)
    old.load_state_dict({k.removeprefix('actor.'):v for k,v in model.items() if k.startswith('actor.')})
    new.load_state_dict({k.removeprefix('mlp.'):v for k,v in expanded['actor_state_dict'].items() if k.startswith('mlp.')})
    torch.manual_seed(20261011);x=torch.randn(1000,task.INPUTS);x[:,235:]*=100
    with torch.no_grad():torch.testing.assert_close(new(x),old(x[:,:235]),atol=1e-5,rtol=1e-5)
    assert torch.count_nonzero(expanded['actor_state_dict']['mlp.0.weight'][:,235:])==0
    assert expanded['critic_state_dict']['mlp.0.weight'].shape==(512,task.INPUTS+task.PRIVILEGED)
    assert torch.equal(expanded['actor_state_dict']['distribution.std_param'],model['std']) and 'optimizer_state_dict' not in expanded


def test_schedule_progress_stall_arrival_timeout_and_scripted_docking():
    assert [task.alpha(i) for i in (0,200,700,1200,2000)]==[1.,1.,.5,0.,0.] and task.alpha(0,True)==0.
    assert task.alpha(0,level=1)==task.alpha(700,level=8)==0.  # promotion restarts the stage count; the scaffold must not return
    p=task.progress(torch.tensor([2.,2.,2.]),torch.tensor([0.,4.,0.]),.02,torch.tensor([False,False,True]))
    assert p.tolist()==pytest.approx([.6,-1.,0.])
    assert task.stall(torch.tensor([0.,.1,0.,0.,0.]),torch.tensor([1.,1.,.5,.1,0.])).tolist()==pytest.approx([1.,0.,1.,1-math.exp(-(.1/.15)**2),0.],abs=1e-4)  # v8: continuous, no 0.5 m gap
    assert task.arrival(torch.tensor([.25,.25,.26]),torch.tensor([.04,.05,.01]),torch.tensor([2.,2.,2.]),torch.tensor([3.,3.,3.])).tolist()==[True,False,False]
    assert task.timeout(torch.tensor([3.,3.]),torch.tensor([3.,3.]),torch.tensor([False,True])).tolist()==[True,False]
    assert task.smoothstep(torch.tensor([0.,.25,1.5])).tolist()==pytest.approx([0.,.15625,1.])
    # foot-fixed IK step (2026-10-12): with an identity Jacobian the joints move by feedforward + gain * error, clamped per step
    eye=torch.eye(3).expand(2,4,3,3)
    dq=task.ik_step(eye,torch.tensor([.1,0.,0.]).expand(2,4,3),torch.tensor([0.,.01,0.]).expand(2,4,3),gain=.1,damping=0.)
    assert dq[0,0].tolist()==pytest.approx([.01,.01,0.],abs=1e-6) and task.IK_GAIN==0.
    # v5: the stop's PD offset fades from its full value to a gravity-sized clip over IK_OFFSET_BLEND_S
    offset=torch.tensor([[.4,-.05,-.3]]).expand(3,3)
    out=task.lowering_offset(offset,torch.tensor([0.,.25,1.]))
    assert out[0].tolist()==pytest.approx([.4,-.05,-.3]) and out[1].tolist()==pytest.approx([.25,-.05,-.2]) and out[2].tolist()==pytest.approx([.1,-.05,-.1])
    assert task.ik_step(eye,torch.ones(2,4,3),torch.zeros(2,4,3),gain=1.,damping=0.).max()==pytest.approx(task.IK_MAX_STEP)


def test_shared_rsl_storage_and_actual_ppo_critic_warmup(monkeypatch):
    import sys
    monkeypatch.syspath_prepend(str(ROOT/'scripts'));import delivery_workflow as wf
    obs=TensorDict({'policy':torch.randn(2,task.INPUTS),'privileged':torch.randn(2,task.PRIVILEGED)},batch_size=[2])
    env=NS(args=NS(task=task.TASK),device='cpu',cfg={},num_envs=2,num_actions=12,get_observations=lambda:obs)
    runner=wf.runner_for(env);alg=runner.alg
    assert runner.cfg['obs_groups']=={'actor':['policy'],'critic':['policy','privileged']}
    assert alg.storage.observations['policy'].shape[-1]==task.INPUTS==(1114 if task.ONBOARD_PERCEPTION else 706) and alg.storage.observations['privileged'].shape[-1]==task.PRIVILEGED
    assert alg.actor.obs_dim==task.INPUTS and alg.critic.obs_dim==task.INPUTS+task.PRIVILEGED
    loaded=wf.load_policy(runner,OFFICIAL,pretrained=True)
    assert not alg.optimizer.state and torch.equal(alg.actor.state_dict()['distribution.std_param'],loaded['actor_state_dict']['distribution.std_param'])
    before={k:v.clone() for k,v in alg.actor.state_dict().items()};critic={k:v.clone() for k,v in alg.critic.state_dict().items()}
    assert task.critic_warmup(alg,0)
    with torch.inference_mode():
        for _ in range(32):
            alg.act(obs);alg.process_env_step(obs,torch.ones(2),torch.zeros(2,dtype=torch.long),{'log':{}})
        alg.compute_returns(obs)
    alg.update()
    assert all(torch.equal(v,before[k]) for k,v in alg.actor.state_dict().items())
    assert any(not torch.equal(v,critic[k]) for k,v in alg.critic.state_dict().items())
    assert not task.critic_warmup(alg,100) and all(p.requires_grad for p in alg.actor.parameters())


def test_reward_configuration_and_no_delivery_rewards(monkeypatch):
    monkeypatch.setattr(task,"APPROACH_SKILL",False)  # the docking-skill reward table (TRAIN_SKILL may be approach)
    from loadshift_q.isaac.goal_reach import GoalReachCfg
    from isaaclab.managers import RewardTermCfg
    cfg=GoalReachCfg();weights={n:t.weight for n,t in cfg.rewards.__dict__.items() if isinstance(t,RewardTermCfg)}
    # v6: the supported stop pays 100 again (arrival, v5 paid 50) and the settled stance +50 on top (settled); settle_pose pays the tidy stance per second.
    assert weights==dict(geodesic_progress=4.,arrival=20.,docking=50.,docked=300.,dock_imitation=10.,dock_still=20.,dock_calm=-2.,dock_ready=10.,undelivered=-50.,crouch_away=-4.,time=-1.,stall=-1.,near_goal=3.,stop_ready=10.,stance=5.,braking=-15.,failure=-200.,timeout=-50.,lin_vel_z_l2=-2.,ang_vel_xy_l2=-.05,dof_torques_l2=-1e-5,dof_acc_l2=-2.5e-7,action_rate_l2=-.01,cargo_motion=-.05,feet_air_time=.125,undesired_contacts=-1.)
    assert weights['arrival']==task.STOP_BONUS_V12==20. and weights['docked']==task.DOCK_BONUS==300.  # settled is an addition, not a share of the stop bonus
    terms=[n for n,t in cfg.terminations.__dict__.items() if t is not None]
    assert {'arrived','dock_timeout','dwell','base_contact','cargo_lost','time_out'}<=set(terms)
    assert not cfg.bridge_practice and cfg.full_missions_only==(not task.DOCK_PRACTICE) and task.DOCK_PRACTICE  # v12d: 0 m docking practice in training


def test_goal_contract_numeric_gate_and_calibration_do_not_require_docking(tmp_path):
    from loadshift_q.gate_calibration import trial_numeric, calibrate
    from loadshift_q.training_gate import numerical_gate,digest
    rows=[dict(arrived=True,arrival_time_s=10.,time_limit_s=24.,time_s=10.,distance=.2,speed=.1,unsafe_body_contact=False,cargo_lost=False,docking_verified=False,docking_contract='goal-reach-v1')]
    (tmp_path/'video.mp4').write_bytes(b'test-video');(tmp_path/'rows.json').write_text(json.dumps(rows))
    trial=dict(task=task.TASK,docking_contract='goal-reach-v1',scenario={'level':0},success=True,arrived=True,arrival_time_s=10.,time_limit_s=24.,
        fall=False,cargo_loss=False,video='video.mp4',video_sha256=digest(tmp_path/'video.mp4'),timeseries='rows.json',timeseries_sha256=digest(tmp_path/'rows.json'))
    assert trial_numeric(trial,rows)['passed'] and numerical_gate([trial],tmp_path)
    report=dict(schema=task.SCHEMA,trials=[trial],checkpoint_sha256='x',completed_updates=500)
    visual=dict(reviewer='cpu-test',trials=[dict(trial=0,verdict='pass',observation='arrival, cargo retained')])
    result=calibrate(report,visual,tmp_path);assert result['trials'][0]['case']=='agree_pass' and result['criteria_contract']==task.CONTRACT
    assert not task.numeric_success({**trial,'fall':True})  # without rows the trial's transport fields decide
    assert not task.numeric_success(trial,[{**rows[0],'arrival_time_s':25.}])
    assert not task.numeric_success(trial,[{**rows[0],'distance':.3}]) and not task.numeric_success(trial,[{**rows[0],'speed':.4}])


def test_a_diagonal_tip_is_judged_on_the_body_tilt_the_formal_mission_ends_on(monkeypatch,tmp_path):
    """s7 4200 trial 13: the formal fall_end ended the mission on acos(-g_z) = 45.11 deg, but the record took max(|roll|, |pitch|) = 44.98 deg
    and saw no fall. Every judge now uses the body tilt, acos(cos roll x cos pitch)."""
    import loadshift_q.promotion_rule as rule
    from loadshift_q.training_gate import body_tilt_deg, needs_correction
    th,a=math.radians(45.11),math.radians(37.)
    g=(-math.sin(th)*math.cos(a),math.sin(th)*math.sin(a),-math.cos(th))
    tip=dict(roll_deg=math.degrees(math.atan2(-g[1],-g[2])),pitch_deg=math.degrees(math.atan2(g[0],math.hypot(g[1],g[2]))))
    assert max(abs(tip['roll_deg']),abs(tip['pitch_deg']))<45<body_tilt_deg(tip) and body_tilt_deg(tip)==pytest.approx(45.11)
    assert body_tilt_deg({'roll_deg':30.,'pitch_deg':0.})==pytest.approx(30.) and body_tilt_deg({})==0.
    outcome=task.phase_outcome([{**tip,'cargo_lost':False}])
    assert outcome['fall'] and outcome['max_tilt_deg']==pytest.approx(45.11)
    window=tmp_path/'run'/'training-windows'/'w.json';window.parent.mkdir(parents=True)
    window.write_text(json.dumps([dict(tip,terrain_parameters={'stage':7},training_sample_kind='full-mission',arrived=False,cargo_lost=False)]),encoding='utf-8')
    monkeypatch.setattr(rule,'CACHE',tmp_path/'cache');assert rule._window_rows(window)[0][3] is True
    assert needs_correction([{**tip}]*10)


def test_scripted_docking_after_a_valid_arrival_cannot_cancel_the_delivery_but_stays_on_record(monkeypatch,tmp_path):
    """P0-A (2026-10-11). The design review reproduced it: arrival, 0 deg, cargo kept, then a 10 N belly touch at HFE 0.8 rad (below
    HFE_MIN) latched the docking failure and turned the whole mission into a fall."""
    from loadshift_q.gate_calibration import trial_numeric
    import loadshift_q.promotion_rule as rule
    arrive=dict(arrived=True,arrival_time_s=10.,time_limit_s=24.,time_s=10.,distance=.2,speed=.1,unsafe_body_contact=False,cargo_lost=False,roll_deg=0.,pitch_deg=0.,docking_contract='goal-reach-v1')
    walk={**arrive,'arrived':False,'arrival_time_s':None,'time_s':9.98,'distance':.4,'speed':.5}
    dock={**arrive,'time_s':10.02,'unsafe_body_contact':True,'roll_deg':60.}  # 2026-10-20: a fall is a tilt past 45 deg, not a body contact
    trial=dict(docking_contract='goal-reach-v1',scenario={'level':0})
    transport,docking=task.split_transport([walk,arrive,dock])
    assert transport==[walk,arrive] and docking==[dock]
    assert task.phase_outcome(docking)['fall'] and not task.phase_outcome(transport)['fall']
    assert task.numeric_success(trial,[walk,arrive,dock]) and not trial_numeric(trial,[walk,arrive,dock])['safety_failure']
    for bad in ({'roll_deg':46.},{'cargo_lost':True}):  # the same events before the arrival still fail it
        rows=[{**walk,**bad},arrive]
        assert not task.numeric_success(trial,rows) and trial_numeric(trial,rows)['safety_failure']
    bump=[{**walk,'unsafe_body_contact':True,'body_contact':True},arrive]  # user 2026-10-20: a recovered body bump is recorded, not a fall
    assert task.numeric_success(trial,bump) and not trial_numeric(trial,bump)['safety_failure'] and task.phase_outcome(bump[:1])['body_contact']
    assert not task.numeric_success(trial,[walk,dock])  # no arrival step: everything is transport
    # Promotion: the docking fall is reported for the operator, not counted as a transport safety failure.
    (tmp_path/'sweep').mkdir();(tmp_path/'freeze.json').write_text(json.dumps({'run':str(tmp_path)}))
    monkeypatch.setattr(rule,'training_rates',lambda *a:{1:{'episodes':1200,'success_rate':.9,'safety_rate':.01}})
    post=dict(fall=False,cargo_loss=False,max_tilt_deg=2.,docking_contract='goal-reach-v1',docking_diagnostic={'post_arrival':task.phase_outcome(docking)})
    report=dict(schema=task.SCHEMA,level=0,completed_updates=1500,trials=[post,{**post,'docking_diagnostic':{}}])
    result=rule.evaluate(report,{'trials':[dict(case='agree_pass',stage=1)]*2},tmp_path/'sweep')
    assert result['passed'] and result['docking_safety_events']==[0]
    assert rule.formal_safety_failure({**post,'fall':True})  # a transport fall still blocks


def test_gate_filters_new_contract_terrain_and_layout(monkeypatch,tmp_path):
    import loadshift_q.promotion_rule as rule
    from loadshift_q.training_gate import layout_of,stage_counter
    assert layout_of(task.SCHEMA)==task.LAYOUT
    assert stage_counter(dict(schema=task.SCHEMA,completed_updates=500,level=0,counter_scope='stage'))['stage_updates']==500
    (tmp_path/'sweep').mkdir();(tmp_path/'freeze.json').write_text(json.dumps({'run':str(tmp_path)}))
    captured=[]
    def rates(execution,upto,stage,contracts,terrains,layouts):
        captured.append((contracts,terrains,layouts));return {1:{'episodes':1200,'success_rate':.9,'safety_rate':.01}}
    monkeypatch.setattr(rule,'training_rates',rates)
    report=dict(schema=task.SCHEMA,level=0,completed_updates=500,trials=[{'fall':False,'cargo_loss':False}]*2)
    calibration={'trials':[dict(case='agree_pass',stage=1)]*2}
    assert rule.evaluate(report,calibration,tmp_path/'sweep',contracts={'wrong'},terrains={'wrong'},layouts={'wrong'})['passed']
    assert captured==[({task.CONTRACT},{task.TERRAIN},{task.LAYOUT})]  # v5 rows only (v2/v3 stopped inside 0.12 m, v4 ended at the stop)
    (tmp_path/'training-window-500.json').write_text(json.dumps({'episodes':[]}))


def test_real_training_rows_exclude_delivery_v4_legacy_and_unsafe_contacts(monkeypatch,tmp_path):
    import loadshift_q.promotion_rule as rule
    from test_promotion_rule import lineage
    monkeypatch.setattr(rule,'CACHE',tmp_path/'cache')
    row=dict(level=0,training_sample_kind='full-mission',arrived=True,docked=True,speed_verified=True,cargo_lost=False,roll_deg=0.,pitch_deg=0.,
             docking_contract=task.CONTRACT,terrain_contract=task.TERRAIN,observation_layout=task.LAYOUT)
    rows=[row,{**row,'docking_contract':'delivery'},{**row,'terrain_contract':'mixed-natural-initial-v4'},
          {**row,'observation_layout':'perceptive-300-v1'},{**row,'unsafe_body_contact':True},{**row,'alpha':.7},{**row,'alpha':0.}]
    run=lineage(tmp_path,{(250,500):rows})
    rates=rule.training_rates(run,500,1,{task.CONTRACT},{task.TERRAIN},{task.LAYOUT})
    assert rates[1]=={'episodes':3,'success':2,'safety':0,'success_rate':2/3,'safety_rate':0.}  # 2026-10-21: a body contact is not a fall, nor a success
    assert len(rates['excluded_contracts'])==len(rates['excluded_terrains'])==len(rates['excluded_layouts'])==1 and rates['excluded_scaffold']==1


def test_cli_task_selection_rejects_mixing_and_remembers_saved_task(monkeypatch):
    import sys
    monkeypatch.syspath_prepend(str(ROOT/'scripts'));import delivery_workflow as wf
    saved=dict(schema='delivery300-perceptive-v1',completed_updates=1)
    with pytest.raises(ValueError,match='Cannot mix tasks'):wf.select_task(NS(task=task.TASK),saved)
    goal=dict(schema=task.SCHEMA,task=task.TASK)
    args=NS(task=None);wf.select_task(args,goal);assert args.task==task.TASK
    with pytest.raises(ValueError,match='Cannot mix tasks'):wf.select_task(NS(task='delivery'),goal)
    assert wf.select_task(NS(task=None),saved)=='delivery'
    assert wf.task_fields(NS(task=task.TASK,level=0),0,evaluation=True)['alpha']==0.


def test_cli_rejects_mixed_task_before_setup_or_run_creation(monkeypatch,tmp_path):
    import sys
    monkeypatch.syspath_prepend(str(ROOT/'scripts'));import delivery_workflow as wf
    run=tmp_path/'saved';run.mkdir();path=run/'model.pt'
    torch.save({'infos':{'schema':'delivery300-perceptive-v1'}},path)
    (run/'state.json').write_text(json.dumps({'checkpoint':str(path)}))
    monkeypatch.setattr(sys,'argv',['delivery_workflow.py','continue','--run',str(run),'--task',task.TASK])
    monkeypatch.setattr(wf,'setup',lambda *a:pytest.fail('setup must not run'))
    with pytest.raises(SystemExit) as stopped:wf._main()
    assert stopped.value.code==2 and not (run/'runtime').exists()


def test_newton_payload_writes_mass_inertia_both_contact_materials_and_com(monkeypatch):
    import warp as wp
    from isaaclab_newton.physics import NewtonManager as SimulationManager
    from loadshift_q.isaac.goal_reach import GoalReachEnv
    n=64;ids=torch.arange(n);values={};changes=[]
    friction=torch.zeros(n,1);global_mu=torch.zeros(n*5)
    model=NS(shape_material_mu=wp.from_torch(global_mu))
    monkeypatch.setattr(SimulationManager,'get_model',lambda:model)
    monkeypatch.setattr(SimulationManager,'add_model_change',lambda flag:changes.append(flag))
    cargo=NS(data=NS(root_state_w=NS(torch=torch.tensor([[0.,0.,.34,0.,0.,0.,1.,0.,0.,0.,0.,0.,0.]]*n))),
        _root_view=NS(get_attribute=lambda *a:wp.from_torch(friction[:,None])),
        set_masses_index=lambda **kw:values.update(mass=kw['masses']),
        set_inertias_index=lambda **kw:values.update(inertia=kw['inertias']),
        write_root_state_to_sim=lambda state,**kw:values.update(state=state))
    robot=NS(data=NS(root_link_pos_w=NS(torch=torch.zeros(n,3)),root_link_quat_w=NS(torch=torch.tensor([[0.,0.,0.,1.]]*n))),
             set_coms_index=lambda **kw:values.update(com=kw['coms']))
    env=NS(scene={'cargo':cargo,'robot':robot},cfg=NS(cargo_mass=8.),device='cpu',cargo_default_inertia=torch.ones(n,1,9),
        tray_shape_ids=torch.arange(n*5).reshape(n,5),payload_mass=torch.zeros(n),payload_friction=torch.zeros(n),next_impulse=torch.zeros(n),
        base_default_com=torch.zeros(n,1,3),base_body_ids=[0],base_com_offset=torch.zeros(n,3))
    GoalReachEnv._randomize_payload(env,ids)
    assert 5<=values['mass'].min()<=values['mass'].max()<=25
    torch.testing.assert_close(values['inertia'],values['mass'][:,:,None].expand(-1,-1,9)/8)
    assert .05<=friction.min()<=friction.max()<=.30 and changes
    torch.testing.assert_close(global_mu.reshape(n,5),friction.expand(n,5))
    assert values['state'][:,0].abs().max()<=.1 and values['state'][:,1].abs().max()<=.06
    assert torch.linalg.vector_norm(values['state'][:,7:9],dim=-1).max()<=.3
    assert 3<=env.next_impulse.min()<=env.next_impulse.max()<=6 and values['com'].abs().max()<=.05


def test_history_is_oldest_first_and_gait_metrics_count_completed_swings_once():
    from loadshift_q.isaac.goal_reach import GoalReachEnv
    proxy=lambda x:NS(torch=x)
    data=NS(root_link_pos_w=proxy(torch.zeros(1,3)),body_link_pos_w=proxy(torch.tensor([[[0.,0.,.2]]*4])),
        root_ang_vel_b=proxy(torch.tensor([[1.,2.,3.]])),projected_gravity_b=proxy(torch.tensor([[0.,0.,-1.]])),
        joint_pos=proxy(torch.ones(1,12)),default_joint_pos=proxy(torch.full((1,12),.3)),joint_vel=proxy(torch.zeros(1,12)))
    env=NS(scene={'robot':NS(data=data)},episode_length_buf=torch.tensor([1]),_metric_tick=torch.tensor([-1]),path_length=torch.zeros(1),
        last_xy=torch.zeros(1,2),dock_sample={'foot_contacts':torch.tensor([[True]*4])},contact_steps=torch.zeros(1,4),
        last_contacts=torch.zeros(1,4,dtype=torch.bool),low_contact_steps=torch.zeros(1),metric_steps=torch.zeros(1),foot_body_ids=[0,1,2,3],
        height_grid=None,swing_apex=torch.zeros(1,4),swing_count=torch.zeros(1,4,dtype=torch.long),swing_peaks=torch.zeros(1,4,512),
        proprio_history=torch.zeros(1,8,30),action_manager=NS(get_term=lambda _:NS(_joint_ids=list(range(12)))))
    GoalReachEnv._update_metrics(env);assert env.contact_steps.sum()==0 and not env.proprio_history[:,:7].any()
    assert env.proprio_history[0,-1,:3].tolist()==[1.,2.,3.]
    assert env.proprio_history[0,-1,6:18].tolist()==[1.]*12
    env.episode_length_buf+=1;env.dock_sample['foot_contacts'].fill_(False);GoalReachEnv._update_metrics(env)
    env.episode_length_buf+=1;env.dock_sample['foot_contacts'].fill_(True);GoalReachEnv._update_metrics(env)
    assert env.contact_steps.tolist()==[[1.,1.,1.,1.]] and env.swing_count.tolist()==[[1,1,1,1]] and env.low_contact_steps.item()==1.
    assert env.swing_peaks[0,:,0].tolist()==pytest.approx([.2]*4)
    GoalReachEnv._update_metrics(env);assert env.metric_steps.item()==3.


def test_formal_cargo_mass_is_seeded_and_spans_the_user_range():
    masses=[task.formal_cargo_mass(s) for s in range(400)]
    assert task.CARGO_MASS_RANGE==(5.,25.) and all(5<=m<=25 for m in masses)
    assert masses==[task.formal_cargo_mass(s) for s in range(400)] and len(set(masses))>300  # same mission, same load; missions differ
    assert min(masses)<8 and max(masses)>22


def test_v2_success_needs_the_supported_stop_and_the_verified_belly_hold():
    """User 2026-10-12: stop stably in the circle, lower the belly (scripted), hold 1 s. A legal belly touch is not a fall."""
    import loadshift_q.promotion_rule as rule
    V2='goal-reach-v2'
    assert task.TASK=='goal-reach-v1' and task.ARRIVAL_SPEED==.05 and task.LOWER_S==3.
    base=dict(arrival_time_s=10.,time_limit_s=24.,distance=.1,unsafe_body_contact=False,cargo_lost=False,roll_deg=0.,pitch_deg=0.,docking_contract=V2)
    walk={**base,'arrived':False,'arrival_time_s':None,'time_s':9.98,'speed':.3,'distance':.4}
    stop={**base,'arrived':True,'time_s':10.,'speed':.02}
    lower={**stop,'time_s':12.,'docking_verified':False}
    held={**stop,'time_s':14.,'docking_verified':True}
    trial=dict(docking_contract=V2,scenario={'level':0})
    assert task.numeric_success(trial,[walk,stop,lower,held])
    assert not task.numeric_success(trial,[walk,stop,lower])  # stopped but never held the belly down for 1 s
    assert not task.numeric_success(trial,[walk,stop,{**lower,'roll_deg':46.},held])  # tipped over while lowering
    assert not task.numeric_success(trial,[walk,stop,{**lower,'cargo_lost':True},held])
    assert not task.numeric_success(trial,[walk,{**stop,'speed':.06},lower,held])  # a 0.06 m/s pass is no supported stop
    v1=dict(docking_contract='goal-reach-v1',scenario={'level':0})
    assert task.numeric_success(v1,[{**r,'docking_contract':'goal-reach-v1','speed':.2 if r['arrived'] else r['speed']} for r in (walk,stop,lower)])  # v1 evidence keeps its rule
    assert rule.formal_safety_failure(dict(docking_contract=V2,fall=False,cargo_loss=False,docking_fall=True,max_tilt_deg=3.))
    assert not rule.formal_safety_failure(dict(docking_contract=V2,fall=False,cargo_loss=False,docking_fall=False,max_tilt_deg=3.))
    assert task.docking_success(dict(docking_verified=True,docking_fall=False)) and not task.docking_success(dict(docking_verified=False))


def test_v3_success_is_the_supported_stop_and_the_scripted_hold_is_a_diagnostic():
    """User 2026-10-12 22:00: the model overcomes the terrain and stops at the destination; the belly hold is hardcoded and separate."""
    import loadshift_q.promotion_rule as rule
    assert task.CONTRACT=='goal-reach-v12' and task.CONTRACTS==('goal-reach-v1','goal-reach-v2','goal-reach-v3','goal-reach-v4','goal-reach-v5','goal-reach-v6','goal-reach-v7','goal-reach-v8','goal-reach-v9','goal-reach-v10','goal-reach-v12')  # v9, v10 withdrawn
    assert task.STOP_RADIUS==task.RADIUS==.25  # v4: the model stops anywhere inside the destination circle
    base=dict(arrival_time_s=10.,time_limit_s=24.,distance=.1,unsafe_body_contact=False,cargo_lost=False,roll_deg=0.,pitch_deg=0.,docking_contract='goal-reach-v8')
    walk={**base,'arrived':False,'arrival_time_s':None,'time_s':9.98,'speed':.3,'distance':.4}
    stop={**base,'arrived':True,'time_s':10.,'speed':.02}
    tipped={**stop,'time_s':12.,'roll_deg':60.}  # the script tipped the robot after the stop
    trial=dict(docking_contract='goal-reach-v8',scenario={'level':0})
    assert task.numeric_success(trial,[walk,stop]) and task.numeric_success(trial,[walk,stop,tipped])
    assert not task.numeric_success(trial,[walk,{**stop,'speed':.06}])  # no supported stop
    assert not task.numeric_success(trial,[{**walk,'roll_deg':60.},stop])  # a fall before the stop is the model's
    assert not rule.formal_safety_failure(dict(docking_contract='goal-reach-v8',fall=False,cargo_loss=False,docking_fall=True,max_tilt_deg=3.))
    assert rule.formal_safety_failure(dict(docking_contract='goal-reach-v8',fall=True,cargo_loss=False,docking_fall=False,max_tilt_deg=3.))


def test_stop_ready_credits_only_the_unqualified_supported_stop():
    """Dense credit for the supported-stop clauses before the 0.5 s stop qualifies; none after the arrival (2026-10-12)."""
    import types
    from loadshift_q.isaac import goal_reach as env_task
    env=types.SimpleNamespace(dock=types.SimpleNamespace(stopped_s=torch.tensor([.1,0.,.3,.2]),phase=torch.tensor([1,1,2,1])),
                              reach_arrived=torch.tensor([False,False,True,True]))
    assert env_task.stop_ready(env).tolist()==[1.,0.,0.,0.]


def test_dwell_window_and_stance_guide_the_training_stop():
    """Training ends DWELL_S after the circle entry without a qualified stop; the stance term ranks a stance above a trot (2026-10-12)."""
    import types
    from loadshift_q.isaac import goal_reach as env_task
    env=types.SimpleNamespace(_command=lambda:None,cfg=types.SimpleNamespace(evaluation=False),step_dt=.02,
                              episode_length_buf=torch.tensor([400,400,400,400]),circle_time=torch.tensor([4.,5.5,float('nan'),4.]),
                              reach_arrived=torch.tensor([False,False,False,True]))
    assert task.DWELL_S==3. and env_task.dwelled(env).tolist()==[True,False,False,False]
    env.cfg.evaluation=True;assert not env_task.dwelled(env).any()
    env=types.SimpleNamespace(dock_sample={'feet_supported':torch.tensor([2,4,4,4])},horizontal_speed=torch.tensor([.13,.02,.02,.02]),
                              dock=types.SimpleNamespace(phase=torch.tensor([1,1,0,1])),reach_arrived=torch.tensor([False,False,False,True]),
                              cfg=types.SimpleNamespace(evaluation=False),stance_now=torch.full((4,),.1),completed_updates=0)
    trot,stand,outside,done=env_task.stance(env).tolist()
    assert trot==pytest.approx(.5*math.exp(-1.69),rel=1e-4) and stand==pytest.approx(math.exp(-.04),rel=1e-4) and outside==0. and done==0.


def test_training_stop_speed_average_constant():
    """The training stop uses a 0.2 s velocity average; the formal missions keep the instantaneous clause (2026-10-12, stage 3 1000)."""
    assert task.STOP_SPEED_TAU==.2 and task.DWELL_S==3.


def test_v4_stop_zone_is_the_destination_circle_and_legacy_keeps_its_zone():
    """User 2026-10-12: the model stops at the destination (0.25 m circle); the legacy 0.12 m clause applies without a stop radius."""
    from loadshift_q import docking
    view=dict(distance=.2,speed=.01,tilt=2.,feet_supported=4)
    assert not docking.STOP_CLAUSES['distance_in_brake_radius'](view)
    assert docking.STOP_CLAUSES['distance_in_brake_radius']({**view,'stop_radius':task.STOP_RADIUS})
    state=docking.BatchedDockingState(2,'cpu')
    sample=dict(distance=torch.tensor([.2,.3]),speed=torch.tensor([.01,.01]),tilt=torch.tensor([2.,2.]),feet_supported=torch.tensor([4,4]),
                stop_radius=task.STOP_RADIUS,belly_force_n=torch.zeros(2),recent_point=torch.full((2,3),float('nan')),goal=torch.zeros(2,3),
                min_hfe_abs=torch.zeros(2),min_kfe_abs=torch.zeros(2),recent=torch.zeros(2,dtype=torch.bool),point=torch.zeros(2,3),
                cargo_lost=torch.zeros(2,dtype=torch.bool),body_contact=torch.zeros(2,dtype=torch.bool),linear_speed=torch.tensor([.01,.01]),
                angular_speed=torch.zeros(2),previous_linear_speed=torch.zeros(2))
    state.update(sample,.02,torch.ones(2,dtype=torch.bool))
    assert state.phase.tolist()==[1,0]  # 0.2 m is inside the circle (brake), 0.3 m is not


def test_braking_curve_follows_the_cargo_friction():
    """Stable stop (2026-10-13): no penalty on the braking curve sqrt(2 x 0.78 x d), the excess above it, nothing beyond 2 m."""
    assert task.BRAKE_DECEL==pytest.approx(.7848)
    speed=torch.tensor([.89,1.39,3.,.5]);distance=torch.tensor([.5,.5,2.5,.0])
    out=task.brake_excess(speed,distance).tolist()
    assert out[0]==pytest.approx(0.,abs=.01) and out[1]==pytest.approx(1.39-math.sqrt(2*.7848*.5),abs=1e-4) and out[2]==0. and out[3]==pytest.approx(.5)


def test_formal_missions_record_after_a_fall_trigger():
    """Training ends at the trigger; a formal mission runs FALL_RECORD_S more so the video gate sees what followed (2026-10-13)."""
    import types
    from loadshift_q.isaac import goal_reach as env_task
    assert task.FALL_RECORD_S==5.
    env=types.SimpleNamespace(cfg=types.SimpleNamespace(evaluation=False),step_dt=.02,episode_length_buf=torch.tensor([100,100]),fall_time=torch.full((2,),float('nan')))
    hit=torch.tensor([True,False])
    assert env_task._recorded_end(env,hit,'fall_time').tolist()==[True,False]
    env.cfg.evaluation=True
    assert env_task._recorded_end(env,hit,'fall_time').tolist()==[False,False] and env.fall_time[0]==2.
    env.episode_length_buf=torch.tensor([349,349]);assert env_task._recorded_end(env,torch.tensor([False,False]),'fall_time').tolist()==[False,False]
    env.episode_length_buf=torch.tensor([350,350]);assert env_task._recorded_end(env,torch.tensor([False,False]),'fall_time').tolist()==[True,False]



# ---- goal-reach-v5 settle phase (2026-10-13) --------------------------------------------------------------------------------------------

def settle_run(ready,reach_tick=100,begin=False):
    """Drive one world through the settle phase: the supported stop is confirmed at `reach_tick`; ready[i] is the settled condition i steps later."""
    state=task.SettleState(1,'cpu',.02);events=[]
    for i,r in enumerate(ready):
        events.append(tuple(bool(e) for e in state.update(torch.tensor([True]),torch.tensor([reach_tick]),torch.tensor([r]),
                                                          torch.tensor([reach_tick+i]),torch.tensor([True]),begin=begin)))
    return state,events


def test_v6_contract_constants_and_criteria_entry():
    assert task.CONTRACT=='goal-reach-v12' and 'goal-reach-v10' in task.STOP_CONTRACTS and 'goal-reach-v5' in task.STOP_CONTRACTS
    assert (task.SETTLE_S,task.SETTLE_HOLD_S,task.SETTLED_BONUS,task.ARRIVAL_BONUS,task.SETTLE_POSE_SCALE)==(3.,.5,50.,100.,.25)
    assert (task.SETTLE_OFFSET_START,task.SETTLE_OFFSET_FLOOR,task.SETTLE_OFFSET_REF,task.SETTLE_OFFSET_STEP,task.SETTLE_WINDOW,task.SETTLE_RATE_MIN)==(.24,.12,.12,.02,20,.5)
    settle=task.CRITERIA['settle']
    assert (settle['max_s'],settle['hold_s'],settle['stance_offset_m_start'],settle['stance_offset_m_floor'],settle['stance_offset_m_step'],settle['window_updates'],
            settle['completion_rate_min'])==(task.SETTLE_S,task.SETTLE_HOLD_S,task.SETTLE_OFFSET_START,task.SETTLE_OFFSET_FLOOR,task.SETTLE_OFFSET_STEP,task.SETTLE_WINDOW,task.SETTLE_RATE_MIN)
    assert 'never gates' in settle['status'] and task.CRITERIA['gating']['goal_radius_m']==task.RADIUS==.25
    assert (task.CRITERIA['training']['stop_radius_m'],task.CRITERIA['training']['arrival_bonus'],task.CRITERIA['training']['settled_bonus'])==(task.TRAIN_STOP_RADIUS,task.STOP_BONUS_V12,task.SETTLED_BONUS)
    assert task.settle_ready(torch.tensor([True,True,False]),torch.tensor([.12,.121,.0]),task.SETTLE_OFFSET_REF).tolist()==[True,False,False]
    assert task.settle_ready(torch.tensor([True,True,True,False]),torch.tensor([.24,.241,.12,.0]),.24).tolist()==[True,False,True,False]  # the target is an argument now
    assert task.settle_pose(torch.tensor([0.,.25])).tolist()==pytest.approx([1.,math.exp(-1.)])


def test_settle_phase_settles_after_a_half_second_hold_and_times_out_after_three_seconds():
    state,events=settle_run([True]*40)
    assert [i for i,e in enumerate(events) if e[0]]==[24] and [i for i,e in enumerate(events) if e[1]]==[24]  # the stop step counts: 25 steps = 0.5 s
    assert state.settled.item() and state.over.item() and state.settled_tick.item()==state.end_tick.item()==124
    state,events=settle_run([True]*10+[False]+[True]*30)  # a break restarts the hold
    assert [i for i,e in enumerate(events) if e[0]]==[35]
    state,events=settle_run([False]*200)  # never tidy: ends 150 steps (3 s) after the stop, no bonus, no failure
    assert [i for i,e in enumerate(events) if e[1]]==[150] and not any(e[0] for e in events) and state.over.item() and not state.settled.item()
    state,events=settle_run([False]*126+[True]*30)  # the hold completing exactly at the limit still settles
    assert events[150]==(True,True) and state.settled.item()
    state,events=settle_run([False]*127+[True]*30)  # one step later the limit came first
    assert events[150]==(False,True) and not state.settled.item() and not any(e[0] for e in events)


def test_settle_state_latches_once_marks_the_phase_and_starts_the_evaluation_lowering():
    state=task.SettleState(2,'cpu',.02)
    arrived=torch.tensor([False,True]);reach=torch.tensor([-1,100]);ready=torch.tensor([True,True])
    call=lambda tick,active=True,begin=False:state.update(arrived,reach,ready,torch.tensor([tick,tick]),torch.tensor([active,active]),begin=begin)
    assert state.in_phase(arrived,torch.tensor([100,100])).tolist()==[False,True]
    for tick in range(100,124):assert not call(tick,begin=True)[1].any()
    settled,over=call(124,begin=True)
    assert settled.tolist()==over.tolist()==[False,True]
    again=call(124,active=False,begin=True)  # the same step refreshed again: no new event, nothing advanced
    assert not again[0].any() and not again[1].any() and state.hold.tolist()==[0,25]
    assert state.in_phase(arrived,torch.tensor([124,124])).tolist()==[False,True]  # the step that ends the phase is still inside it
    assert state.in_phase(arrived,torch.tensor([125,125])).tolist()==[False,False]
    assert state.started.tolist()==[False,True] and state.start_tick.tolist()==[-1,124]
    assert state.lowering_steps(torch.tensor([130,130])).tolist()==[0,6]
    state.reset(torch.tensor([1]))
    assert not (state.settled|state.over|state.started).any() and state.hold.tolist()==[0,0] and state.end_tick.tolist()==state.start_tick.tolist()==[-1,-1]
    training,_=settle_run([True]*30,begin=False);assert not training.started.any()  # training never starts the scripted lowering
    fresh=task.SettleState(1,'cpu',.02)
    fresh.update(torch.tensor([True]),torch.tensor([5]),torch.tensor([True]),torch.tensor([5]),torch.tensor([False]))
    assert fresh.hold.item()==0  # an inactive refresh does not advance the hold


def settle_reward_env(**over):
    n=4;settle=task.SettleState(n,'cpu',.02)
    # world 0: before the stop, 1: the stop step, 2: in the settle phase, 3: the step that settled it
    settle.settled=torch.tensor([False,False,False,True]);settle.over=settle.settled.clone()
    settle.settled_tick=torch.tensor([-1,-1,-1,124]);settle.end_tick=torch.tensor([-1,-1,-1,124])
    env=NS(settle=settle,reach_arrived=torch.tensor([False,True,True,True]),episode_length_buf=torch.tensor([100,100,110,124]),
        _reach_tick=torch.tensor([-1,100,100,100]),step_dt=.02,stance_now=torch.tensor([.3,0.,.12,.05]),distance=torch.zeros(n),
        termination_manager=NS(get_term=lambda name:torch.zeros(n,dtype=torch.bool)),
        cargo_relative=torch.tensor([[0.,0.,.34]]*n),cfg=NS(cargo_enabled=True,evaluation=False),settle_offset=task.SETTLE_OFFSET_REF,stop_radius=task.TRAIN_STOP_RADIUS)
    for key,value in over.items():setattr(env,key,value)
    return env


def test_v5_rewards_split_the_stop_bonus_and_pay_the_settle_pose_and_time(monkeypatch):
    monkeypatch.setattr(task,"LEARNED_DOCKING",False)  # v12 docks with the policy; this tests the v5-v10 settle and scripted path
    from loadshift_q.isaac import goal_reach as env_task
    env=settle_reward_env()
    assert env_task.arrival_reward(env).tolist()==pytest.approx([0.,70.,0.,0.])  # v7: x arrival_quality (centre, nominal stance) = 1.4
    assert env_task.settled_reward(env).tolist()==pytest.approx([0.,0.,0.,50.])  # one-off reward / dt; the weights (50) are in the config test
    assert env_task.settling(env).tolist()==[False,True,True,True]
    pose=env_task.settle_pose(env).tolist()
    assert pose[0]==0. and pose[1]==pytest.approx(1.) and pose[2]==pytest.approx(math.exp(-(.12/.25)**2)) and pose[3]==pytest.approx(math.exp(-(.05/.25)**2))
    assert env_task.time_cost(env).tolist()==[1.,1.,1.,1.]  # -1/s before the stop and through the step that ends the settle phase
    env.episode_length_buf=torch.tensor([100,100,110,125])
    assert env_task.time_cost(env).tolist()==[1.,1.,1.,0.] and env_task.settle_pose(env)[3]==0. and env_task.settled_reward(env)[3]==0.
    env=settle_reward_env(termination_manager=NS(get_term=lambda name:torch.tensor([False,False,False,True])))
    assert env_task.settled_reward(env)[3]==0.  # a fall in the settle phase pays no bonus (the failure term -200 pays instead)


def test_v5_training_terminations_follow_the_settle_phase_and_the_evaluation_waits_for_the_scripted_lowering(monkeypatch):
    monkeypatch.setattr(task,"LEARNED_DOCKING",False)  # v12 docks with the policy; this tests the v5-v10 settle and scripted path
    from loadshift_q.isaac import goal_reach as env_task
    settle=task.SettleState(4,'cpu',.02)
    settle.over=torch.tensor([False,False,True,True]);settle.settled=torch.tensor([False,False,True,False])
    env=NS(_command=lambda:None,cfg=NS(evaluation=False),settle=settle,reach_arrived=torch.tensor([False,True,True,True]),
        episode_length_buf=torch.zeros(4,dtype=torch.long),step_dt=.02,dock=NS(phase=torch.tensor([0,2,2,2])))
    assert env_task.reached(env).tolist()==[False,False,True,True]  # `arrived` ends the training episode when the settle phase ends
    assert env_task.settled_end(env).tolist()==[False,False,True,False] and env_task.settle_timeout_end(env).tolist()==[False,False,False,True]
    settle=task.SettleState(5,'cpu',.02)
    settle.started=torch.tensor([False,False,True,True,True]);settle.start_tick=torch.tensor([-1,-1,100,100,100])
    settle.over=torch.tensor([False,True,True,True,True]);settle.settled=torch.tensor([False,True,True,True,True])
    env=NS(_command=lambda:None,cfg=NS(evaluation=True),settle=settle,reach_arrived=torch.tensor([False,True,True,True,True]),
        episode_length_buf=torch.tensor([400,400,399,400,150]),step_dt=.02,dock=NS(phase=torch.tensor([0,2,2,2,4])))
    # evaluation: never at the settle phase; after the lowering started, at the verified hold (phase 4) or 3 s + 3 s (300 steps) after its start
    assert env_task.reached(env).tolist()==[False,False,False,True,True]
    assert not env_task.settled_end(env).any() and not env_task.settle_timeout_end(env).any()


def test_settle_step_judges_the_stop_clauses_and_the_stance_offset():
    from loadshift_q.isaac.goal_reach import GoalReachEnv
    n=4
    env=NS(settle=task.SettleState(n,'cpu',.02),reach_arrived=torch.ones(n,dtype=torch.bool),_reach_tick=torch.zeros(n,dtype=torch.long),
        cfg=NS(evaluation=False),stance_now=torch.tensor([.10,.13,.10,.10]),settle_stance_offset=torch.full((n,),float('nan')),settle_offset=task.SETTLE_OFFSET_REF)
    # world 0 qualifies; 1 has a mid-stride stance (0.13 m); 2 is outside the circle; 3 moves at 0.06 m/s
    judged=dict(distance=torch.tensor([.2,.2,.3,.2]),speed=torch.tensor([.01,.01,.01,.06]),tilt=torch.full((n,),2.),feet_supported=torch.full((n,),4),stop_radius=task.STOP_RADIUS)
    ends=[]
    for step in range(1,40):
        env.episode_length_buf=torch.full((n,),step)
        over=GoalReachEnv._settle_step(env,judged,torch.ones(n,dtype=torch.bool))
        if over.any():ends.append((step,over.tolist()))
    assert ends==[(25,[True,False,False,False])] and env.settle_stance_offset[0]==pytest.approx(.10) and torch.isnan(env.settle_stance_offset[1:]).all()
    # fewer than three feet on the ground is no settled stance either
    env=NS(settle=task.SettleState(1,'cpu',.02),reach_arrived=torch.ones(1,dtype=torch.bool),_reach_tick=torch.zeros(1,dtype=torch.long),
        cfg=NS(evaluation=False),stance_now=torch.tensor([.05]),settle_stance_offset=torch.full((1,),float('nan')),settle_offset=task.SETTLE_OFFSET_REF)
    judged=dict(distance=torch.tensor([.1]),speed=torch.tensor([.0]),tilt=torch.tensor([1.]),feet_supported=torch.tensor([2]),stop_radius=task.STOP_RADIUS)
    for step in range(1,60):
        env.episode_length_buf=torch.tensor([step]);assert not GoalReachEnv._settle_step(env,judged,torch.ones(1,dtype=torch.bool)).any()


def test_training_episode_runs_the_settle_phase_and_pays_the_stop_and_settled_bonuses_once_each(monkeypatch):
    monkeypatch.setattr(task,"LEARNED_DOCKING",False)  # v12 docks with the policy; this tests the v5-v10 settle and scripted path
    from loadshift_q.isaac import goal_reach as env_task
    from loadshift_q.isaac.goal_reach import GoalReachEnv
    def episode(offset):
        env=settle_reward_env(settle=task.SettleState(1,'cpu',.02),reach_arrived=torch.tensor([True]),_reach_tick=torch.tensor([100]),stance_now=torch.tensor([offset]),distance=torch.zeros(1),
            settle_stance_offset=torch.full((1,),float('nan')),cfg=NS(cargo_enabled=True,evaluation=False),
            termination_manager=NS(get_term=lambda name:torch.zeros(1,dtype=torch.bool)),cargo_relative=torch.tensor([[0.,0.,.34]]),
            _command=lambda:None,dock=NS(phase=torch.tensor([2])))
        judged=dict(distance=torch.tensor([.1]),speed=torch.tensor([.0]),tilt=torch.tensor([1.]),feet_supported=torch.tensor([4]),stop_radius=task.STOP_RADIUS)
        total=dict(arrival=0.,settled=0.,pose=0.,time=0.)
        for tick in range(100,400):
            env.episode_length_buf=torch.tensor([tick])
            GoalReachEnv._settle_step(env,judged,torch.ones(1,dtype=torch.bool))
            total['arrival']+=float(env_task.arrival_reward(env))*task.ARRIVAL_BONUS*.02;total['settled']+=float(env_task.settled_reward(env))*task.SETTLED_BONUS*.02
            total['pose']+=float(env_task.settle_pose(env))*5*.02;total['time']+=float(env_task.time_cost(env))*-1*.02
            if bool(env_task.reached(env)):return tick,env.settle.settled.item(),total
    tick,settled,total=episode(.06)  # tidy at the stop: settled 24 steps after the stop step, 100 for the stop and 50 more for the stance
    assert (tick,settled)==(124,True) and total['settled']==pytest.approx(50.)
    assert total['arrival']==pytest.approx(100.*float(task.arrival_quality(torch.tensor(0.),torch.tensor(.06))))  # v7: the stop bonus scales with the stop's quality
    assert total['pose']==pytest.approx(25*5*.02*math.exp(-(.06/.25)**2)) and total['time']==pytest.approx(-25*.02)
    tick,settled,total=episode(.30)  # stays mid-stride: ends 3 s after the stop with the stop bonus only (not a failure)
    assert (tick,settled)==(250,False) and total['arrival']==pytest.approx(100.*float(task.arrival_quality(torch.tensor(0.),torch.tensor(.30)))) and total['settled']==0.
    assert total['time']==pytest.approx(-151*.02) and total['pose']==pytest.approx(151*5*.02*math.exp(-(.30/.25)**2))


def test_settle_snapshot_fields_of_a_row():
    from loadshift_q.isaac.goal_reach import GoalReachEnv
    settle=task.SettleState(2,'cpu',.02)
    settle.settled=torch.tensor([False,True]);settle.settled_tick=torch.tensor([-1,124]);settle.over=torch.tensor([False,True]);settle.hold=torch.tensor([3,25])
    settle.started=torch.tensor([False,True]);settle.start_tick=torch.tensor([-1,125])
    settle.ref_settled=torch.tensor([False,True]);settle.ref_tick=torch.tensor([-1,112])
    env=NS(settle=settle,step_dt=.02,stance_now=torch.tensor([.31,.09]),scripted_step=torch.tensor([False,True]),_reach_tick=torch.tensor([-1,100]),
        episode_length_buf=torch.tensor([50,130]),settle_stance_offset=torch.tensor([float('nan'),.09]),settle_offset=.24,stop_radius=task.TRAIN_STOP_RADIUS)
    before,after=GoalReachEnv._settle_snapshot(env,0),GoalReachEnv._settle_snapshot(env,1)
    assert before==dict(stance_offset_m=.31,settle_hold_s=.06,settled=False,settle_over=False,scripted_action=False,settle_s=None,settle_time_s=None,
                        settle_stance_offset_m=None,docking_start_time_s=None,settle_target_m=.24,stop_radius_m=.25,settled_ref=False,settle_ref_time_s=None,settle_ref_target_m=.12)
    assert after['settled'] is True and after['scripted_action'] is True and after['settle_over'] is True
    assert after['settle_time_s']==pytest.approx(.48) and after['settle_s']==pytest.approx(.6) and after['settle_hold_s']==pytest.approx(.5)
    assert after['settle_stance_offset_m']==pytest.approx(.09) and after['docking_start_time_s']==pytest.approx(2.5)
    assert after['settled_ref'] is True and after['settle_ref_time_s']==pytest.approx(.24) and after['settle_target_m']==.24 and after['stop_radius_m']==.25  # the 0.12 m result sits beside the target's


def test_formal_mission_applies_the_scripted_lowering_only_after_the_settle_phase(monkeypatch):
    monkeypatch.setattr(task,"LEARNED_DOCKING",False)  # the v5-v10 scripted path
    """Evaluation: the policy acts through the settle phase; the scripted lowering drives only the worlds whose phase has ended (v5)."""
    from loadshift_q.isaac import goal_reach as env_task
    seen={}
    def fake_step(self,action):
        seen['action']=action.clone();return {},torch.zeros(2),torch.zeros(2),torch.zeros(2),{}
    monkeypatch.setattr(env_task.ManagerBasedRLEnv,'step',fake_step)
    settle=task.SettleState(2,'cpu',.02)
    env=NS(_command=lambda:None,geo_distance=torch.zeros(2),distance=torch.zeros(2),dock=NS(phase=torch.zeros(2,dtype=torch.long)),
        command_manager=NS(get_term=lambda n:NS(vel_command_b=torch.zeros(2,3))),_telemetry_command_valid=torch.zeros(2,dtype=torch.bool),
        cfg=NS(evaluation=True,gui_training=False,level=2),settle=settle,scripted_step=torch.zeros(2,dtype=torch.bool),completed_updates=0,
        observation_manager=NS(compute=lambda:{}),settle_offset=task.SETTLE_OFFSET_REF,_lowering_action=lambda:pytest.fail('no world has ended its settle phase'))
    env_task.GoalReachEnv.step(env,torch.ones(2,12))  # settle phase running (or not started): the policy's action goes through
    assert seen['action'].eq(1.).all() and not env.scripted_step.any()
    settle.started=torch.tensor([False,True]);env._lowering_action=lambda:torch.full((2,12),7.)
    env_task.GoalReachEnv.step(env,torch.ones(2,12))
    assert seen['action'][0].eq(1.).all() and seen['action'][1].eq(7.).all() and env.scripted_step.tolist()==[False,True]


def test_v5_phase_split_keeps_settle_falls_out_of_the_scripted_docking_and_out_of_the_success_rule():
    import loadshift_q.promotion_rule as rule
    base=dict(arrival_time_s=10.,time_limit_s=24.,distance=.1,unsafe_body_contact=False,cargo_lost=False,roll_deg=0.,pitch_deg=0.,docking_contract='goal-reach-v8',
              scripted_action=False,settled=False)
    walk={**base,'arrived':False,'arrival_time_s':None,'time_s':9.98,'speed':.3,'distance':.4}
    stop={**base,'arrived':True,'time_s':10.,'speed':.02}
    tidy=[{**stop,'time_s':10.+.02*i,'stance_offset_m':.2-.01*i} for i in range(1,4)]
    settled={**stop,'time_s':10.1,'settled':True,'settle_time_s':.1,'settle_stance_offset_m':.1,'stop_stance_offset_m':.3,
             'settle_target_m':.24,'settled_ref':True,'settle_ref_time_s':.1,'settle_ref_target_m':.12,'stop_radius_m':.25}
    lowering=[{**settled,'time_s':10.2+.02*i,'scripted_action':True} for i in range(3)]
    transport,settle,docking=task.split_phases([walk,stop,*tidy,settled,*lowering])
    assert transport==[walk,stop] and settle==[*tidy,settled] and docking==lowering
    summary=task.settle_summary([walk,stop,*tidy,settled,*lowering])
    assert summary==dict(settled=True,settle_time_s=.1,stop_stance_offset_m=.3,settle_stance_offset_m=.1,settle_rows=4,settle_fall=False,settle_cargo_loss=False,
                         settle_target_m=.24,settled_ref=True,settle_ref_time_s=.1,settle_ref_target_m=.12,stop_radius_m=.25)
    legacy=[{k:v for k,v in r.items() if k!='scripted_action'} for r in (walk,stop,*tidy)]  # goal-reach-v4 rows: no settle phase
    assert task.split_phases(legacy)[1]==[] and task.split_phases(legacy)[2]==legacy[2:]
    fell=[{**tidy[0],'unsafe_body_contact':True,'roll_deg':60.}]  # the policy fell while settling: the lowering never started
    transport,settle,docking=task.split_phases([walk,stop,*fell])
    assert docking==[] and settle==fell and task.phase_outcome(settle)['fall']
    assert task.settle_summary([walk,stop,*fell])['settle_fall'] is True and task.settle_summary([walk,stop,*fell])['settled'] is False
    trial=dict(docking_contract='goal-reach-v8',scenario={'level':0})
    assert task.numeric_success(trial,[walk,stop,*fell])  # the success rule is v4's: only a fall before the stop gates
    assert not task.numeric_success(trial,[{**walk,'roll_deg':60.},stop,*tidy])
    assert not rule.formal_safety_failure(dict(docking_contract='goal-reach-v8',fall=False,cargo_loss=False,docking_fall=False,max_tilt_deg=3.,settle_fall=True))


def test_promotion_report_lists_settle_falls_without_gating_on_them(monkeypatch,tmp_path):
    import loadshift_q.promotion_rule as rule
    (tmp_path/'sweep').mkdir();(tmp_path/'freeze.json').write_text(json.dumps({'run':str(tmp_path)}))
    monkeypatch.setattr(rule,'training_rates',lambda *a:{1:{'episodes':1200,'success_rate':.9,'safety_rate':.01}})
    ok=dict(fall=False,cargo_loss=False,max_tilt_deg=2.,docking_contract=task.CONTRACT,docking_diagnostic={'post_arrival':{},'settle':task.phase_outcome([])})
    bad={**ok,'docking_diagnostic':{'post_arrival':{},'settle':{'rows':5,'fall':True,'cargo_loss':False}}}
    result=rule.evaluate(dict(schema=task.SCHEMA,level=0,completed_updates=1500,trials=[ok,bad]),{'trials':[dict(case='agree_pass',stage=1)]*2},tmp_path/'sweep')
    assert result['passed'] and result['settle_safety_events']==[1] and result['docking_safety_events']==[]


def test_clip_hud_names_the_settle_phase(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'));import delivery_workflow as wf
    row=dict(task=task.TASK,distance=.2,remaining_time_s=10.,geodesic_distance_m=.2,alpha=0.,roll_deg=1.,pitch_deg=2.,cargo_relative=[0,0,.3],arrival_time_s=9.,dock_phase='approach')
    assert wf.settle_tag({**row,'scripted_action':False,'arrived':False})=='-'
    assert wf.settle_tag({**row,'scripted_action':False,'arrived':True,'stance_offset_m':.2})=='active 0.20m'
    assert wf.settle_tag({**row,'scripted_action':False,'arrived':True,'settled':True})=='done'
    assert wf.settle_tag({**row,'scripted_action':True,'arrived':True,'settled':False})=='timeout' and wf.settle_tag(row)=='n/a'
    assert 'settle active 0.20m' in wf.hud_lines(Path('model_2800.pt'),2,7,1.5,{**row,'scripted_action':False,'arrived':True,'stance_offset_m':.2})[3]


# ---- goal-reach-v6: training stop radius, settle curriculum, arrival bonus (2026-10-13, 3rd-stage 2800 review) ---------------------------------------

def stop_sample(n, distance, stop_radius, speed=.01):
    return dict(distance=torch.tensor(distance),speed=torch.full((n,),speed),tilt=torch.full((n,),2.),feet_supported=torch.full((n,),4),
                stop_radius=stop_radius,belly_force_n=torch.zeros(n),recent_point=torch.full((n,3),float('nan')),goal=torch.zeros(n,3),
                min_hfe_abs=torch.zeros(n),min_kfe_abs=torch.zeros(n),recent=torch.zeros(n,dtype=torch.bool),point=torch.zeros(n,3),
                cargo_lost=torch.zeros(n,dtype=torch.bool),body_contact=torch.zeros(n,dtype=torch.bool),linear_speed=torch.full((n,),speed),
                angular_speed=torch.zeros(n),previous_linear_speed=torch.zeros(n))


def test_v7_training_stop_radius_is_the_circle_again():
    from loadshift_q import docking
    assert task.TRAIN_STOP_RADIUS==task.STOP_RADIUS==task.RADIUS==.25==task.CRITERIA['gating']['goal_radius_m']  # v7 withdraws v6's 0.15 m (it broke the dwell timer)
    assert task.stop_radius(False)==.25 and task.stop_radius(True)==.25
    # the docking state machine takes the radius from the judged sample (v6 tested 0.15 m here; v7 judges both modes inside the circle)
    for radius,expected in ((.15,[1,0,0]),(task.stop_radius(False),[1,1,0]),(task.stop_radius(True),[1,1,0])):
        state=docking.BatchedDockingState(3,'cpu')
        state.update(stop_sample(3,[.10,.20,.30],radius),.02,torch.ones(3,dtype=torch.bool))
        assert state.phase.tolist()==expected
    # ... and the supported stop (stop_ready, stance, arrival, settle start) needs the 0.5 s hold inside that radius
    for radius,expected in ((.15,[2,0]),(task.stop_radius(False),[2,2]),(task.stop_radius(True),[2,2])):
        state=docking.BatchedDockingState(2,'cpu')
        for _ in range(26):state.update(stop_sample(2,[.10,.20],radius),.02,torch.ones(2,dtype=torch.bool))
        assert state.phase.tolist()==expected


def test_v6_env_builds_the_judged_sample_with_the_radius_and_speed_of_its_mode():
    from loadshift_q.docking import stop_trigger
    from loadshift_q.isaac.goal_reach import GoalReachEnv
    sample=dict(distance=torch.tensor([.10,.20,.30]),speed=torch.full((3,),.01),tilt=torch.full((3,),2.),feet_supported=torch.full((3,),4))
    average=torch.tensor([[.07,0.],[.01,0.],[.01,0.]])  # the 0.2 s average velocity of the training worlds; world 0 is still moving on average
    training=NS(dock_sample=sample,stop_radius=task.stop_radius(False),cfg=NS(evaluation=False),velocity_avg=average,stance_now=torch.zeros(3),completed_updates=0)
    formal=NS(dock_sample=sample,stop_radius=task.stop_radius(True),cfg=NS(evaluation=True),velocity_avg=average)
    judged=GoalReachEnv._judged_sample(training)
    assert judged['stop_radius']==.25 and judged['speed'].tolist()==pytest.approx([.07,.01,.01]) and stop_trigger(judged).tolist()==[False,True,False]
    average[0,0]=.01
    assert stop_trigger(GoalReachEnv._judged_sample(training)).tolist()==[True,True,False]  # inside 0.25 m and slow on average (v7)
    judged=GoalReachEnv._judged_sample(formal)
    assert judged['stop_radius']==.25 and judged['speed'].tolist()==pytest.approx([.01,.01,.01]) and stop_trigger(judged).tolist()==[True,True,False]  # instantaneous speed, the circle


def test_settle_curriculum_starts_at_024_waits_a_full_window_and_lowers_by_002_at_half_completion():
    c=task.SettleCurriculum()
    assert c.offset==.24 and c.rate is None and c.state()=={'offset':.24,'window':[]}
    for _ in range(19):assert not c.record(100,0)  # a full window is needed even at a perfect rate
    assert c.offset==.24 and c.rate==1.
    assert c.record(100,0) and c.offset==.22 and c.window==[]  # the 20th update decides
    for _ in range(19):assert not c.record(100,0)  # after a step the window is filled again before the next decision
    assert c.offset==.22 and c.record(100,0) and c.offset==.20
    below=task.SettleCurriculum()
    for _ in range(25):assert not below.record(49,51)  # 0.49 < 0.5: no step, the window slides
    assert below.offset==.24 and len(below.window)==20 and below.rate==pytest.approx(.49)
    exact=task.SettleCurriculum()
    for _ in range(19):exact.record(1,1)
    assert exact.record(1,1) and exact.offset==.22  # exactly 0.5 lowers it


def test_settle_curriculum_rate_is_pooled_over_episodes_and_slides_over_the_latest_20_updates():
    c=task.SettleCurriculum()
    for _ in range(20):assert not c.record(1,9)  # rate 0.1
    assert c.rate==pytest.approx(.1) and c.offset==.24
    updates=0
    while c.offset==.24:  # fresh updates of 10 settled displace the old ones one by one; the pooled rate crosses 0.5 once enough of them are in
        c.record(10,0);updates+=1;assert updates<=20
    # window of 20: k updates of (10,0) and 20-k of (1,9): pooled settled = 10k + (20-k) = 9k + 20; total = 200 -> k=11 gives 119/200 (0.595) but k=9 gives 101/200 (0.505)
    assert updates==9 and c.offset==.22 and c.window==[]
    silent=task.SettleCurriculum()
    for _ in range(40):assert not silent.record(0,0)  # no settle phase ended in the window: no decision (no division by zero)
    assert silent.rate is None and silent.offset==.24


def test_settle_curriculum_floor_is_012_and_it_never_rises():
    c=task.SettleCurriculum()
    for _ in range(200):c.record(10,0)
    assert c.offset==.12 and c.window and len(c.window)==20  # 0.24 -> 0.12 in six steps, then the floor holds
    seen=[]
    for _ in range(40):seen.append(c.record(10,0))
    assert not any(seen) and c.offset==.12
    for _ in range(100):c.record(0,10)  # a collapsed completion rate does not raise the target either
    assert c.offset==.12 and c.rate==0.
    lowered=task.SettleCurriculum()
    steps=[]
    for _ in range(140):
        before=lowered.offset
        if lowered.record(10,0):steps.append((before,lowered.offset))
    assert steps==[(.24,.22),(.22,.20),(.20,.18),(.18,.16),(.16,.14),(.14,.12)]


def test_settle_curriculum_is_saved_in_the_checkpoint_infos_and_restored_by_continue_correct_and_resume():
    c=task.SettleCurriculum()
    for _ in range(20):c.record(8,2)
    for _ in range(7):c.record(3,7)
    infos={'settle_curriculum':c.state(),'completed_updates':2877}
    saved=json.loads(json.dumps(infos))  # a checkpoint stores plain values
    again=task.SettleCurriculum.from_infos(saved)
    assert again.offset==.22 and again.window==c.window and len(again.window)==7 and again.rate==c.rate
    for _ in range(12):assert not again.record(3,7)  # 19 updates since the step
    assert again.record(10,0) is False and again.offset==.22  # the 20th is judged on the pooled window: (19 x 3 + 10) / 200 = 0.335 < 0.5
    assert len(again.window)==20 and again.rate==pytest.approx(67/200)
    assert task.SettleCurriculum.from_infos(None).offset==task.SettleCurriculum.from_infos({}).offset==.24  # no saved value: the v5/official start begins at 0.24
    assert task.SettleCurriculum.from_infos({'settle_curriculum':{'offset':.14,'window':[[1,1]]*30}}).window==[(1,1)]*20  # a longer saved window is cut to 20
    with pytest.raises(ValueError):task.SettleCurriculum(.30)
    with pytest.raises(ValueError):task.SettleCurriculum(.10)


def test_formal_missions_are_judged_on_the_checkpoint_curriculum_value_and_older_checkpoints_on_0_12():
    assert task.curriculum_offset({'settle_curriculum':{'offset':.18,'window':[]}})==.18
    assert task.curriculum_offset({'settle_curriculum':{'offset':.24,'window':[[3,4]]}})==.24
    assert task.curriculum_offset({})==task.curriculum_offset(None)==task.curriculum_offset({'schema':task.SCHEMA,'completed_updates':2800})==task.SETTLE_OFFSET_REF==.12


def test_settle_step_uses_the_curriculum_target_and_tracks_the_012_reference_beside_it():
    from loadshift_q.isaac.goal_reach import GoalReachEnv
    n=3
    def run(target,offsets,steps=40):
        env=NS(settle=task.SettleState(n,'cpu',.02),reach_arrived=torch.ones(n,dtype=torch.bool),_reach_tick=torch.zeros(n,dtype=torch.long),
               cfg=NS(evaluation=False),stance_now=torch.tensor(offsets),settle_stance_offset=torch.full((n,),float('nan')),settle_offset=target)
        judged=dict(distance=torch.full((n,),.1),speed=torch.zeros(n),tilt=torch.full((n,),1.),feet_supported=torch.full((n,),4),stop_radius=task.TRAIN_STOP_RADIUS)
        for step in range(1,steps):
            env.episode_length_buf=torch.full((n,),step);GoalReachEnv._settle_step(env,judged,torch.ones(n,dtype=torch.bool))
        return env.settle
    state=run(.24,[.20,.10,.30])  # target 0.24: worlds 0 and 1 settle after the 0.5 s hold, world 2 (0.30 m) never does
    assert state.settled.tolist()==[True,True,False] and state.settled_tick.tolist()==[25,25,-1] and state.over.tolist()==[True,True,False]
    assert state.ref_settled.tolist()==[False,True,False] and state.ref_tick.tolist()==[-1,25,-1]  # world 1 (0.10 m) also holds the 0.12 m reference; world 0 (0.20 m) settled on the looser target only
    state=run(.12,[.20,.10,.30])  # the same worlds at the floor: only world 1 settles, and the reference agrees with the target
    assert state.settled.tolist()==[False,True,False] and state.ref_settled.tolist()==[False,True,False]
    state=run(.24,[.10,.20,.30],steps=26)
    assert state.settled.tolist()==[True,True,False] and state.ref_settled.tolist()==[True,False,False] and state.ref_tick.tolist()==[25,-1,-1]
    assert state.ref_hold.tolist()==[25,0,0]
    state.reset(torch.tensor([0]))
    assert state.ref_settled.tolist()==[False,False,False] and state.ref_tick.tolist()==[-1,-1,-1] and state.ref_hold.tolist()==[0,0,0]


def test_reference_hold_can_complete_while_the_target_was_looser_and_never_ends_the_phase_itself():
    state=task.SettleState(1,'cpu',.02);arrived=torch.tensor([True]);reach=torch.tensor([100])
    ends=[]
    for i in range(60):
        ready=torch.tensor([i>=10]);ref=torch.tensor([False] if i<20 else [True])  # the loose target holds from step 10, the 0.12 m reference from step 20
        settled,over=state.update(arrived,reach,ready,torch.tensor([100+i]),torch.tensor([True]),ready_ref=ref)
        if over.any():ends.append(i)
    assert ends==[34] and state.settled.item() and not state.ref_settled.item()  # the phase ended at the target's hold (10+24); the reference had 15 steps only
    state=task.SettleState(1,'cpu',.02)
    for i in range(60):state.update(arrived,reach,torch.tensor([False]),torch.tensor([100+i]),torch.tensor([True]),ready_ref=torch.tensor([i>=5]))
    assert state.ref_settled.item() and state.ref_tick.item()==129 and not state.settled.item() and not state.over.item()  # the reference alone does not end the 3 s phase before 150 steps


def test_episode_env_counts_settle_outcomes_for_the_curriculum(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'));import delivery_workflow as wf
    env=wf.EpisodeEnv.__new__(wf.EpisodeEnv);env.settle_counts=[0,0]
    rows=[dict(settle_over=True,settled=True),dict(settle_over=True,settled=True),dict(settle_over=True,settled=False),  # two settled, one timed out
          dict(settle_over=False,settled=False),dict(settle_over=False,settled=False,unsafe_body_contact=True),{}]  # no settle phase end, a fall during it, a non-goal row
    for row in rows:env.count_settle(row)
    assert env.drain_settle_counts()==(2,1) and env.settle_counts==[0,0] and env.drain_settle_counts()==(0,0)


def test_trainer_feeds_each_completed_update_to_the_curriculum_and_pushes_the_new_target(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'));import delivery_workflow as wf
    written=[];counts=iter([(8,2)]*40)
    env=NS(drain_settle_counts=lambda:next(counts),env=NS(settle_offset=.24))
    trainer=NS(settle_curriculum=task.SettleCurriculum(),env=env,args=NS(settle_offset=.24),runner=NS(logger=NS(writer=NS(add_scalar=lambda *a:written.append(a)))))
    for completed in range(1,20):wf.Trainer.advance_settle_curriculum(trainer,completed)
    assert trainer.args.settle_offset==.24 and env.env.settle_offset==.24 and written[-1]==('Curriculum/settle_rate',.8,19)
    wf.Trainer.advance_settle_curriculum(trainer,20)  # the 20th update at 0.8 completion lowers the target everywhere it is read
    assert trainer.settle_curriculum.offset==.22 and trainer.args.settle_offset==.22 and env.env.settle_offset==.22
    assert written[-1]==('Curriculum/settle_rate',.8,20)  # logged before the window restarts
    wf.Trainer.advance_settle_curriculum(trainer,21)
    assert trainer.settle_curriculum.window==[(8,2)] and trainer.args.settle_offset==.22
    quiet=NS(settle_curriculum=task.SettleCurriculum(),env=NS(drain_settle_counts=lambda:(0,0),env=NS(settle_offset=.24)),args=NS(settle_offset=.24),
             runner=NS(logger=NS(writer=None)))  # no writer (disabled logging) and an update without a settle phase end
    wf.Trainer.advance_settle_curriculum(quiet,1);assert quiet.args.settle_offset==.24


def test_trainer_infos_carry_the_curriculum_for_a_goal_task_and_the_cfg_follows_args(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'));import delivery_workflow as wf
    from loadshift_q.training_gate import Schedule
    args=NS(task=task.TASK,level=2,seed=7,cargo_mass=8.,distance=5.,recovery_attempts=0,episode_start=0,start_completed=2850,smoke_updates=0,learning_rate=.0001,
            mode='correct',checkpoint=None,gui=False,schedule=Schedule(),migration=None,stage_entry=None,rollback=None,source_run=None,session_id='x',settle_offset=.24)
    trainer=wf.Trainer(args,tmp_path/'run',tmp_path/'source.pt');trainer.env=NS(episode=10,cfg=None)
    for _ in range(20):trainer.settle_curriculum.record(5,5)
    infos=trainer.infos(2870)
    assert infos['settle_curriculum']=={'offset':.22,'window':[]} and infos['docking_contract']==task.CONTRACT
    assert trainer.durable_fields()['settle_offset']==.22
    assert task.SettleCurriculum.from_infos(json.loads(json.dumps(infos))).offset==.22
    legacy=NS(**{**vars(args),'task':'delivery'});other=wf.Trainer(legacy,tmp_path/'other',tmp_path/'source.pt');other.env=NS(episode=1,cfg=None)
    assert 'settle_curriculum' not in other.infos(10) and 'settle_offset' not in other.durable_fields()  # delivery runs keep their records unchanged


def test_goal_profile_overrides_the_learning_rate_and_the_legacy_profile_keeps_it(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'));import delivery_workflow as wf
    goal=wf.task_profile(NS(task=task.TASK));legacy=wf.task_profile(NS(task='delivery'))
    assert task.LEARNING_RATE==1e-4 and goal['profile']['learning_rate']==task.LEARNING_RATE and goal['profile']['num_envs']==task.NUM_ENVS
    assert legacy['profile']['learning_rate']==.0001
    # the drift check applies the same override: an unchanged profile on disk is not reported as drift (5400 evidence did)
    assert 'profile_sha256' not in wf.provenance_drift(NS(task=task.TASK))


def test_goal_cfg_defaults_to_the_reference_and_formal_policy_arrival_bonus_is_100(monkeypatch):
    monkeypatch.setattr(task,"APPROACH_SKILL",False)  # the docking-skill reward table (TRAIN_SKILL may be approach)
    from loadshift_q.isaac.goal_reach import GoalReachCfg
    cfg=GoalReachCfg()
    assert cfg.settle_offset==task.SETTLE_OFFSET_REF==.12  # an env nobody configured judges as v5 did (a formal mission of an older checkpoint)
    assert cfg.rewards.arrival.weight==20. and cfg.rewards.docked.weight==300. and cfg.rewards.undelivered.weight==-50. and cfg.rewards.docking.weight==50. and getattr(cfg.rewards,'settled',None) is None
    assert cfg.rewards.time.weight==-1. and cfg.rewards.failure.weight==-200. and cfg.rewards.braking.weight==-15. and cfg.rewards.stance.weight==5.  # untouched by v6


def test_v6_gate_counts_only_v6_training_rows_and_formal_safety_follows_the_v4_rule(tmp_path,monkeypatch):
    import loadshift_q.promotion_rule as rule
    monkeypatch.setattr(rule,'CACHE',tmp_path/'cache')
    base=dict(training_sample_kind='full-mission',arrived=True,docked=True,speed_verified=True,terrain_contract='mixed-natural-obstacles-v5',observation_layout='goal-reach-701-v1',level=2,roll_deg=0.,pitch_deg=0.)
    rows=[{**base,'docking_contract':c,'policy_completed_updates':n} for n,c in enumerate(['goal-reach-v6']*30+[task.CONTRACT]*70)]
    run=tmp_path/'run';(run/'training-windows').mkdir(parents=True);(run/'training-windows'/'episodes-0-100.json').write_text(json.dumps(rows));(run/'manifest.json').write_text('{}')
    rates=rule.training_rates(run,100,3,{task.CONTRACT},{'mixed-natural-obstacles-v5'},{'goal-reach-701-v1'})
    assert rates[3]['episodes']==70 and rates['excluded_contracts']=={'goal-reach-v6':30}  # v6 rows (0.15 m training stop) are not the v7 stop
    seen={}
    monkeypatch.setattr(rule,'training_rates',lambda execution,upto,stage,contracts,terrains,layouts:seen.update(contracts=contracts,terrains=terrains,layouts=layouts) or {3:{'episodes':1200,'success_rate':.9,'safety_rate':.01}})
    (tmp_path/'sweep').mkdir();(tmp_path/'freeze.json').write_text(json.dumps({'run':str(run)}))
    ok=dict(fall=False,cargo_loss=False,max_tilt_deg=2.,docking_contract=task.CONTRACT,docking_diagnostic={'post_arrival':{},'settle':task.phase_outcome([])})
    result=rule.evaluate(dict(schema=task.SCHEMA,level=2,completed_updates=3000,trials=[ok]),{'trials':[dict(case='agree_pass',stage=3)]},tmp_path/'sweep')
    assert seen['contracts']=={task.CONTRACT} and result['passed']
    assert not rule.formal_safety_failure(dict(docking_contract='goal-reach-v6',fall=False,cargo_loss=False,max_tilt_deg=3.,docking_fall=True))  # a scripted-lowering fall is not the model's
    assert rule.formal_safety_failure(dict(docking_contract='goal-reach-v6',fall=True,cargo_loss=False,max_tilt_deg=3.))
    assert rule._window_rows(run/'training-windows'/'episodes-0-100.json')[40][2] is True  # a v6 training arrival counts as success like the earlier goal rows


# ---- goal-reach-v7: graded stop bonus (2026-10-13, 3rd-stage 2960, conductor) ------------------------------------------------------------------
def test_v7_arrival_quality_rewards_centring_and_stance():
    q=lambda d,s:float(task.arrival_quality(torch.tensor(d),torch.tensor(s)))
    assert 'goal-reach-v7' in task.CONTRACTS and 'goal-reach-v7' in task.STOP_CONTRACTS
    assert q(0.,0.)==pytest.approx(1.4) and q(10.,10.)==pytest.approx(.6)
    assert q(.25,.28)==pytest.approx(.6+.4*(math.exp(-(.25/.2)**2)+math.exp(-(.28/.2)**2)))
    assert q(.15,.28)>q(.25,.28) and q(.25,.18)>q(.25,.28)  # inward and a tidier stance both pay
    assert 100*(q(.15,.27)-q(.25,.27))>8  # a 0.10 m deeper stop is worth more than the stop rewards of 0.5 s at the edge
    assert q(.1,float('nan'))==pytest.approx(.6+.4*math.exp(-(.1/.2)**2))  # no stance measure: no stance credit
    t7=task.CRITERIA['training']
    assert (t7['stop_radius_m'],t7['arrival_quality']['base'],t7['arrival_quality']['gain'],t7['arrival_quality']['scale_m'])==(task.TRAIN_STOP_RADIUS,task.ARRIVAL_QUALITY_BASE,task.ARRIVAL_QUALITY_GAIN,task.ARRIVAL_QUALITY_SCALE)


# ---- goal-reach-v8: no reward gap between 0.25 and 0.5 m (2026-10-13, 3rd-stage 3000, conductor) -----------------------------------------------
def test_v8_near_goal_and_stall_close_the_gap_around_the_circle():
    near=lambda d:float(task.near_goal(torch.tensor(d)));stall=lambda v,d:float(task.stall(torch.tensor(v),torch.tensor(d)))
    assert near(0.)==pytest.approx(1.) and near(.3)==pytest.approx(1-math.tanh(1.)) and near(1.6)==0.
    assert near(.1)>near(.2)>near(.3)>near(.5)>0.
    # standing still at 0.3 m used to cost only the time (v7); now it nets about -1.3/s against +0.7/s still at 0.1 m before the stop bonus
    still=lambda d:3*near(d)-stall(0.,d)-1.
    assert still(.3)<-1. and still(.1)>.5 and stall(.2,.3)==0.
    from loadshift_q.isaac.goal_reach import GoalReachCfg
    cfg=GoalReachCfg();assert cfg.rewards.near_goal.weight==3. and cfg.rewards.stall.weight==-1.
    t8=task.CRITERIA["training"];assert (t8["near_goal"]["weight"],t8["near_goal"]["scale_m"],t8["stall"]["scale_m"])==(3.,task.NEAR_SCALE,task.STALL_SCALE)


# ---- goal-reach-v9: the nominal joint pose near the goal (2026-10-13, 3rd-stage 3243, conductor) -----------------------------------------------
def test_v9_stand_pose_is_gated_to_slow_near_goal_and_the_settle_phase():
    from loadshift_q.isaac import goal_reach as env_task
    n=5;default=torch.zeros(n,12);q=torch.full((n,12),.1)
    data=NS(joint_pos=NS(torch=q),default_joint_pos=NS(torch=default))
    settle=task.SettleState(n,"cpu",.02)
    env=NS(scene={"robot":NS(data=data)},action_manager=NS(get_term=lambda name:NS(_joint_ids=list(range(12)))),settle=settle,
        reach_arrived=torch.tensor([False,False,False,True,True]),episode_length_buf=torch.tensor([10,10,10,110,500]),_reach_tick=torch.tensor([-1,-1,-1,100,100]),
        distance=torch.tensor([.3,.3,.8,.1,.1]),horizontal_speed=torch.tensor([.1,.5,.1,0.,0.]),step_dt=.02)
    settle.over=torch.tensor([False,False,False,False,True]);settle.end_tick=torch.tensor([-1,-1,-1,-1,300])
    # slow near the goal pays; fast near the goal, slow far away and after the settle phase do not; in the settle phase it pays
    assert env_task.stand_pose(env).tolist()==pytest.approx([1.2,0.,0.,1.2,0.])
    from loadshift_q.isaac.goal_reach import GoalReachCfg
    assert getattr(GoalReachCfg().rewards,'stand_pose',None) is None  # withdrawn at 3445; the function stays for v9 rows


# ---- goal-reach-v10: the training stop needs the nominal stance (2026-10-14, 3rd-stage 3445, conductor) -----------------------------------------
def test_v10_stop_stance_target_schedule_and_the_judged_sample():
    assert task.stop_stance_target(0)==task.stop_stance_target(3445)==.30 and task.stop_stance_target(3494)==.30
    assert task.stop_stance_target(3495)==pytest.approx(.28) and task.stop_stance_target(3895)==pytest.approx(.12) and task.stop_stance_target(9999)==.12
    assert task.DWELL_S==3.  # v10 withdrawn
    from loadshift_q.docking import stop_trigger
    from loadshift_q.isaac.goal_reach import GoalReachEnv
    sample=dict(distance=torch.tensor([.10,.10]),speed=torch.full((2,),.01),tilt=torch.full((2,),2.),feet_supported=torch.full((2,),4))
    env=NS(dock_sample=sample,stop_radius=.25,cfg=NS(evaluation=False),velocity_avg=torch.full((2,2),.005),stance_now=torch.tensor([.20,.35]),completed_updates=3445)
    assert stop_trigger(GoalReachEnv._judged_sample(env)).tolist()==[True,True]  # v10 withdrawn: the stance no longer gates the training stop
    env.cfg=NS(evaluation=True)
    assert stop_trigger(GoalReachEnv._judged_sample(env)).tolist()==[True,True]  # formal missions keep the v4 rule


def test_lineage_windows_drop_the_policies_a_rollback_discarded(tmp_path):
    """2026-10-14: correct --checkpoint keeps the completed count, so the discarded policies sit below the newer start (3600 review)."""
    import loadshift_q.promotion_rule as rule
    old,mid,new=tmp_path/"22",tmp_path/"25",tmp_path/"26"
    for run,meta,window in ((old,{"level":2,"start_completed":3035},"episodes-3035-3243"),(mid,{"level":2,"start_completed":3445,"source_run":str(old)},"episodes-3445-3566"),
                            (new,{"level":2,"start_completed":3566,"source_run":str(mid),"rollback":{"restored_policy_count":3242,"actual_count":3566}},"episodes-3566-3600")):
        (run/"training-windows").mkdir(parents=True);(run/"manifest.json").write_text(json.dumps(meta));(run/"training-windows"/f"{window}.json").write_text("[]")
    windows={w.stem:sup for w,_,sup in rule.lineage_windows(new,3600,tail=600)}
    assert windows["episodes-3566-3600"] is None and windows["episodes-3445-3566"]=={"below":3566,"discarded":[(3242,3566)]}
    row=lambda c:[None]*8+[c]
    rows,exact=rule.tail_rows([row(3240),row(3300),row(3570)],1.,windows["episodes-3445-3566"],3600,tail=600)
    assert exact and [r[8] for r in rows]==[3240]  # 3300 was trained by a discarded policy; 3570 belongs to the newer run


def test_a_correct_from_the_newest_policy_keeps_its_own_lineage_in_the_statistics(tmp_path):
    """2026-10-29 (4000 review): the 3947 correct recorded the 3601 rollback's lost updates as a new rollback (1978, 3947) and dropped 3601..3946."""
    import loadshift_q.promotion_rule as rule
    real={"kind":"correct-rollback","actual_count":3601,"restored_policy_count":1632,"lost_policy_updates":1969,"checkpoint":"stage_7/model_2200/model_2200.pt"}
    recorded={"kind":"correct-rollback","actual_count":3947,"restored_policy_count":1978,"lost_policy_updates":1969,"checkpoint":"106/interrupt_3947.pt"}
    branch,r104,r106,r107,r108=(tmp_path/n for n in ("97","104","106","107","108"))
    for run,meta,window in ((branch,{"level":6,"start_completed":3493},"episodes-3493-3600"),(r104,{"level":6,"start_completed":3601,"source_run":str(branch),"rollback":real},"episodes-3601-3800"),
                            (r106,{"level":6,"start_completed":3910,"source_run":str(r104),"rollback":real},"episodes-3910-3947"),
                            (r108,{"level":6,"start_completed":3947,"source_run":str(r107),"rollback":recorded},"episodes-3947-4000")):
        (run/"training-windows").mkdir(parents=True);(run/"manifest.json").write_text(json.dumps(meta));(run/"training-windows"/f"{window}.json").write_text("[]")
    r107.mkdir();(r107/"run-link.json").write_text(json.dumps({"level":6,"source_run":str(r106)}))  # startup failed: no manifest, no windows
    windows={w.stem:sup for w,_,sup in rule.lineage_windows(r108,4000,tail=600)}
    row=lambda c:[None]*8+[c]
    kept=lambda name,counts:[r[8] for r in rule.tail_rows([row(c) for c in counts],1.,windows[name],4000,tail=600)[0]]
    assert kept("episodes-3601-3800",[3750,3799])==[3750,3799] and kept("episodes-3910-3947",[3920])==[3920]
    assert kept("episodes-3493-3600",[3550])==[]  # the branch the real rollback discarded


@pytest.mark.parametrize("width",[701,704])
def test_near_goal_upgrade_keeps_actions_values_and_puts_the_critic_columns_before_the_privileged_inputs(width):
    """2026-10-14: a 701-input (704-v2: 704-input) goal-reach checkpoint widened to 706 acts and values identically for any added inputs."""
    torch.manual_seed(7);added=706-width
    mlp=lambda w,out:torch.nn.Sequential(torch.nn.Linear(w,64),torch.nn.ELU(),torch.nn.Linear(64,out))
    actor,critic=mlp(width,12),mlp(width+17,1)
    a={"mlp."+k:v for k,v in actor.state_dict().items()};a["distribution.std_param"]=torch.ones(12);c={"mlp."+k:v for k,v in critic.state_dict().items()}
    params=list(a.values())+list(c.values());state={i:{"step":torch.tensor(5.),"exp_avg":torch.randn_like(p),"exp_avg_sq":torch.rand_like(p)} for i,p in enumerate(params)}
    saved={"actor_state_dict":a,"critic_state_dict":c,"optimizer_state_dict":{"state":state,"param_groups":[{"params":list(range(len(params)))}]},"iter":3800,"infos":{"schema":task.SCHEMA}}
    new=task.expand_near_goal(saved)
    actor2,critic2=mlp(706,12),mlp(723,1)
    actor2.load_state_dict({k.removeprefix("mlp."):v for k,v in new["actor_state_dict"].items() if k.startswith("mlp.")});critic2.load_state_dict({k.removeprefix("mlp."):v for k,v in new["critic_state_dict"].items()})
    obs,priv,near=torch.randn(50,width),torch.randn(50,17),torch.randn(50,added)*5
    with torch.no_grad():
        torch.testing.assert_close(actor2(torch.cat((obs,near),1)),actor(obs))
        torch.testing.assert_close(critic2(torch.cat((obs,near,priv),1)),critic(torch.cat((obs,priv),1)))  # policy group (706) then privileged (17)
    w=new["critic_state_dict"]["mlp.0.weight"];assert torch.count_nonzero(w[:,width:706])==0 and torch.equal(w[:,706:],c["mlp.0.weight"][:,width:])
    i=len(a);m=new["optimizer_state_dict"]["state"][i]["exp_avg_sq"];assert m.shape==(64,723) and torch.allclose(m[:,width],state[i]["exp_avg_sq"].mean(1))
    assert new["infos"]["observation_layout"]==task.LAYOUT_706=="goal-reach-706-v3" and saved["actor_state_dict"]["mlp.0.weight"].shape==(64,width)
    assert new["infos"]["near_goal_upgrade"]=={"from":"goal-reach-701-v1" if width==701 else "goal-reach-704-v2","to":"goal-reach-706-v3","added":added}


# ---- goal-reach-v12: the model docks itself (user 2026-10-14) -------------------------------------------------------------------------------------
def test_v12_learned_docking_terminations_rewards_and_success_rule():
    from loadshift_q.isaac import goal_reach as env_task
    assert task.LEARNED_DOCKING and task.CONTRACT=="goal-reach-v12" and (task.DOCK_TIME_S,task.DOCK_BONUS,task.DOCK_PROGRESS_WEIGHT,task.STOP_BONUS_V12,task.UNDELIVERED_PENALTY)==(6.,300.,50.,20.,50.)
    dock=NS(phase=torch.tensor([1,2,4,4,3]),failed=torch.tensor([False,False,False,True,False]))
    env=NS(_command=lambda:None,dock=dock,reach_arrived=torch.tensor([False,True,True,True,True]),reach_time=torch.tensor([float("nan"),2.,2.,2.,2.]),
           episode_length_buf=torch.tensor([300,300,300,300,450]),step_dt=.02,_telemetry_previous_phase=torch.tensor([1,2,3,4,3]),cfg=NS(evaluation=False))
    assert env_task.reached(env).tolist()==[False,False,True,False,False]  # only the verified hold, never a failed one
    assert env_task.dock_timeout(env).tolist()==[False,False,False,False,True]  # 9 s - 2 s >= 6 s and still not held
    assert env_task.docked_reward(env).tolist()==pytest.approx([0.,0.,50.,0.,0.])  # one-off at the hold, / dt
    env.cfg=NS(evaluation=True);assert env_task.reached(env).tolist()==[False,False,True,False,False]  # formal missions end the same way
    base=dict(arrival_time_s=10.,time_limit_s=24.,distance=.1,speed=0.,arrived=True,unsafe_body_contact=False,cargo_lost=False,roll_deg=0.,pitch_deg=0.)
    assert task.numeric_success({**base,"docking_contract":"goal-reach-v8"})  # v3-v8: the stop alone
    assert not task.numeric_success({**base,"docking_contract":"goal-reach-v12"})  # v12: the verified belly hold is part of the delivery


def test_v12b_reward_order_delivery_first_then_stop_then_no_stop():
    """3992: delivered (+20 + 300) > stopped only (+20 - 50) > never stopped in the circle (-50) > fall (-200), per episode before shaping."""
    stop,dock,miss,fall=task.STOP_BONUS_V12,task.DOCK_BONUS,-task.UNDELIVERED_PENALTY,-200.
    assert stop+dock>stop+miss>miss>fall
    from loadshift_q.isaac import goal_reach as env_task
    env=NS(_command=lambda:None,cfg=NS(evaluation=False,cargo_enabled=True),step_dt=.02,episode_length_buf=torch.tensor([400,400,400]),circle_time=torch.tensor([4.,float("nan"),float("nan")]),
           reach_arrived=torch.tensor([False,True,False]),reach_time=torch.tensor([float("nan"),1.,float("nan")]),dock=NS(phase=torch.tensor([1,2,0]),failed=torch.zeros(3,dtype=torch.bool)),
           distance=torch.zeros(3),termination_manager=NS(get_term=lambda name:torch.zeros(3,dtype=torch.bool)),cargo_relative=torch.tensor([[0.,0.,.34]]*3))
    assert env_task.undelivered_reward(env).tolist()==pytest.approx([50.,50.,0.])  # dwell, dock_timeout, still walking; / dt


def test_v12c_docking_reward_is_a_pure_potential_change_plus_hold_minus_tilt():
    """4000 review: standing still in the docking phase must not cost more than never stopping; folding and lowering must pay."""
    from loadshift_q.isaac import goal_reach as env_task
    n=3;default=torch.tensor([[.4,-.8]*4]*n)
    def env_at(q,base_z,phase=(2,2,3),tilt=(0.,0.,0.),stance=(0.,0.,0.)):
        data=NS(joint_pos=NS(torch=q),default_joint_pos=NS(torch=default),root_link_pos_w=NS(torch=torch.stack([torch.zeros(n),torch.zeros(n),torch.tensor(base_z)],-1)))
        return NS(scene={"robot":NS(data=data)},fold_ids=list(range(8)),goal_ground=torch.zeros(n),dock=NS(phase=torch.tensor(phase),failed=torch.zeros(n,dtype=torch.bool)),
                  dock_sample={"tilt":torch.tensor(tilt)},step_dt=.02,stance_now=torch.tensor(stance))
    stand=env_at(default.clone(),[.6,.6,.6]);phi=env_task.dock_phi(stand)
    assert ((phi>0)&(phi<1)).all()
    stand.previous_dock_phi=phi.clone()
    still=env_task.docking_reward(stand).tolist();assert still[0]==pytest.approx(0.) and still[2]==pytest.approx(task.DOCK_HOLD_RATE/task.DOCK_PROGRESS_WEIGHT)  # no cost for standing; the hold pays
    folded=env_at(default*2.,[.45,.45,.45]);folded.previous_dock_phi=phi.clone()
    assert (env_task.dock_phi(folded)>phi).all() and env_task.docking_reward(folded)[0]>0  # folding and lowering raise the potential and pay
    tilted=env_at(default.clone(),[.6,.6,.6],tilt=(12.5,0.,0.));tilted.previous_dock_phi=phi.clone()
    assert env_task.docking_reward(tilted)[0]==pytest.approx(-task.DOCK_TILT_WEIGHT/task.DOCK_PROGRESS_WEIGHT)


def test_v12_training_success_needs_the_belly_hold(monkeypatch,tmp_path):
    """4000 review: a v12 training row counts as success only with docked (the stop alone is not the delivery)."""
    import loadshift_q.promotion_rule as rule
    monkeypatch.setattr(rule,"CACHE",tmp_path/"cache")
    base=dict(training_sample_kind="full-mission",arrived=True,speed_verified=True,terrain_contract="t",observation_layout="l",level=2,roll_deg=0.,pitch_deg=0.,docking_contract="goal-reach-v12")
    path=tmp_path/"w"/"training-windows"/"episodes-0-2.json";path.parent.mkdir(parents=True);path.write_text(json.dumps([base,{**base,"docked":True}]))
    monkeypatch.setattr(task,"STAGE_GATE_DOCKING",True)
    assert [r[2] for r in rule._window_rows(path)]==[False,True]
    # user 2026-10-15: the stage gate counts the stop; the belly hold is measured separately
    monkeypatch.setattr(task,"STAGE_GATE_DOCKING",False);monkeypatch.setattr(rule,"CACHE",tmp_path/"cache2")
    assert [r[2] for r in rule._window_rows(path)]==[True,True]


def test_v12e_dock_reference_moves_from_the_stop_to_the_fold_pose_and_pays_following_it():
    from loadshift_q.isaac import goal_reach as env_task
    default=torch.tensor([[.1,.4,-.8]*4]);mask=torch.tensor([[False,True,True]*4]);start=default+.05
    r0=task.dock_reference(start,default,mask,torch.tensor([0.]));r3=task.dock_reference(start,default,mask,torch.tensor([3.]))
    assert torch.allclose(r0,start) and torch.allclose(r3,torch.where(mask,task.FOLD_SCALE*default,default)) and task.FOLD_SCALE==2.9
    n=2;q=torch.stack([start[0],task.dock_reference(start,default,mask,torch.tensor([1.5]))[0]])
    data=NS(joint_pos=NS(torch=q),default_joint_pos=NS(torch=default.expand(n,-1)))
    env=NS(scene={"robot":NS(data=data)},fold_ids=[1,2,4,5,7,8,10,11],episode_length_buf=torch.tensor([125,125]),step_dt=.02,reach_time=torch.tensor([1.,1.]),
           dock_ref_start=start.expand(n,-1).clone(),dock=NS(phase=torch.tensor([2,2]),failed=torch.zeros(n,dtype=torch.bool)))
    still,following=env_task.dock_imitation(env).tolist()
    assert following==pytest.approx(1.) and still<following  # 1.5 s after the stop: standing still has fallen behind the reference


def test_v12f_docking_phase_inputs_and_wider_imitation_kernel():
    """4200 review: the policy must see the qualified stop and the time since it; a still stance 1.5 s into the reference still has a gradient."""
    near=task.near_goal_inputs(torch.zeros(3,2),torch.tensor([.1,.1,.1]),torch.tensor([False,True,True]),torch.tensor([float("nan"),1.5,9.]))
    assert near[:,3:].flatten().tolist()==pytest.approx([0.,0.,10.,5.,10.,10.])  # v12h: x DOCK_INPUT_SCALE
    assert task.DOCK_PRACTICE_PHASE and task.DOCK_IMITATION_SIGMA==.15  # 5200: .5 -> .15
    default=torch.tensor([[.1,.4,-.8]*4]);mask=torch.tensor([[False,True,True]*4])
    error=(task.dock_reference(default,default,mask,torch.tensor([1.5]))-default).square().mean(-1)
    assert .3<float(torch.exp(-error/task.DOCK_IMITATION_SIGMA))<1.


def test_v12g_the_policy_folds_without_the_legacy_rate_limiter():
    assert task.DOCK_FOLD_LIMIT is False and task.DOCK_PRACTICE_PHASE


def test_v12i_reference_stands_up_before_folding():
    """4200 trial 5: the stop pose is splayed; the reference must first restore the default stance, then fold."""
    default=torch.tensor([[.1,.4,-.8]*4]);mask=torch.tensor([[False,True,True]*4]);start=default+torch.tensor([[.45,.2,.3]*4])
    ref=lambda t:task.dock_reference(start,default,mask,torch.tensor([t]))
    assert torch.allclose(ref(0.),start) and torch.allclose(ref(task.DOCK_STAND_S),default,atol=1e-6)
    assert torch.allclose(ref(task.DOCK_TEACH_S),torch.where(mask,task.FOLD_SCALE*default,default))
    assert task.BRAKING_WEIGHT==15.


def test_v12j_spreading_the_legs_earns_no_belly_height():
    """4400 review: a splayed stance (feet 0.27 m off) lowered the belly and was paid as docking; with the feet under the body it still pays."""
    from loadshift_q.isaac import goal_reach as env_task
    n=2;default=torch.tensor([[.4,-.8]*4]*n)
    data=NS(joint_pos=NS(torch=default.clone()),default_joint_pos=NS(torch=default),root_link_pos_w=NS(torch=torch.tensor([[0.,0.,.45],[0.,0.,.45]])))
    env=NS(scene={"robot":NS(data=data)},fold_ids=list(range(8)),goal_ground=torch.zeros(n),stance_now=torch.tensor([.27,.03]))
    splayed,under=env_task.dock_phi(env).tolist()
    assert under>splayed and task.DOCK_STANCE_WIDTH==.12


# ---- docking skill (2026-10-14): separate docking policy, switched at the qualified stop ----------------------------------------------------------
NAMES=['LF_HAA','LH_HAA','RF_HAA','RH_HAA','LF_HFE','LH_HFE','RF_HFE','RH_HFE','LF_KFE','LH_KFE','RF_KFE','RH_KFE']
DEFAULT=torch.tensor([[0.,0.,0.,0.,.4,-.4,.4,-.4,-.8,.8,-.8,.8]])


def test_dock_skill_stand_height_follows_the_usd_kinematics():
    """Newton FK of the ANYmal-C USD (scripts/render_dock_pose.py): base bottom 0.441 m over the feet standing, 0.08 m at 2.9 x default."""
    from loadshift_q import dock_skill
    stand=float(dock_skill.stand_height(DEFAULT,NAMES));fold=DEFAULT.clone();fold[:,4:]*=2.9
    assert stand==pytest.approx(.5695,abs=1e-3) and float(dock_skill.stand_height(fold,NAMES))==pytest.approx(.1981,abs=1e-3)
    splay=DEFAULT.clone();splay[:,:4]=torch.tensor([.49,.49,-.49,-.49])
    assert float(dock_skill.stand_height(splay,NAMES))<stand  # spreading the legs lowers the base


def test_dock_skill_start_states_mix_real_stops_reference_points_and_noise():
    from loadshift_q import dock_skill
    torch.manual_seed(3);n=4000;default=DEFAULT.expand(n,-1).clone();mask=torch.tensor([[False]*4+[True]*8]).expand(n,-1)
    bank=DEFAULT+torch.tensor([[.49,.49,-.49,-.49]+[0.]*8])
    joints,start,elapsed=dock_skill.sample_starts(n,default,bank,mask,task.dock_reference,task.DOCK_SKILL_MIX)
    from_bank=(joints-bank).abs().amax(1)<1e-6;on_ref=elapsed>0
    assert abs(float(from_bank.float().mean())-.7)<.03 and abs(float(on_ref.float().mean())-.2)<.03
    assert torch.allclose(start[on_ref],bank.expand(int(on_ref.sum()),-1))  # the reference starts from a real stop
    assert torch.allclose(joints[on_ref],task.dock_reference(start[on_ref],default[on_ref],mask[on_ref],elapsed[on_ref]))
    noise=~from_bank&~on_ref;assert torch.allclose(start[noise],joints[noise]) and float((joints[noise]-default[noise]).std())==pytest.approx(.1,abs=.02)


def test_dock_skill_training_draws_only_docking_starts_and_formal_missions_switch_policies():
    from loadshift_q.learning_strategy import sample_distances
    import importlib.util,sys
    distance,kind,_=sample_distances(torch.arange(64),torch.full((64,),6.),zero_fraction=1.)
    assert (kind==0).all() and (distance==0).all()
    distance,kind,_=sample_distances(torch.arange(64),torch.full((64,),6.),evaluation=True,zero_fraction=1.)
    assert (kind==1).all()  # formal missions stay full missions
    spec=importlib.util.spec_from_file_location('wf',Path(__file__).parents[1]/'scripts/delivery_workflow.py')
    wf=importlib.util.module_from_spec(spec);sys.modules['wf']=wf;spec.loader.exec_module(wf)
    assert wf.approach_policy(None,{"infos":{}})==(None,None) and wf.approach_policy(None,None)==(None,None)


def test_dock_skill_height_potential_needs_the_circle():
    """5000 review: lowering while drifting out of the 0.25 m circle must lose the height potential."""
    from loadshift_q.isaac import goal_reach as env_task
    n=2;default=torch.tensor([[.4,-.8]*4]*n)
    data=NS(joint_pos=NS(torch=default.clone()),default_joint_pos=NS(torch=default),root_link_pos_w=NS(torch=torch.tensor([[0.,0.,.3],[0.,0.,.3]])))
    env=NS(scene={"robot":NS(data=data)},fold_ids=list(range(8)),goal_ground=torch.zeros(n),stance_now=torch.tensor([.03,.03]),distance=torch.tensor([.1,.35]))
    inside,outside=env_task.dock_phi(env).tolist()
    assert inside>outside


def test_dock_skill_last_stretch_pays():
    """5200 review: from 0.15 m to 0.10 m belly clearance the docking potential must rise clearly (the wide kernels paid 0.885 -> 0.99)."""
    from loadshift_q.isaac import goal_reach as env_task
    from loadshift_q.isaac.delivery import PAD_BOTTOM
    n=2;default=torch.tensor([[.4,-.8]*4]*n);folded=default*2.9
    z=torch.tensor([.15,.10])+PAD_BOTTOM
    data=NS(joint_pos=NS(torch=folded),default_joint_pos=NS(torch=default),root_link_pos_w=NS(torch=torch.stack([torch.zeros(n),torch.zeros(n),z],-1)))
    env=NS(scene={"robot":NS(data=data)},fold_ids=list(range(8)),goal_ground=torch.zeros(n),stance_now=torch.tensor([.03,.03]),distance=torch.tensor([.1,.1]))
    high,low=env_task.dock_phi(env).tolist()
    assert (low-high)*task.DOCK_PROGRESS_WEIGHT>8.  # at least 8 reward units for the last 5 cm


def test_approach_skill_pays_a_tidy_stop_far_more_than_a_splayed_one():
    """2026-10-15: the approach skill rewards the stance at the stop; a 0.28 m splay keeps about a third of a 0.05 m stance."""
    q=task.approach_quality(torch.tensor([.1,.1]),torch.tensor([.28,.05])).tolist()
    assert q[0]<.4*q[1] and task.APPROACH_BRAKING_WEIGHT>task.BRAKING_WEIGHT and task.TRAIN_SKILL in ('dock','approach')
    assert task.DOCK_SKILL==(task.TRAIN_SKILL=='dock') and task.APPROACH_SKILL==(task.TRAIN_SKILL=='approach')


def test_dock_skill_pays_keeping_still_once_the_belly_is_low():
    """5400 review: folded and low but moving 0.13 m/s, 0.6 rad/s earns almost nothing; still earns nearly the full rate."""
    from loadshift_q.isaac import goal_reach as env_task
    s={'belly_clearance_m':torch.tensor([.09,.09,.11]),'linear_speed':torch.tensor([.13,.01,.01]),'angular_speed':torch.tensor([.6,.02,.02])}
    env=NS(dock_sample=s,dock=NS(phase=torch.tensor([2,2,2]),failed=torch.zeros(3,dtype=torch.bool)))
    moving,still,high=env_task.dock_still(env).tolist()
    assert moving<.01 and still>.9 and high==0.


def test_dock_skill_boundary_validation_counts_the_first_full_mission_of_each_world(tmp_path,monkeypatch):
    monkeypatch.setattr(task,"APPROACH_SKILL",False)  # docking-learner validation; approach mode is covered separately
    """2026-10-15: the boundary validation batch runs both policies deterministically and records one mission per world, out of the training rows."""
    import importlib.util,sys
    spec=importlib.util.spec_from_file_location('wf_validate',Path(__file__).parents[1]/'scripts/delivery_workflow.py')
    wf=importlib.util.module_from_spec(spec);sys.modules['wf_validate']=wf;spec.loader.exec_module(wf)
    actor=torch.nn.Linear(3,2);approach=tmp_path/task.DOCK_SKILL_APPROACH;approach.parent.mkdir(parents=True)
    torch.save({"actor_state_dict":actor.state_dict()},approach);monkeypatch.setattr(wf,"ROOT",tmp_path);monkeypatch.setattr(wf,"VALIDATION_STEPS",5)
    used=[]
    class Env:
        def __init__(s):s.history=[{"env_index":9,"training_sample_kind":"goal0m"}];s.rebuilt=False;s.policy_updates=None;s.device="cpu";s.steps=0
        s_env=None
        def suspend(s,collect=False):return {}
        def resume(s,state):used.append(bool(args.validation_batch));return None
        def get_observations(s):return torch.zeros(2,3)
        def step(s,actions):
            s.steps+=1
            if s.steps==2:s.history+= [{"env_index":0,"training_sample_kind":"full-mission","docked":True,"arrived":True},{"env_index":0,"training_sample_kind":"full-mission","docked":False}]
            if s.steps==3:s.rebuilt=True
    env=Env();env.env=NS(dock=NS(phase=torch.tensor([0,2])),num_envs=2)
    args=NS(validation_batch=False)
    dock=torch.nn.Linear(3,2)
    with torch.inference_mode():dock_inf=torch.nn.Linear(3,2)  # 6000 crash: inference-mode tensors cannot be deep-copied
    runner=NS(alg=NS(get_policy=lambda:dock_inf,train_mode=lambda:used.append('train')),get_inference_policy=lambda device:dock)
    trainer=NS(env=env,runner=runner,args=args,folder=tmp_path,approach_params=None)
    wf.Trainer.validate(trainer,6000)
    saved=json.loads((tmp_path/"validation-windows/validation-6000.json").read_text(encoding="utf-8"))
    assert used[0] is True and args.validation_batch is False and used[-1]=='train'
    assert [r["env_index"] for r in saved["rows"]]==[0] and saved["missing"]==1 and saved["unfinished"]==0 and env.history==[{"env_index":9,"training_sample_kind":"goal0m"}]
    from loadshift_q import promotion_rule
    rates=promotion_rule.validation_rates(tmp_path,6000)
    stage=[k for k in rates if isinstance(k,int)][0];assert rates[stage]["episodes"]==2 and rates[stage]["success"]==1


def test_dock_skill_ready_pose_pays_the_last_millimetres_without_stillness():
    """6000 validation: still at 0.103 m earns nothing here, folded at 0.098 m earns the full rate even while moving."""
    from loadshift_q.isaac import goal_reach as env_task
    s={'belly_clearance_m':torch.tensor([.103,.098,.098]),'min_hfe_abs':torch.tensor([.9,.9,.8]),'min_kfe_abs':torch.tensor([1.8,1.8,1.8]),'feet_supported':torch.tensor([4.,4.,4.])}
    env=NS(dock_sample=s,distance=torch.tensor([.1,.1,.1]),dock=NS(phase=torch.tensor([2,2,2]),failed=torch.zeros(3,dtype=torch.bool)))
    assert env_task.dock_ready(env).tolist()==[0.,1.,0.] and task.DOCK_SHARP_HEIGHT_M==.03


def test_dock_skill_clamps_the_action_noise_so_the_hold_can_happen_in_training():
    import importlib.util,sys
    spec=importlib.util.spec_from_file_location('wf_std',Path(__file__).parents[1]/'scripts/delivery_workflow.py')
    wf=importlib.util.module_from_spec(spec);sys.modules['wf_std']=wf;spec.loader.exec_module(wf)
    std=torch.nn.Parameter(torch.tensor([.3,.05,.2]))
    runner=NS(alg=NS(actor=NS(distribution=NS(std_param=std))))
    wf.clamp_dock_std(runner)
    assert std.tolist()==pytest.approx([task.DOCK_SKILL_STD_MAX,.05,task.DOCK_SKILL_STD_MAX]) if task.DOCK_SKILL else True


def test_stage_gate_counts_a_v12_stop_without_the_belly_hold(monkeypatch,tmp_path):
    """User 2026-10-15: stage promotion is judged on the transport; a v12 mission that stopped safely but did not hold passes the gate."""
    import loadshift_q.promotion_rule as rule
    (tmp_path/'sweep').mkdir();(tmp_path/'freeze.json').write_text(json.dumps({'run':str(tmp_path)}))
    monkeypatch.setattr(rule,'training_rates',lambda *a:{3:{'episodes':1200,'success_rate':.9,'safety_rate':.01}})
    monkeypatch.setattr(rule,'validation_rates',lambda *a:None)
    stop=dict(fall=False,cargo_loss=False,max_tilt_deg=3.,docking_contract='goal-reach-v12',arrived=True,arrival_time_s=6.,time_limit_s=30.,speed_verified=True)
    report=dict(schema=task.SCHEMA,level=2,completed_updates=6200,trials=[stop]*2)
    calibration={'trials':[dict(case='agree_fail',stage=3)]*2}
    monkeypatch.setattr(task,'STAGE_GATE_DOCKING',False)
    assert rule.evaluate(report,calibration,tmp_path/'sweep')['formal']['passed']==2
    monkeypatch.setattr(task,'STAGE_GATE_DOCKING',True)
    assert rule.evaluate(report,calibration,tmp_path/'sweep')['formal']['passed']==0


def test_dock_skill_validation_records_running_worlds_and_counts_a_made_stop(tmp_path,monkeypatch):
    monkeypatch.setattr(task,"APPROACH_SKILL",False)  # docking-learner validation; approach mode is covered separately
    """6200: a world still docking at the step cap made its stop; under the stop gate it is a success, not a missing failure."""
    import importlib.util,sys
    spec=importlib.util.spec_from_file_location('wf_validate2',Path(__file__).parents[1]/'scripts/delivery_workflow.py')
    wf=importlib.util.module_from_spec(spec);sys.modules['wf_validate2']=wf;spec.loader.exec_module(wf)
    actor=torch.nn.Linear(3,2);approach=tmp_path/task.DOCK_SKILL_APPROACH;approach.parent.mkdir(parents=True)
    torch.save({"actor_state_dict":actor.state_dict()},approach);monkeypatch.setattr(wf,"ROOT",tmp_path);monkeypatch.setattr(wf,"VALIDATION_STEPS",3)
    class Env:
        history=[];rebuilt=False;policy_updates=None;device="cpu";scenario={"terrain_parameters":{"stage":3}}
        def suspend(s,collect=False):return {}
        def resume(s,state):return None
        def get_observations(s):return torch.zeros(2,3)
        def step(s,actions):pass
    env=Env();env.env=NS(dock=NS(phase=torch.tensor([2,2])),num_envs=2,
        snapshots=lambda ids:[{"env_index":int(i),"training_sample_kind":"full-mission","arrived":int(i)==1,"docked":False} for i in ids])
    runner=NS(alg=NS(train_mode=lambda:None),get_inference_policy=lambda device:torch.nn.Linear(3,2))
    wf.Trainer.validate(NS(env=env,runner=runner,args=NS(validation_batch=False),folder=tmp_path,approach_params=None),6200)
    saved=json.loads((tmp_path/"validation-windows/validation-6200.json").read_text(encoding="utf-8"))
    assert saved["unfinished"]==2 and saved["missing"]==0 and all(r["unfinished"] for r in saved["rows"])
    from loadshift_q import promotion_rule
    monkeypatch.setattr(task,"STAGE_GATE_DOCKING",False)
    rates=promotion_rule.validation_rates(tmp_path,6200)
    assert rates[3]["episodes"]==2 and rates[3]["success"]==1 and rates[3]["docked"]==0


def test_approach_mode_reward_table_and_validation_roles(tmp_path,monkeypatch):
    """2026-10-15: in approach mode the approach policy learns (no docking terms) and the validation runs the frozen docking partner after the stop."""
    from loadshift_q.isaac.goal_reach import GoalReachCfg
    monkeypatch.setattr(task,"APPROACH_SKILL",True)
    cfg=GoalReachCfg()
    assert cfg.zero_fraction==0. and cfg.rewards.docking is None and cfg.rewards.braking.weight==-task.APPROACH_BRAKING_WEIGHT and hasattr(cfg.terminations,'approach_done')
    import importlib.util,sys
    spec=importlib.util.spec_from_file_location('wf_validate3',Path(__file__).parents[1]/'scripts/delivery_workflow.py')
    wf=importlib.util.module_from_spec(spec);sys.modules['wf_validate3']=wf;spec.loader.exec_module(wf)
    dock=tmp_path/task.DOCK_SKILL_POLICY;dock.parent.mkdir(parents=True,exist_ok=True);partner=torch.nn.Linear(3,2);torch.save({"actor_state_dict":partner.state_dict()},dock)
    monkeypatch.setattr(wf,"ROOT",tmp_path);monkeypatch.setattr(wf,"VALIDATION_STEPS",1)
    applied=[]
    class Env:
        history=[];rebuilt=False;policy_updates=None;device="cpu";scenario={}
        def suspend(s,collect=False):return {}
        def resume(s,state):return None
        def get_observations(s):return torch.ones(2,3)
        def step(s,actions):applied.append(actions.clone())
    env=Env();env.env=NS(dock=NS(phase=torch.tensor([0,2])),num_envs=2,snapshots=lambda ids:[])
    learner=torch.nn.Linear(3,2)
    wf.Trainer.validate(NS(env=env,runner=NS(alg=NS(train_mode=lambda:None),get_inference_policy=lambda device:learner),args=NS(validation_batch=False),folder=tmp_path,approach_params=None),6400)
    with torch.no_grad():
        assert torch.allclose(applied[0][0],learner(torch.ones(1,3))[0]) and torch.allclose(applied[0][1],partner(torch.ones(1,3))[0])
    saved=json.loads((tmp_path/"validation-windows/validation-6400.json").read_text(encoding="utf-8"))
    assert saved["learner_role"]=="approach" and saved["partner_sha256"]==wf.digest(dock)


def test_goal_pose_pays_standing_in_the_default_pose_at_the_goal():
    """User 2026-10-16: at the goal the robot stands in the standard pose; a splayed or bent stop earns little, walking or far away nothing."""
    from loadshift_q.isaac import goal_reach as env_task
    # stage-4 400 formal stops: about 0.52 rad RMS joint error (0.27 rad^2) and a 0.23 m foot offset
    default=torch.tensor([[0.,.4,-.8]*4]*4);q=default.clone();q[1]+=torch.tensor([.52,-.52]*6)
    data=NS(joint_pos=NS(torch=q),default_joint_pos=NS(torch=default))
    env=NS(scene={"robot":NS(data=data)},dock_sample={'feet_supported':torch.tensor([4.,4.,4.,4.])},distance=torch.tensor([.1,.1,.1,.3]),
           horizontal_speed=torch.tensor([0.,0.,.4,0.]),stance_now=torch.tensor([.03,.23,.03,.03]))
    standard,splayed,walking,far=env_task.goal_pose(env).tolist()
    assert standard>.95 and .08<splayed<.25 and walking<.01 and far==0.
    # the signal is graded at the measured stops: halving the joint error and the offset pays clearly more
    half=task.standard_pose(torch.tensor([.115]),torch.tensor([.07]));stop=task.standard_pose(torch.tensor([.23]),torch.tensor([.27]))
    assert half>3*stop
    assert task.approach_quality_pose(torch.tensor([.1]),torch.tensor([.23]),torch.tensor([.27]))<.5*task.approach_quality_pose(torch.tensor([.1]),torch.tensor([.03]),torch.tensor([0.]))



def test_replay_batch_keeps_the_learner_command_scaffold():
    """Stage-4 400 review: a stage-1 replay batch at stage count 285 got alpha 0.915; the scaffold follows the learner's stage."""
    from loadshift_q.isaac import goal_reach as env_task
    replay=NS(completed_updates=285,cfg=NS(evaluation=False,level=0,learner_level=3))
    first=NS(completed_updates=285,cfg=NS(evaluation=False,level=0,learner_level=0))
    legacy=NS(completed_updates=285,cfg=NS(evaluation=False,level=0,learner_level=-1))
    assert env_task.command_alpha(replay)==0. and env_task.command_alpha(first)==env_task.command_alpha(legacy)==task.alpha(285)>.9



def test_validation_cap_follows_the_formal_time_limit():
    """Stage-4 600 review: the boundary validation runs each world to its formal time limit + docking, not a fixed 20 s."""
    import importlib.util
    spec=importlib.util.spec_from_file_location("dw",ROOT/"scripts"/"delivery_workflow.py");dw=importlib.util.module_from_spec(spec);spec.loader.exec_module(dw)
    env=NS(reach_limit=torch.tensor([30.,52.]),step_dt=.02)
    assert abs(dw.validation_steps(env)-(52.+task.DOCK_TIME_S+1.)/.02)<=1 and dw.validation_steps(env)>1000
    assert dw.validation_steps(NS(step_dt=.02))==dw.VALIDATION_STEPS



def test_goal_reach_training_does_not_replay_whole_earlier_stage_batches():
    """Stage-4 800 review: whole-batch replay of stage 1 for ~90 updates made the stage-4 policy forget trench crossings."""
    assert task.REPLAY_SHARE==0.
    source=(ROOT/"scripts"/"delivery_workflow.py").read_text(encoding="utf-8")
    assert 'replay_share=goal_reach.REPLAY_SHARE if goal_task(args) else .2' in source and 'not getattr(args,"validation_batch",False)' in source



def test_startup_validation_counts_only_the_same_stage(tmp_path):
    """Stage-8 400: validation-400.json of an earlier stage must not skip this stage's 400 batch."""
    import importlib.util
    spec=importlib.util.spec_from_file_location("wf_sval",ROOT/"scripts"/"delivery_workflow.py");wf=importlib.util.module_from_spec(spec);spec.loader.exec_module(wf)
    def run(name,level,files=()):
        d=tmp_path/name;(d/"validation-windows").mkdir(parents=True);(d/"run-link.json").write_text(json.dumps({"level":level}),encoding="utf-8")
        for f in files:(d/"validation-windows"/f).write_text("{}",encoding="utf-8")
        return d
    run("77-stage-s7-u0000",6,["validation-400.json"]);now=run("120-continue-s8-u0400",7)
    assert not wf.stage_validation_exists(now,7,400)
    run("119-correct-s8-u0210",7,["validation-400.json"])
    assert wf.stage_validation_exists(now,7,400) and not wf.stage_validation_exists(now,7,600)


def test_approach_skill_clamps_the_action_std():
    """Stage-4 1000 review: the deterministic approach policy stalls where the noisy training policy escapes; its std is clamped
    (0.3, stage-7 5000 review: 0.2, stage-8 7600 review: 0.1)."""
    import importlib.util
    spec=importlib.util.spec_from_file_location("wf_astd",ROOT/"scripts"/"delivery_workflow.py");wf=importlib.util.module_from_spec(spec);spec.loader.exec_module(wf)
    param=torch.nn.Parameter(torch.tensor([.6,.45,.05]))
    runner=NS(alg=NS(actor=NS(distribution=NS(std_param=param))))
    assert task.APPROACH_SKILL and not task.DOCK_SKILL and task.APPROACH_STD_MAX==.1
    wf.clamp_dock_std(runner)
    assert param.tolist()==pytest.approx([task.APPROACH_STD_MAX,task.APPROACH_STD_MAX,.05])


def test_noise_diagnostic_validation_writes_a_separate_file(tmp_path,monkeypatch):
    """Stage-5 400 review: the action-noise diagnostic adds noise to the approach actions only and never overwrites the boundary validation."""
    monkeypatch.setattr(task,"APPROACH_SKILL",True)
    import importlib.util,sys
    spec=importlib.util.spec_from_file_location('wf_noise',Path(__file__).parents[1]/'scripts/delivery_workflow.py')
    wf=importlib.util.module_from_spec(spec);sys.modules['wf_noise']=wf;spec.loader.exec_module(wf)
    dock=tmp_path/task.DOCK_SKILL_POLICY;dock.parent.mkdir(parents=True,exist_ok=True);partner=torch.nn.Linear(3,2);torch.save({"actor_state_dict":partner.state_dict()},dock)
    monkeypatch.setattr(wf,"ROOT",tmp_path);monkeypatch.setattr(wf,"VALIDATION_STEPS",1)
    applied=[]
    class Env:
        history=[];rebuilt=False;policy_updates=None;device="cpu";scenario={}
        def suspend(s,collect=False):return {}
        def resume(s,state):return None
        def get_observations(s):return torch.ones(2,3)
        def step(s,actions):applied.append(actions.clone())
    env=Env();env.env=NS(dock=NS(phase=torch.tensor([0,2])),num_envs=2,snapshots=lambda ids:[])
    learner=torch.nn.Linear(3,2)
    wf.Trainer.validate(NS(env=env,runner=NS(alg=NS(train_mode=lambda:None),get_inference_policy=lambda device:learner),args=NS(validation_batch=False),folder=tmp_path,approach_params=None),600,noise=.3)
    with torch.no_grad():
        assert not torch.allclose(applied[0][0],learner(torch.ones(1,3))[0]) and torch.allclose(applied[0][1],partner(torch.ones(1,3))[0])
    assert (tmp_path/"validation-windows/validation-600-noise0.3.json").exists() and not (tmp_path/"validation-windows/validation-600.json").exists()


def test_stuck_end_gives_another_attempt_without_making_giving_up_cheaper():
    """Stage-5 600 review: training ends an episode whose geodesic distance has not improved by 0.3 m for 8 s; the end costs the timeout
    penalty plus the time and stall costs left until the deadline, and a world that keeps improving is never ended."""
    from loadshift_q.isaac import goal_reach as env_task
    env=NS(cfg=NS(evaluation=False),_command=lambda:None,step_dt=.02,episode_length_buf=torch.tensor([500,500,500]),
           geo_distance=torch.tensor([4.,3.,4.]),distance=torch.tensor([3.,2.,.3]),reach_arrived=torch.tensor([False,False,False]),
           stuck_best=torch.tensor([4.1,4.,4.1]),stuck_since=torch.tensor([1.,1.,1.]),reach_limit=torch.tensor([40.,40.,40.]),
           delivery_failure=None)
    import types
    monkey=env_task.delivery_failure;env_task.delivery_failure=lambda e:torch.zeros(3,dtype=torch.bool)
    try:
        stuck=env_task.stuck_end(env).tolist()
        assert stuck==[True,False,False]  # no 0.3 m gain for 9 s / improved now / inside 0.5 m of the goal
        assert env.stuck_since.tolist()==[1.,10.,1.] and env.stuck_best[1]==3.
        cost=env_task.stuck_reward(env)[0]*env.step_dt*-task.TIMEOUT_PENALTY
        assert task.STUCK_COST_FLOOR==200.
        assert abs(float(cost)+task.STUCK_COST_FLOOR)<1e-3  # 30 s left at 2/s on top of -50 is -110: the fall-penalty floor (trainlog 139)
        env.reach_limit=torch.tensor([90.,90.,90.])
        cost=env_task.stuck_reward(env)[0]*env.step_dt*-task.TIMEOUT_PENALTY
        assert abs(float(cost)-(-task.TIMEOUT_PENALTY-task.STUCK_COST_RATE*80.))<1e-3  # 80 s left: -210, above the floor
        env.cfg.evaluation=True
        assert not env_task.stuck_end(env).any()
    finally:env_task.delivery_failure=monkey


def test_stuck_ramp_charges_standing_while_it_stands(monkeypatch):
    """Trainlog 145 (stage-8 4800 review): after a 2 s grace without stuck progress the robot pays a linear ramp that adds up to
    STUCK_RAMP_TOTAL by the stuck end; nothing inside 0.5 m of the goal, after the stop or on a failure step."""
    from loadshift_q.isaac import goal_reach as env_task
    assert task.STUCK_RAMP_TOTAL==0.  # withdrawn at the 5200 review (trainlog 146): no reward term is registered
    monkeypatch.setattr(task,'STUCK_RAMP_TOTAL',100.)
    dt=.02;t=torch.arange(0.,task.STUCK_WINDOW_S,dt)
    assert abs(float(task.stuck_ramp(t).sum()*dt)-task.STUCK_RAMP_TOTAL)<.5 and float(task.stuck_ramp(torch.tensor(1.9)))==0.
    assert float(task.stuck_ramp(torch.tensor(20.)))==float(task.stuck_ramp(torch.tensor(task.STUCK_WINDOW_S)))  # capped at the window
    n=4;env=NS(step_dt=dt,episode_length_buf=torch.full((n,),500),stuck_since=torch.tensor([4.,9.,4.,4.]),stuck_best=torch.zeros(n),
               reach_arrived=torch.tensor([False,False,False,True]),distance=torch.tensor([3.,3.,.4,3.]))
    monkeypatch.setattr(env_task,'delivery_failure',lambda e:torch.zeros(n,dtype=torch.bool))
    r=env_task.stuck_ramp_reward(env)
    assert r[0]>0 and r[1:].eq(0).all()  # 6 s stalled / 1 s (grace) / near the goal / stopped


def test_near_stall_end_ends_standing_just_outside_the_circle(monkeypatch):
    """Trainlog 138 (stage-8 2000 review): training ends an episode that stands below NEAR_STALL_SPEED for NEAR_STALL_S within NEAR_STALL_ZONE_M
    of the goal but outside the stop radius, with the stuck end's cost; moving, inside the circle, farther than the zone, stopped, or in a
    formal mission it goes on."""
    from loadshift_q.isaac import goal_reach as env_task
    assert task.NEAR_STALL_S==3. and task.NEAR_STALL_ZONE_M==.5 and task.NEAR_STALL_SPEED==.05
    n=6;nan=float('nan')
    env=NS(cfg=NS(evaluation=False),_command=lambda:None,step_dt=.02,stop_radius=.25,episode_length_buf=torch.full((n,),500),
           distance=torch.tensor([.3,.3,.2,.6,.3,.3]),horizontal_speed=torch.tensor([.01,.2,.01,.01,.01,.01]),
           reach_arrived=torch.tensor([False,False,False,False,True,False]),near_since=torch.tensor([6.,6.,6.,6.,6.,nan]),
           near_hit=torch.zeros(n,dtype=torch.bool),reach_limit=torch.full((n,),40.))
    monkeypatch.setattr(env_task,'delivery_failure',lambda e:torch.zeros(n,dtype=torch.bool))
    assert env_task.near_stall_end(env).tolist()==[True,False,False,False,False,False]  # 4 s still / moving / in the circle / 0.6 m / stopped / just began
    assert env.near_since[0]==6. and torch.isnan(env.near_since[1]) and env.near_since[5]==10.
    assert env_task.near_stall_end(env).tolist()==[True,False,False,False,False,False]  # idempotent within a step
    cost=env_task.near_stall_reward(env)[0]*env.step_dt*-task.TIMEOUT_PENALTY
    assert abs(float(cost)+task.STUCK_COST_FLOOR)<1e-3  # the stuck end's cost: 30 s left gives -110, floored at the fall penalty (trainlog 139)
    assert env_task.near_stall_reward(env)[1:].eq(0).all()
    env.cfg.evaluation=True;assert not env_task.near_stall_end(env).any()
    assert "cfg.terminations.near_stall=None" in (ROOT/'scripts/delivery_workflow.py').read_text(encoding='utf-8')  # validation runs to the deadline


def test_off_area_end_ends_training_off_the_tile_like_a_fall():
    """Stage-8 200 review: training ends an episode whose body is more than OFF_AREA_M outside its tile (the fall penalty, once);
    a world on the tile or inside the allowed strip goes on, and formal missions never end for it."""
    from loadshift_q.isaac import goal_reach as env_task
    xy=torch.tensor([[4.,4.],[-1.4,3.],[-1.6,3.],[9.2,9.2],[20.,4.]])  # world 4 sits on the second tile (origin 12, 0): 0 m off
    env=NS(cfg=NS(evaluation=False),num_envs=5,step_dt=.02,reach_arrived=torch.zeros(5,dtype=torch.bool),
           geodesic_grid=NS(origins=torch.tensor([[0.,0.]]*4+[[12.,0.]]),distances=[0]*5),
           scene={'robot':NS(data=NS(root_link_pos_w=NS(torch=torch.cat((xy,torch.zeros(5,1)),1))))})
    monkey=env_task.delivery_failure;env_task.delivery_failure=lambda e:torch.tensor([False,False,False,True,False])
    try:
        assert task.OFF_AREA_M==1.5
        assert env_task.off_area_end(env).tolist()==[False,False,True,True,False]  # 1.70 m off at the corner (9.2, 9.2)
        assert env_task.off_area_reward(env).tolist()==[0.,0.,50.,0.,0.]  # x 0.02 s x -200 = -200 once; a fall step is not charged twice
        env.reach_arrived[2]=True;assert not env_task.off_area_end(env)[2]
        # stage-8 400 (trainlog 131): formal missions and validation end at the work-area geofence OFF_AREA_EVAL_M instead of never
        env.reach_arrived[2]=False;env.cfg.evaluation=True;env.cfg.off_area_m=task.OFF_AREA_EVAL_M
        assert task.OFF_AREA_EVAL_M==2.4
        assert env_task.off_area_end(env).tolist()==[False,False,False,False,False]  # 1.6 m and 1.70 m stay inside the geofence
        env.scene['robot'].data.root_link_pos_w.torch[2,0]=-2.5;assert env_task.off_area_end(env).tolist()==[False,False,True,False,False]
    finally:env_task.delivery_failure=monkey


def test_body_bump_costs_a_recovered_contact_before_the_stop(monkeypatch):
    """Stage-8 400 (trainlog 131): training recovers body contacts before the stop (train_recover_contacts) and charges BODY_BUMP_RATE per
    second of contact; after the stop, or on a fall step, the bump is not charged."""
    from loadshift_q.isaac import goal_reach as env_task
    env=NS(base_sensor_cfg=None,dock=NS(phase=torch.tensor([0,1,2,0])))
    monkeypatch.setattr(env_task.mdp,'illegal_contact',lambda e,threshold,cfg:torch.tensor([True,True,True,True]))
    monkeypatch.setattr(env_task,'delivery_failure',lambda e:torch.tensor([False,False,False,True]))
    assert env_task.body_bump(env).tolist()==[1.,1.,0.,0.]
    assert task.TRAIN_RECOVER_CONTACTS and task.BODY_BUMP_RATE==20.
    import dataclasses
    fields={f.name:(f.default if f.default is not dataclasses.MISSING else f.default_factory()) for f in dataclasses.fields(env_task.GoalReachCfg) if f.name in ('train_recover_contacts','off_area_m')}
    assert fields=={'train_recover_contacts':True,'off_area_m':task.OFF_AREA_M}


def test_new_map_starts_the_stuck_end_from_the_geodesic_distance():
    """Stage-5 800 review: set_geodesic resets the stuck baseline, so a first episode is not ended for a straight-line baseline it can never beat."""
    from loadshift_q.isaac import goal_reach as env_task
    import numpy as np
    env=NS(device='cpu',step_dt=.02,episode_length_buf=torch.tensor([0,0]),stuck_best=torch.tensor([3.,3.]),stuck_since=torch.tensor([0.,0.]))
    env._command=lambda:setattr(env,'geo_distance',torch.tensor([6.5,4.]))
    tiles=[{'geodesic':np.zeros((81,81),np.float32),'origin_xy':[0.,0.]}]*2
    env_task.GoalReachEnv.set_geodesic(env,tiles,torch.zeros(2,3))
    assert env.stuck_best.tolist()==[6.5,4.] and env.stuck_since.tolist()==[0.,0.]


def test_v8_widens_only_narrow_edge_strips():
    """Stage-5 2200 review: v8 keeps every v5 rule and widens 0.4-0.8 m edge strips to 0.8 m (v8 was the default until v11)."""
    import math
    import numpy as np
    from loadshift_q import goal_terrain as gt
    from loadshift_q.goals import corner_mission
    assert gt.TERRAIN_VARIANT=='v11' and task.TERRAIN=='mixed-natural-obstacles-v11'
    same=0
    for seed in range(30):
        m=corner_mission(seed*7919+5,8.);start=np.asarray(m['start_xy'],float)
        goal=start+m['distance']*np.array([math.cos(m['heading']),math.sin(m['heading'])])
        gt.TERRAIN_VARIANT=''
        try:v5,_,_=gt.draw_obstacles(5,seed,start,goal)
        finally:gt.TERRAIN_VARIANT='v8'
        try:v7,field,_=gt.draw_obstacles(5,seed,start,goal)
        finally:gt.TERRAIN_VARIANT='v11'
        same+=v5==v7
        i,j=np.rint(start/.1).astype(int);assert np.isfinite(field[i,j])
        for o in v7:
            p=gt.rectangle(o)
            assert all(not(.4<=v<gt.EDGE_STRIP_M-1e-6) for v in (p[:,0].min(),p[:,1].min(),8-p[:,0].max(),8-p[:,1].max()))
    assert 10<same<30



def test_v8_fence_closes_the_tile_boundary_without_touching_the_walkable_tile():
    """User 2026-10-19: the robot must not fall off the world. The fence pieces cover all four sides and the corners, outside 0..8 m."""
    import numpy as np
    from loadshift_q import goal_terrain as gt
    pieces=gt.fence_polygons()
    assert len(pieces)==32
    for p in pieces:
        inside=(p[:,0].min()>=0.) and (p[:,0].max()<=8.) and (p[:,1].min()>=0.) and (p[:,1].max()<=8.)
        assert not inside and (p[:,0].max()-p[:,0].min()>=gt.FENCE_WIDTH_M-1e-9) and (p[:,1].max()-p[:,1].min()>=gt.FENCE_WIDTH_M-1e-9)
    w=gt.FENCE_WIDTH_M;ts=np.arange(-w,8.+w+1e-9,.05)
    ring=[(x,-w/2) for x in ts]+[(x,8.+w/2) for x in ts]+[(-w/2,y) for y in ts]+[(8.+w/2,y) for y in ts]
    for x,y in ring:
        assert any(p[:,0].min()-1e-9<=x<=p[:,0].max()+1e-9 and p[:,1].min()-1e-9<=y<=p[:,1].max()+1e-9 for p in pieces),(x,y)



def test_v9_apron_extends_the_tile_ground_at_its_edge_height():
    """User 2026-10-19: no falling off the world. The apron covers APRON_M beyond every edge and corner at the height of the tile edge."""
    import numpy as np
    import trimesh
    from loadshift_q import goal_terrain as gt
    axis=np.arange(41)*.2;x,y=np.meshgrid(axis,axis,indexing='ij');z=.3*x+.1*y
    v=np.column_stack([x.ravel(),y.ravel(),z.ravel()]);ground=trimesh.Trimesh(vertices=v,faces=[[0,1,41]],process=False)
    apron=gt.apron_mesh(ground)
    lo,hi=apron.bounds
    assert np.allclose(lo[:2],-gt.APRON_M) and np.allclose(hi[:2],8.+gt.APRON_M)
    # each apron vertex sits at the height of the nearest tile-edge vertex
    for px,py,pz in apron.vertices:
        ex,ey=min(max(px,0.),8.),min(max(py,0.),8.)
        assert abs(pz-(.3*ex+.1*ey))<1e-9



def test_v10_fence_stands_at_the_outer_edge_of_the_apron():
    """v10: the fence encloses the tile and its apron, so the walkable ground reaches APRON_M past the tile edge before the fence."""
    from loadshift_q import goal_terrain as gt
    pieces=gt.fence_polygons(gt.V10_APRON_M)
    assert gt.V10_APRON_M+gt.FENCE_WIDTH_M<=.5  # both neighbours fit in the 1 m gap
    inner=[p for p in pieces]
    xs=[c for p in pieces for c in p[:,0]];ys=[c for p in pieces for c in p[:,1]]
    assert abs(min(xs)+gt.V10_APRON_M+gt.FENCE_WIDTH_M)<1e-9 and abs(max(xs)-8.-gt.V10_APRON_M-gt.FENCE_WIDTH_M)<1e-9
    for p in pieces:
        # no fence piece reaches into the tile or the apron
        a=gt.V10_APRON_M
        assert p[:,0].max()<=-a+1e-9 or p[:,0].min()>=8.+a-1e-9 or p[:,1].max()<=-a+1e-9 or p[:,1].min()>=8.+a-1e-9



def test_v11_has_no_wall_and_ground_continues_three_metres():
    """User 2026-10-19 evening: no outer wall; the ground goes on past the tile edge and training tiles leave room for both aprons."""
    import math
    import numpy as np
    from loadshift_q import goal_terrain as gt, mixed_terrain as mt
    from loadshift_q.goals import corner_mission
    assert gt.TERRAIN_VARIANT=='v11' and gt.V11_APRON_M==3. and gt.tile_gap_m()==6.
    r=mt.tile_route(816014444,8.)
    meshes,_,meta=mt.build_scene(5,816014444,r['heading'],r['distance'],(8.,8.),r['start_xy'],mt.OBSTACLE_CONTRACT)
    kinds=[m.metadata.get('component') for m in meshes]
    assert meta['contract']=='mixed-natural-obstacles-v11' and 'fence' not in kinds and 'apron' not in kinds  # welded into the ground (2026-10-23)
    ground=meshes[kinds.index('ground')]
    assert np.allclose(ground.bounds[0][:2],-3.) and np.allclose(ground.bounds[1][:2],11.) and meta['apron_mesh']=='welded-0.2x0.6m-v1'
    # obstacles are drawn exactly as in v5 (no strip widening)
    m=corner_mission(5*7919+5,8.);start=np.asarray(m['start_xy'],float)
    goal=start+m['distance']*np.array([math.cos(m['heading']),math.sin(m['heading'])])
    a,_,_=gt.draw_obstacles(5,5,start,goal)
    gt.TERRAIN_VARIANT=''
    try:b,_,_=gt.draw_obstacles(5,5,start,goal)
    finally:gt.TERRAIN_VARIANT='v11'
    assert a==b



def test_v11_apron_is_drawn_with_its_tile_and_not_the_neighbour():
    """Stage-5 2800 review: the display keeps the 3 m apron around the shown tile and none of the neighbouring tile 14 m away."""
    import numpy as np
    from scipy.spatial import cKDTree
    from loadshift_q.terrain_visual import tile_faces, display_margin
    assert display_margin()==3.
    tri=lambda x,y:[[x,y,0.],[x+.1,y,0.],[x,y+.1,0.]]
    pts=[tri(4.,4.),tri(-2.5,4.),tri(10.5,4.),tri(14.5,4.),tri(-4.,4.)]
    vertices=np.asarray([p for t in pts for p in t],float);faces=np.arange(len(vertices)).reshape(-1,3)
    tree=cKDTree(vertices[faces].mean(1)[:,:2])
    kept=sorted(tile_faces(vertices,faces,tree,np.array([0.,0.]),display_margin())[:,0].tolist())
    assert kept==[0,3,6]
    assert sorted(tile_faces(vertices,faces,tree,np.array([0.,0.]))[:,0].tolist())==[0]



def test_formal_fall_is_a_tilt_not_a_recovered_body_bump():
    """User 2026-10-20 (devlog 218): a body bump the robot recovers from is recorded but is not a fall; a tilt past 45 deg or a cargo loss is."""
    from loadshift_q import goal_reach as task
    bump=[{'roll_deg':5.,'pitch_deg':10.,'unsafe_body_contact':True,'body_contact':True},{'roll_deg':2.,'pitch_deg':3.}]
    out=task.phase_outcome(bump)
    assert out['fall'] is False and out['body_contact'] is True and out['cargo_loss'] is False
    assert task.phase_outcome([{'roll_deg':50.,'pitch_deg':0.}])['fall'] is True
    assert task.phase_outcome([{'roll_deg':0.,'pitch_deg':0.,'cargo_lost':True}])['cargo_loss'] is True
    assert task.FALL_TILT_DEG==45.



def test_rock_cost_raises_the_field_through_tall_rocks_without_blocking():
    """Stage-6 400: tall rocks cost 1 + c inside radius + 0.3 m (c = 2.5 at 0.24..0.32 m, 8 above); low rocks cost nothing; nothing is blocked."""
    import numpy as np, trimesh
    from loadshift_q import goal_terrain as gt
    from loadshift_q.geodesic import distance_field
    def rock(x,y,h,r=.2):
        m=trimesh.creation.cylinder(radius=r,height=h);m.apply_translation([x,y,h/2]);m.metadata['component']='rocks';return m
    flat=lambda points:np.zeros(len(points))
    cost,counted=gt.rock_cost([rock(4.,4.,.4),rock(2.,6.,.28),rock(6.,2.,.2)],flat)
    assert [c['c'] for c in counted]==[8.,2.5] and cost.min()==1. and cost.max()==9.
    assert cost[40,40]==9. and cost[20,60]==3.5 and cost[60,20]==1. and cost[40,44]==9. and cost[40,46]==1.
    plain=distance_field((7.,4.),());costly=distance_field((7.,4.),(),cost=cost)
    assert np.isfinite(costly[np.isfinite(plain)]).all()
    assert costly[10,40]>plain[10,40]+.2 and abs(costly[70,60]-plain[70,60])<1e-5
    assert costly[36,40]>costly[33,40]-.15  # walking 0.3 m straight into the rock gains almost nothing: the best path goes around it


def test_build_scene_uses_the_rock_cost_field():
    import numpy as np
    from loadshift_q import mixed_terrain as mt
    from loadshift_q.geodesic import distance_field
    r=mt.tile_route(816014444,8.)
    meshes,_,meta=mt.build_scene(6,816014444,r['heading'],r['distance'],(8.,8.),r['start_xy'],mt.OBSTACLE_CONTRACT)
    assert meta['geodesic_cost']=='rock-cost-v1' and meta['costly_rocks']>0
    plain=distance_field(meta['goal_xy'],meta['wall_footprints'],lower=-3.,upper=11.)
    assert np.isfinite(meta['geodesic']).sum()==np.isfinite(plain).sum() and (meta['geodesic'][np.isfinite(plain)]>=plain[np.isfinite(plain)]-1e-4).all()



def test_v11_field_covers_the_apron_and_samples_with_the_offset():
    """Stage-6 800: the progress field covers the walkable 3 m apron; only its outer 0.4 m stays blocked; the grid samples at the right place."""
    import numpy as np, torch
    from loadshift_q import goal_terrain as gt, mixed_terrain as mt
    from loadshift_q.geodesic import distance_field, GeodesicGrid, sample_distances
    assert gt.geodesic_extent()==(-3.,11.)
    r=mt.tile_route(816014444,8.)
    _,_,meta=mt.build_scene(6,816014444,r['heading'],r['distance'],(8.,8.),r['start_xy'],mt.OBSTACLE_CONTRACT)
    field=meta['geodesic'];assert field.shape==(141,141) and meta['geodesic_lower']==-3. and meta['geodesic_extent']=='apron-v1'
    at=lambda x,y:field[int(round((x+3)/.1)),int(round((y+3)/.1))]
    assert np.isfinite(at(-2.5,4.)) and np.isfinite(at(.2,.2)) and np.isfinite(at(10.5,10.5)) and not np.isfinite(at(-2.7,4.))
    grid=GeodesicGrid(torch.as_tensor(field[None]),torch.tensor([[100.,50.]]),lower=-3.)
    xy=torch.tensor([[100.+meta['goal_xy'][0],50.+meta['goal_xy'][1]],[100.-2.5,54.]])
    d=sample_distances(grid,xy,torch.tensor([0,0]))
    assert d[0]<.15 and torch.isclose(d[1],torch.tensor(float(at(-2.5,4.))),atol=1e-4)
    tile=distance_field((4.,4.));ext=distance_field((4.,4.),lower=-3.,upper=11.)
    assert np.allclose(ext[30:111,30:111][5:-5,5:-5],tile[5:-5,5:-5],atol=1e-4)  # same distances inside the tile without obstacles



def test_validation_safety_counts_falls_and_cargo_not_body_contacts(tmp_path):
    """User 2026-10-20 (devlog 226): a validation safety failure is a tilt past 45 deg or a cargo loss; a body contact ends the episode,
    is reported as a contact and is never a success."""
    import json
    from loadshift_q import promotion_rule as rule
    base=dict(level=5,arrived=True,docked=True,cargo_lost=False,roll_deg=0.,pitch_deg=0.,unsafe_body_contact=False)
    rows=[base,{**base,'arrived':False,'unsafe_body_contact':True},{**base,'arrived':False,'roll_deg':50.,'unsafe_body_contact':True},{**base,'arrived':False,'cargo_lost':True}]
    (tmp_path/'validation-windows').mkdir();(tmp_path/'validation-windows'/'validation-200.json').write_text(json.dumps({'rows':rows,'missing':0}))
    r=rule.validation_rates(tmp_path,200)[6]
    assert (r['episodes'],r['success'],r['safety'],r['contact'])==(4,1,2,1)



def test_formal_docking_ignores_a_recovered_bump_before_the_stop():
    """Stage-7 200: with recover_approach_contacts a body contact before the supported stop is recorded, not latched into `failed`;
    after the stop it still fails; training (default) keeps the latch."""
    import torch
    from loadshift_q.docking import BatchedDockingState
    def sample(contact,dist):
        z=torch.zeros(1);t=torch.tensor
        return dict(speed=z,tilt=z,distance=t([dist]),belly_force_n=z,min_hfe_abs=z,min_kfe_abs=z,recent_point=torch.full((1,3),float('nan')),
                    goal=torch.zeros(1,3),point=torch.zeros(1,3),recent=t([False]),cargo_lost=t([False]),body_contact=t([contact]),
                    previous_linear_speed=z,feet_supported=t([4.]),linear_speed=z,angular_speed=z,settled_feet_supported=t([4.]),supported_feet_in_goal=t([4.]))
    for recover,expect in ((True,False),(False,True)):
        s=BatchedDockingState(1,'cpu',recover_approach_contacts=recover)
        s.update(sample(True,3.),.02,torch.tensor([True]))
        assert bool(s.failed[0])==expect and bool(s.approach_contact[0])==recover
        s.reset(torch.tensor([0]));assert not s.failed[0] and not s.approach_contact[0]
    s=BatchedDockingState(1,'cpu',recover_approach_contacts=True);s.phase[:]=2
    s.update(sample(True,0.),.02,torch.tensor([True]));assert bool(s.failed[0])



def test_approach_gamma_and_critic_rewarm():
    """Stage-7 400 (trainlog 114): the approach skill uses gamma .995; after a discount change the actor stays frozen for 20 updates."""
    import torch
    assert task.APPROACH_GAMMA==.995 and task.GAMMA_REWARM_UPDATES==20
    assert task.ppo_gamma()==(.995 if task.APPROACH_SKILL else .99)
    class Alg:
        actor=torch.nn.Linear(2,2)
    a=Alg()
    assert task.critic_warmup(a,450,new_stage=False,rewarm_until=463) and not any(p.requires_grad for p in a.actor.parameters())
    assert not task.critic_warmup(a,463,new_stage=False,rewarm_until=463) and all(p.requires_grad for p in a.actor.parameters())
    assert not task.critic_warmup(a,450,new_stage=False) and task.critic_warmup(a,50,new_stage=True)



def test_welded_apron_has_the_old_surface_shared_seam_vertices_and_no_long_triangles():
    """Stage-7 1200: the apron grid continues the tile edge exactly like apron_mesh, shares the seam vertices with the ground and has no
    3 m long thin triangle (0.2 x 0.6 m cells)."""
    import numpy as np
    from loadshift_q import goal_terrain as gt, mixed_terrain as mt
    r=mt.tile_route(1310052971,8.)
    meshes,_,meta=mt.build_scene(2,1310052971,r['heading'],r['distance'],(8.,8.),r['start_xy'],mt.OBSTACLE_CONTRACT)
    g=meshes[0];v=g.vertices
    outside=(v[:,0]<-1e-6)|(v[:,0]>8+1e-6)|(v[:,1]<-1e-6)|(v[:,1]>8+1e-6)
    # the surface outside the tile equals the height of the nearest tile-edge point
    inside=v[~outside]
    for x,y,z in v[outside][::37]:
        cx,cy=min(max(x,0.),8.),min(max(y,0.),8.)
        k=np.argmin(np.hypot(inside[:,0]-cx,inside[:,1]-cy));assert abs(inside[k,2]-z)<1e-6 and np.hypot(inside[k,0]-cx,inside[k,1]-cy)<1e-6
    # seam vertices are shared: no two vertices at the same position
    keys=np.round(v,6);assert len(np.unique(keys,axis=0))==len(v)
    edges=np.linalg.norm(v[g.edges_unique[:,0]]-v[g.edges_unique[:,1]],axis=1)
    apron_edges=outside[g.edges_unique].all(1)
    assert edges[apron_edges].max()<.9  # no 3 m long thin triangles: 0.2 x 0.6 m strip cells, 0.6 x 0.6 m corner cells (diagonal 0.85 m)



def test_progress_pays_the_direction_efficiency_above_the_cap():
    """Trainlog 116: above PROGRESS_CAP the progress reward is PROGRESS_CAP x cos(motion, geodesic descent); below it nothing changes."""
    import torch
    dt=.02;f=torch.tensor([False]*4)
    prev=torch.tensor([10.,10.,10.,10.]);cur=prev-torch.tensor([1.6,1.11,.4,-.5])*dt
    speed=torch.tensor([1.6,1.6,.4,.5])
    p=task.progress(prev,cur,dt,f,speed)
    assert p.tolist()==pytest.approx([.6,.6*1.11/1.6,.4,-.5],abs=1e-4)
    assert task.progress(prev,cur,dt,f).tolist()==pytest.approx([.6,.6,.4,-.5],abs=1e-4)  # without the speed: the old capped rate
    assert task.PROGRESS_CAP==.6


def test_onboard_known_flags_stay_after_the_706_inputs_after_repeated_syncs():
    # 2026-10-26 (stage-7 2000 collapse): a repeated sync_perception left scan_known at column 48, ahead of the fine scan
    from loadshift_q.isaac.goal_reach import GoalReachCfg
    from isaaclab.managers import ObservationTermCfg
    cfg=GoalReachCfg();cfg.sync_perception();cfg.sync_perception()
    names=[n for n,t in cfg.observations.policy.__dict__.items() if isinstance(t,ObservationTermCfg)]
    tail=['height_scan','goal_relative','remaining_time','coarse_scan','history','near_goal']
    if task.ONBOARD_PERCEPTION:tail=tail+['scan_known']
    assert names[-len(tail):]==tail


def test_distillation_schedule_and_teacher_view():
    import torch
    assert task.distill_beta(100,100)==1. and task.distill_beta(100+task.DISTILL_BETA_UPDATES//2,100)==.5 and task.distill_beta(100+task.DISTILL_BETA_UPDATES,100)==0.
    assert task.distilling(100,100) and not task.distilling(100+task.DISTILL_UPDATES,100) and not task.distilling(5,None)
    # trainlog 133: a start recorded in an earlier stage's count never distils after the promotion restarts the count (stage 8, start 2001)
    assert not task.distilling(0,2001) and not task.distilling(1001,2001) and task.distill_beta(0,2001)==1.
    assert task.distill_finished({"start":2001},1001,7) and task.distill_finished({"start":2001,"level":6},2100,7) and task.distill_finished({"done":True},0,7)
    assert not task.distill_finished({"start":None},5,7) and not task.distill_finished({"start":2001,"level":7},2100,7)
    assert task.distill_finished({"start":2001,"level":7},2001+task.DISTILL_UPDATES,7) and task.distill_finished(None,0,7)
    # trainlog 136: an earlier record restarts once as DAgger with the same teacher; a dagger record (running or done) stays
    old={"start":2001,"teacher":"t.pt","teacher_sha256":"ab","done":True};dagger=task.dagger_restart(old)
    assert dagger["version"]==task.DAGGER_VERSION and dagger["start"] is None and dagger["teacher"]=="t.pt" and dagger["previous"]["start"]==2001
    assert task.dagger_restart(dagger) is dagger and task.dagger_restart(None) is None and task.dagger_full_ground(dagger) and not task.dagger_full_ground(old)
    assert not task.dagger_full_ground({**dagger,"done":True}) and task.dagger_restart({**dagger,"done":True})["done"]
    # trainlog 137: another stage's record (the stage-7 model_5400 one: start 2001, no level) is over; the same stage's restarts as DAgger
    s7={"start":2001,"teacher":"t.pt","teacher_sha256":"ab"};carried=task.carried_distill(s7,6,7)
    assert carried["done"] and carried["level"]==6 and "version" not in carried and not task.dagger_full_ground(carried)
    assert task.distill_finished(carried,1600,7) and task.carried_distill(None,6,7) is None
    assert task.carried_distill(s7,7,7)["version"]==task.DAGGER_VERSION and task.carried_distill(dagger,7,7) is dagger
    assert task.carried_distill(s7,None,7)["version"]==task.DAGGER_VERSION
    # trainlog 138 fix: a stage-8 checkpoint (level 7) carries the stage-7 record marked done with level 6; it stays done (2016 restarted DAgger)
    again=task.carried_distill(carried,7,7)
    assert again["done"] and again["level"]==6 and "version" not in again and not task.dagger_full_ground(again)
    dagger={**dagger,"start":1210,"level":7}
    assert task.distill_beta(1210,1210,dagger)==task.DAGGER_BETA0 and task.distill_beta(1210+task.DAGGER_BETA_UPDATES,1210,dagger)==0.
    assert task.distilling(1210+task.DAGGER_UPDATES-1,1210,dagger) and not task.distilling(1210+task.DAGGER_UPDATES,1210,dagger)
    assert not task.distill_finished(dagger,1210+task.DISTILL_UPDATES,7) and task.distill_finished(dagger,1210+task.DAGGER_UPDATES,7)
    policy=torch.zeros(2,task.INPUTS_706+task.ONBOARD_INPUTS);privileged=torch.arange(2*(task.PRIVILEGED_706+task.ONBOARD_INPUTS),dtype=torch.float).reshape(2,-1)
    view=task.teacher_view(policy,privileged)
    assert torch.equal(view[:,48:235],privileged[:,17:204]) and torch.equal(view[:,240:461],privileged[:,204:425])
    assert not view[:,:48].any() and not view[:,235:240].any() and not view[:,461:].any() and not policy.any()  # only the scan columns change


def test_wall_margin_band_is_traversable_and_smooth():
    """Stage-7 4400 review (2026-11-02): a body centre beside a wall (inside WALL_MARGIN) has a finite distance that still falls toward the
    goal, the wall body stays blocked, and neighbouring cells differ by at most one band step (no progress spikes)."""
    from loadshift_q import geodesic
    wall={'xy':[4.,4.],'yaw':math.pi/2,'length':3.,'width':.2}
    field=distance_field((6.,4.),[wall])
    beside=field[43,30:51]  # x = 4.3 m (0.2 m from the face), y = 3..5 m
    assert np.isfinite(beside).all() and beside[10]<beside[0] and beside[10]<beside[-1]
    assert np.isinf(field[40,40]) and field[43,40]<field[37,40]
    finite=np.where(np.isfinite(field),field,np.nan)
    jump=max(np.nanmax(np.abs(np.diff(finite,axis=0))),np.nanmax(np.abs(np.diff(finite,axis=1))))
    assert jump<=geodesic.BAND_COST*geodesic.RESOLUTION+1e-5
    assert np.isinf(distance_field((4.25,4.),[wall])).all()  # a goal inside the band is still refused


def test_terrain_curriculum_raises_the_blend_on_its_own_maps_and_travels_with_the_stage():
    """trainlog 132: stage 8 starts at blend 0.25 (ground 7.25); only updates on maps of the current blend count; 20 of them at a pooled
    success of 0.40 raise it by 0.25, and so do TERRAIN_MAX_UPDATES of them; the value travels in infos with its stage."""
    c=task.TerrainCurriculum(8)
    assert c.blend==.25 and c.terrain_stage==7.25 and task.TerrainCurriculum(7).blend==1. and task.TerrainCurriculum(7).terrain_stage==7
    assert not c.record(100,100,1.) and not c.record(100,100,None) and not c.record(0,0,.25) and c.window==[]  # another map, or no mission
    for i in range(task.TERRAIN_WINDOW-1):assert not c.record(40,100,.25)
    assert c.record(40,100,.25) and c.blend==.5 and c.window==[] and c.terrain_stage==7.5
    slow=task.TerrainCurriculum(8,.5)
    for i in range(task.TERRAIN_MAX_UPDATES-1):assert not slow.record(10,100,.5)
    assert slow.record(10,100,.5) and slow.blend==.75
    top=task.TerrainCurriculum(8,1.)
    assert top.terrain_stage==8 and not top.record(100,100,1.)
    c.record(30,100,.5);saved={'terrain_curriculum':c.state()}
    back=task.TerrainCurriculum.from_infos(saved,8)
    assert back.state()==c.state() and back.counted==1
    assert task.TerrainCurriculum.from_infos(saved,9).blend==task.TERRAIN_BLEND_START  # a new stage starts its own curriculum
    assert task.TerrainCurriculum.from_infos({},8).blend==task.TERRAIN_BLEND_START
    # trainlog 135: a saved state without driver 'student' (raised on the teacher's success) restarts; state() always carries it
    teacher={'terrain_curriculum':{'stage':8,'blend':.75,'window':[],'counted':102}}
    assert task.TerrainCurriculum.from_infos(teacher,8).blend==task.TERRAIN_BLEND_START and saved['terrain_curriculum']['driver']=='student'
    with pytest.raises(ValueError):task.TerrainCurriculum(8,0.)

def test_late_goal_recovery_is_training_only_and_separately_counted(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import delivery_workflow as wf

    monkeypatch.setattr(task, "APPROACH_SKILL", True)
    monkeypatch.setattr(wf, "prefetch_batch_tiles", lambda *args, **kwargs: None)
    args = NS(task=task.TASK, level=7, distance=6.5, cargo_mass=8., gui=False,
              perception=True, num_envs=4)
    cfg = wf.make_cfg(args, 17, 0)
    assert cfg.bridge_practice and not cfg.full_missions_only and cfg.zero_fraction == 0.
    assert cfg.transition_distances == task.NEAR_RECOVERY_DISTANCES
    assert wf.strategy_for(args)["transition_fraction"] == .125
    assert not wf.make_cfg(args, 17, 0, record_dir=tmp_path).bridge_practice
    assert not wf.make_cfg(NS(**vars(args), validation_batch=True), 17, 0).bridge_practice

    full = dict(training_sample_kind="full-mission", arrived=False, cargo_lost=False)
    practice = dict(training_sample_kind="transition-practice", arrived=True, cargo_lost=False)
    env = wf.EpisodeEnv.__new__(wf.EpisodeEnv)
    env.args = args
    env.env = NS(last_episodes=[full, practice])
    log = {}
    env.log_mission_outcomes(log)
    for outcome in env.env.last_episodes:
        env.count_settle(outcome)
    assert log == {"Delivery/mission_success": 0., "Delivery/near_recovery_success": 1.}
    assert env.drain_mission_counts()[:2] == (0, 1)
