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
    assert len(meshes[0].faces)<5000  # no dense whole-tile subdivision for one narrow trench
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
    assert obs['policy'].shape==(1,701) and obs['privileged'].shape==(1,17)
    names=[n for n,t in env.cfg.observations.policy.__dict__.items() if isinstance(t,ObservationTermCfg)]
    assert names==['base_lin_vel','base_ang_vel','projected_gravity','velocity_commands','joint_pos','joint_vel','actions','height_scan','goal_relative','remaining_time','coarse_scan','history']
    assert torch.allclose(obs['policy'][:,48:235],torch.full((1,187),.2))
    assert obs['policy'][0,235:239].tolist()==pytest.approx([.75,0.,.75,.1])
    assert 0<obs['policy'][0,239]<=1 and torch.allclose(obs['policy'][:,240:461],torch.full((1,221),.1))
    assert torch.equal(obs['policy'][:,461:],env.proprio_history.flatten(1))
    assert torch.equal(height_scan(env),height_scan(env))
    env.cfg.evaluation=False;noisy=height_scan(env)
    assert not torch.equal(noisy,height_scan(env)) and (noisy-.2).abs().max()<=.100001


def test_official_checkpoint_expansion_equals_mean_on_1000_random_inputs():
    torch.set_num_threads(2)
    saved=torch.load(OFFICIAL,map_location='cpu',weights_only=True);expanded=task.expand_rough(saved)
    model=saved['model_state_dict']
    def actor(width):return torch.nn.Sequential(torch.nn.Linear(width,512),torch.nn.ELU(),torch.nn.Linear(512,256),torch.nn.ELU(),torch.nn.Linear(256,128),torch.nn.ELU(),torch.nn.Linear(128,12))
    old,new=actor(235),actor(701)
    old.load_state_dict({k.removeprefix('actor.'):v for k,v in model.items() if k.startswith('actor.')})
    new.load_state_dict({k.removeprefix('mlp.'):v for k,v in expanded['actor_state_dict'].items() if k.startswith('mlp.')})
    torch.manual_seed(20261011);x=torch.randn(1000,701);x[:,235:]*=100
    with torch.no_grad():torch.testing.assert_close(new(x),old(x[:,:235]),atol=1e-5,rtol=1e-5)
    assert torch.count_nonzero(expanded['actor_state_dict']['mlp.0.weight'][:,235:])==0
    assert expanded['critic_state_dict']['mlp.0.weight'].shape==(512,718)
    assert torch.equal(expanded['actor_state_dict']['distribution.std_param'],model['std']) and 'optimizer_state_dict' not in expanded


def test_schedule_progress_stall_arrival_timeout_and_scripted_docking():
    assert [task.alpha(i) for i in (0,200,700,1200,2000)]==[1.,1.,.5,0.,0.] and task.alpha(0,True)==0.
    assert task.alpha(0,level=1)==task.alpha(700,level=8)==0.  # promotion restarts the stage count; the scaffold must not return
    p=task.progress(torch.tensor([2.,2.,2.]),torch.tensor([0.,4.,0.]),.02,torch.tensor([False,False,True]))
    assert p.tolist()==pytest.approx([.6,-1.,0.])
    assert task.stall(torch.tensor([0.,.1,0.]),torch.tensor([1.,1.,.5])).tolist()==[1.,0.,0.]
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
    obs=TensorDict({'policy':torch.randn(2,701),'privileged':torch.randn(2,17)},batch_size=[2])
    env=NS(args=NS(task=task.TASK),device='cpu',cfg={},num_envs=2,num_actions=12,get_observations=lambda:obs)
    runner=wf.runner_for(env);alg=runner.alg
    assert runner.cfg['obs_groups']=={'actor':['policy'],'critic':['policy','privileged']}
    assert alg.storage.observations['policy'].shape[-1]==701 and alg.storage.observations['privileged'].shape[-1]==17
    assert alg.actor.obs_dim==701 and alg.critic.obs_dim==718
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


def test_reward_configuration_and_no_delivery_rewards():
    from loadshift_q.isaac.goal_reach import GoalReachCfg
    from isaaclab.managers import RewardTermCfg
    cfg=GoalReachCfg();weights={n:t.weight for n,t in cfg.rewards.__dict__.items() if isinstance(t,RewardTermCfg)}
    # v5: the +100 of the supported stop is split, 50 at the stop (arrival) and 50 at the settled stance (settled); settle_pose pays the tidy stance per second.
    assert weights==dict(geodesic_progress=4.,arrival=50.,settled=50.,settle_pose=5.,time=-1.,stall=-1.,stop_ready=10.,stance=5.,braking=-5.,failure=-200.,timeout=-50.,lin_vel_z_l2=-2.,ang_vel_xy_l2=-.05,dof_torques_l2=-1e-5,dof_acc_l2=-2.5e-7,action_rate_l2=-.01,cargo_motion=-.05,feet_air_time=.125,undesired_contacts=-1.)
    assert weights['arrival']+weights['settled']==100.  # the sum of the stop bonuses is unchanged
    terms=[n for n,t in cfg.terminations.__dict__.items() if t is not None]
    assert {'arrived','settled','settle_timeout','dwell','base_contact','cargo_lost','time_out'}<=set(terms)
    assert not cfg.bridge_practice and cfg.full_missions_only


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


def test_scripted_docking_after_a_valid_arrival_cannot_cancel_the_delivery_but_stays_on_record(monkeypatch,tmp_path):
    """P0-A (2026-10-11). The design review reproduced it: arrival, 0 deg, cargo kept, then a 10 N belly touch at HFE 0.8 rad (below
    HFE_MIN) latched the docking failure and turned the whole mission into a fall."""
    from loadshift_q.gate_calibration import trial_numeric
    import loadshift_q.promotion_rule as rule
    arrive=dict(arrived=True,arrival_time_s=10.,time_limit_s=24.,time_s=10.,distance=.2,speed=.1,unsafe_body_contact=False,cargo_lost=False,roll_deg=0.,pitch_deg=0.,docking_contract='goal-reach-v1')
    walk={**arrive,'arrived':False,'arrival_time_s':None,'time_s':9.98,'distance':.4,'speed':.5}
    dock={**arrive,'time_s':10.02,'unsafe_body_contact':True}
    trial=dict(docking_contract='goal-reach-v1',scenario={'level':0})
    transport,docking=task.split_transport([walk,arrive,dock])
    assert transport==[walk,arrive] and docking==[dock]
    assert task.phase_outcome(docking)['fall'] and not task.phase_outcome(transport)['fall']
    assert task.numeric_success(trial,[walk,arrive,dock]) and not trial_numeric(trial,[walk,arrive,dock])['safety_failure']
    for bad in ({'unsafe_body_contact':True},{'roll_deg':46.},{'cargo_lost':True}):  # the same events before the arrival still fail it
        rows=[{**walk,**bad},arrive]
        assert not task.numeric_success(trial,rows) and trial_numeric(trial,rows)['safety_failure']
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
    row=dict(level=0,training_sample_kind='full-mission',arrived=True,speed_verified=True,cargo_lost=False,roll_deg=0.,pitch_deg=0.,
             docking_contract=task.CONTRACT,terrain_contract=task.TERRAIN,observation_layout=task.LAYOUT)
    rows=[row,{**row,'docking_contract':'delivery'},{**row,'terrain_contract':'mixed-natural-initial-v4'},
          {**row,'observation_layout':'perceptive-300-v1'},{**row,'unsafe_body_contact':True},{**row,'alpha':.7},{**row,'alpha':0.}]
    run=lineage(tmp_path,{(250,500):rows})
    rates=rule.training_rates(run,500,1,{task.CONTRACT},{task.TERRAIN},{task.LAYOUT})
    assert rates[1]=={'episodes':3,'success':2,'safety':1,'success_rate':2/3,'safety_rate':1/3}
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
    assert task.CONTRACT=='goal-reach-v5' and task.CONTRACTS==('goal-reach-v1','goal-reach-v2','goal-reach-v3','goal-reach-v4','goal-reach-v5')
    assert task.STOP_RADIUS==task.RADIUS==.25  # v4: the model stops anywhere inside the destination circle
    base=dict(arrival_time_s=10.,time_limit_s=24.,distance=.1,unsafe_body_contact=False,cargo_lost=False,roll_deg=0.,pitch_deg=0.,docking_contract=task.CONTRACT)
    walk={**base,'arrived':False,'arrival_time_s':None,'time_s':9.98,'speed':.3,'distance':.4}
    stop={**base,'arrived':True,'time_s':10.,'speed':.02}
    tipped={**stop,'time_s':12.,'roll_deg':60.}  # the script tipped the robot after the stop
    trial=dict(docking_contract=task.CONTRACT,scenario={'level':0})
    assert task.numeric_success(trial,[walk,stop]) and task.numeric_success(trial,[walk,stop,tipped])
    assert not task.numeric_success(trial,[walk,{**stop,'speed':.06}])  # no supported stop
    assert not task.numeric_success(trial,[{**walk,'roll_deg':60.},stop])  # a fall before the stop is the model's
    assert not rule.formal_safety_failure(dict(docking_contract=task.CONTRACT,fall=False,cargo_loss=False,docking_fall=True,max_tilt_deg=3.))
    assert rule.formal_safety_failure(dict(docking_contract=task.CONTRACT,fall=True,cargo_loss=False,docking_fall=False,max_tilt_deg=3.))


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
                              dock=types.SimpleNamespace(phase=torch.tensor([1,1,0,1])),reach_arrived=torch.tensor([False,False,False,True]))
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


def test_v5_contract_constants_and_criteria_entry():
    assert task.CONTRACT=='goal-reach-v5' and 'goal-reach-v5' in task.STOP_CONTRACTS
    assert (task.SETTLE_S,task.SETTLE_HOLD_S,task.SETTLE_OFFSET,task.SETTLED_BONUS,task.SETTLE_POSE_SCALE)==(3.,.5,.12,50.,.25)
    settle=task.CRITERIA['settle']
    assert (settle['max_s'],settle['hold_s'],settle['stance_offset_m_max'])==(task.SETTLE_S,task.SETTLE_HOLD_S,task.SETTLE_OFFSET)
    assert 'never gates' in settle['status'] and task.CRITERIA['gating']['goal_radius_m']==task.RADIUS==.25
    assert task.settle_ready(torch.tensor([True,True,False]),torch.tensor([.12,.121,.0])).tolist()==[True,False,False]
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
        _reach_tick=torch.tensor([-1,100,100,100]),step_dt=.02,stance_now=torch.tensor([.3,0.,.12,.05]),
        termination_manager=NS(get_term=lambda name:torch.zeros(n,dtype=torch.bool)),
        cargo_relative=torch.tensor([[0.,0.,.34]]*n),cfg=NS(cargo_enabled=True,evaluation=False))
    for key,value in over.items():setattr(env,key,value)
    return env


def test_v5_rewards_split_the_stop_bonus_and_pay_the_settle_pose_and_time():
    from loadshift_q.isaac import goal_reach as env_task
    env=settle_reward_env()
    assert env_task.arrival_reward(env).tolist()==pytest.approx([0.,50.,0.,0.]) and env_task.settled_reward(env).tolist()==pytest.approx([0.,0.,0.,50.])  # one-off reward / dt; the weights (50) are in the config test
    assert env_task.settling(env).tolist()==[False,True,True,True]
    pose=env_task.settle_pose(env).tolist()
    assert pose[0]==0. and pose[1]==pytest.approx(1.) and pose[2]==pytest.approx(math.exp(-(.12/.25)**2)) and pose[3]==pytest.approx(math.exp(-(.05/.25)**2))
    assert env_task.time_cost(env).tolist()==[1.,1.,1.,1.]  # -1/s before the stop and through the step that ends the settle phase
    env.episode_length_buf=torch.tensor([100,100,110,125])
    assert env_task.time_cost(env).tolist()==[1.,1.,1.,0.] and env_task.settle_pose(env)[3]==0. and env_task.settled_reward(env)[3]==0.
    env=settle_reward_env(termination_manager=NS(get_term=lambda name:torch.tensor([False,False,False,True])))
    assert env_task.settled_reward(env)[3]==0.  # a fall in the settle phase pays no bonus (the failure term -200 pays instead)


def test_v5_training_terminations_follow_the_settle_phase_and_the_evaluation_waits_for_the_scripted_lowering():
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
        cfg=NS(evaluation=False),stance_now=torch.tensor([.10,.13,.10,.10]),settle_stance_offset=torch.full((n,),float('nan')))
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
        cfg=NS(evaluation=False),stance_now=torch.tensor([.05]),settle_stance_offset=torch.full((1,),float('nan')))
    judged=dict(distance=torch.tensor([.1]),speed=torch.tensor([.0]),tilt=torch.tensor([1.]),feet_supported=torch.tensor([2]),stop_radius=task.STOP_RADIUS)
    for step in range(1,60):
        env.episode_length_buf=torch.tensor([step]);assert not GoalReachEnv._settle_step(env,judged,torch.ones(1,dtype=torch.bool)).any()


def test_training_episode_runs_the_settle_phase_and_pays_the_stop_bonus_once_in_two_parts():
    from loadshift_q.isaac import goal_reach as env_task
    from loadshift_q.isaac.goal_reach import GoalReachEnv
    def episode(offset):
        env=settle_reward_env(settle=task.SettleState(1,'cpu',.02),reach_arrived=torch.tensor([True]),_reach_tick=torch.tensor([100]),stance_now=torch.tensor([offset]),
            settle_stance_offset=torch.full((1,),float('nan')),cfg=NS(cargo_enabled=True,evaluation=False),
            termination_manager=NS(get_term=lambda name:torch.zeros(1,dtype=torch.bool)),cargo_relative=torch.tensor([[0.,0.,.34]]),
            _command=lambda:None,dock=NS(phase=torch.tensor([2])))
        judged=dict(distance=torch.tensor([.1]),speed=torch.tensor([.0]),tilt=torch.tensor([1.]),feet_supported=torch.tensor([4]),stop_radius=task.STOP_RADIUS)
        total=dict(arrival=0.,settled=0.,pose=0.,time=0.)
        for tick in range(100,400):
            env.episode_length_buf=torch.tensor([tick])
            GoalReachEnv._settle_step(env,judged,torch.ones(1,dtype=torch.bool))
            total['arrival']+=float(env_task.arrival_reward(env))*50*.02;total['settled']+=float(env_task.settled_reward(env))*50*.02
            total['pose']+=float(env_task.settle_pose(env))*5*.02;total['time']+=float(env_task.time_cost(env))*-1*.02
            if bool(env_task.reached(env)):return tick,env.settle.settled.item(),total
    tick,settled,total=episode(.06)  # tidy at the stop: settled 24 steps after the stop step, 50 + 50 in total
    assert (tick,settled)==(124,True) and total['arrival']==pytest.approx(50.) and total['settled']==pytest.approx(50.)
    assert total['pose']==pytest.approx(25*5*.02*math.exp(-(.06/.25)**2)) and total['time']==pytest.approx(-25*.02)
    tick,settled,total=episode(.30)  # stays mid-stride: ends 3 s after the stop with the first 50 only (not a failure)
    assert (tick,settled)==(250,False) and total['arrival']==pytest.approx(50.) and total['settled']==0.
    assert total['time']==pytest.approx(-151*.02) and total['pose']==pytest.approx(151*5*.02*math.exp(-(.30/.25)**2))


def test_settle_snapshot_fields_of_a_row():
    from loadshift_q.isaac.goal_reach import GoalReachEnv
    settle=task.SettleState(2,'cpu',.02)
    settle.settled=torch.tensor([False,True]);settle.settled_tick=torch.tensor([-1,124]);settle.over=torch.tensor([False,True]);settle.hold=torch.tensor([3,25])
    settle.started=torch.tensor([False,True]);settle.start_tick=torch.tensor([-1,125])
    env=NS(settle=settle,step_dt=.02,stance_now=torch.tensor([.31,.09]),scripted_step=torch.tensor([False,True]),_reach_tick=torch.tensor([-1,100]),
        episode_length_buf=torch.tensor([50,130]),settle_stance_offset=torch.tensor([float('nan'),.09]))
    before,after=GoalReachEnv._settle_snapshot(env,0),GoalReachEnv._settle_snapshot(env,1)
    assert before==dict(stance_offset_m=.31,settle_hold_s=.06,settled=False,settle_over=False,scripted_action=False,settle_s=None,settle_time_s=None,
                        settle_stance_offset_m=None,docking_start_time_s=None)
    assert after['settled'] is True and after['scripted_action'] is True and after['settle_over'] is True
    assert after['settle_time_s']==pytest.approx(.48) and after['settle_s']==pytest.approx(.6) and after['settle_hold_s']==pytest.approx(.5)
    assert after['settle_stance_offset_m']==pytest.approx(.09) and after['docking_start_time_s']==pytest.approx(2.5)


def test_formal_mission_applies_the_scripted_lowering_only_after_the_settle_phase(monkeypatch):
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
        observation_manager=NS(compute=lambda:{}),_lowering_action=lambda:pytest.fail('no world has ended its settle phase'))
    env_task.GoalReachEnv.step(env,torch.ones(2,12))  # settle phase running (or not started): the policy's action goes through
    assert seen['action'].eq(1.).all() and not env.scripted_step.any()
    settle.started=torch.tensor([False,True]);env._lowering_action=lambda:torch.full((2,12),7.)
    env_task.GoalReachEnv.step(env,torch.ones(2,12))
    assert seen['action'][0].eq(1.).all() and seen['action'][1].eq(7.).all() and env.scripted_step.tolist()==[False,True]


def test_v5_phase_split_keeps_settle_falls_out_of_the_scripted_docking_and_out_of_the_success_rule():
    import loadshift_q.promotion_rule as rule
    base=dict(arrival_time_s=10.,time_limit_s=24.,distance=.1,unsafe_body_contact=False,cargo_lost=False,roll_deg=0.,pitch_deg=0.,docking_contract=task.CONTRACT,
              scripted_action=False,settled=False)
    walk={**base,'arrived':False,'arrival_time_s':None,'time_s':9.98,'speed':.3,'distance':.4}
    stop={**base,'arrived':True,'time_s':10.,'speed':.02}
    tidy=[{**stop,'time_s':10.+.02*i,'stance_offset_m':.2-.01*i} for i in range(1,4)]
    settled={**stop,'time_s':10.1,'settled':True,'settle_time_s':.1,'settle_stance_offset_m':.1,'stop_stance_offset_m':.3}
    lowering=[{**settled,'time_s':10.2+.02*i,'scripted_action':True} for i in range(3)]
    transport,settle,docking=task.split_phases([walk,stop,*tidy,settled,*lowering])
    assert transport==[walk,stop] and settle==[*tidy,settled] and docking==lowering
    summary=task.settle_summary([walk,stop,*tidy,settled,*lowering])
    assert summary==dict(settled=True,settle_time_s=.1,stop_stance_offset_m=.3,settle_stance_offset_m=.1,settle_rows=4,settle_fall=False,settle_cargo_loss=False)
    legacy=[{k:v for k,v in r.items() if k!='scripted_action'} for r in (walk,stop,*tidy)]  # goal-reach-v4 rows: no settle phase
    assert task.split_phases(legacy)[1]==[] and task.split_phases(legacy)[2]==legacy[2:]
    fell=[{**tidy[0],'unsafe_body_contact':True,'roll_deg':60.}]  # the policy fell while settling: the lowering never started
    transport,settle,docking=task.split_phases([walk,stop,*fell])
    assert docking==[] and settle==fell and task.phase_outcome(settle)['fall']
    assert task.settle_summary([walk,stop,*fell])['settle_fall'] is True and task.settle_summary([walk,stop,*fell])['settled'] is False
    trial=dict(docking_contract=task.CONTRACT,scenario={'level':0})
    assert task.numeric_success(trial,[walk,stop,*fell])  # the success rule is v4's: only a fall before the stop gates
    assert not task.numeric_success(trial,[{**walk,'roll_deg':60.},stop,*tidy])
    assert not rule.formal_safety_failure(dict(docking_contract=task.CONTRACT,fall=False,cargo_loss=False,docking_fall=False,max_tilt_deg=3.,settle_fall=True))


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
