"""Actual production imports and memory-only reward rescore of immutable READY paths.

No simulator/env is constructed. All tensors and real docking/clock/command methods
operate on CPU mocks. Counterfactual constant-state tails are explicitly synthetic.
"""
from __future__ import annotations
import ast
import copy
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import textwrap
from types import SimpleNamespace as NS
from datetime import datetime,timezone

WORKSPACE=Path(__file__).parent
REPO=Path(r'C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q')
sys.path.insert(0,str(REPO/'src'))
import analyze_heading_diagnostics as h

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU child must hide CUDA before imports'
    import warp as wp
    wp.config.kernel_cache_dir=str(WORKSPACE/'warp-cache')
    import torch
    from loadshift_q.isaac import delivery as actual
    from loadshift_q.isaac.rsl_rl_cfg import LoadShiftQPPORunnerCfg
    from loadshift_q.docking import BatchedDockingState
    from loadshift_q.mission_speed import ApproachClock
    assert not torch.cuda.is_initialized()
    source=Path(inspect.getfile(actual));before_sha=h.digest(source)
    cfg=actual.DeliveryCfg();ppo=LoadShiftQPPORunnerCfg()
    gamma=float(ppo.algorithm.gamma);weight=float(cfg.rewards.docking_progress.weight)
    old='2.*(env.dock.phase==3)';new='2.*((env.dock.phase==3)|(env.dock.phase==4))'
    function_source=textwrap.dedent(inspect.getsource(actual.docking_progress))
    assert function_source.count(old)==1 and new not in function_source,'Expected current, unapplied hold source'
    candidate_source=function_source.replace(old,new,1)
    namespace=dict(actual.docking_progress.__globals__)
    exec(compile(ast.parse(candidate_source),'<memory-only-hold-one-expression>','exec'),namespace)
    candidate=namespace['docking_progress']
    assert candidate_source.replace(new,old,1)==function_source
    all_source=source.read_text(encoding='utf-8')
    def without_reward(text):
        tree=ast.parse(text);tree.body=[n for n in tree.body if not(isinstance(n,ast.FunctionDef) and n.name=='docking_progress')]
        return ast.dump(tree,include_attributes=False)
    assert without_reward(all_source)==without_reward(all_source.replace(old,new,1))
    tensor=lambda value:torch.tensor(value,dtype=torch.float32)
    proxy=lambda value:NS(torch=value)
    root=h.DEFAULT_RUN.parent
    sources=[('baseline',root/'lower-pair-baseline-20261002-1555'/'lower-centered'),
             ('lower-fixed',root/'lower-pair-lower-fixed-20261002-1603'/'lower-centered')]
    report=dict(kind='actual-production-import-memory-candidate-CPU-replay',generated_at=datetime.now(timezone.utc).isoformat(),
        actual_source_file=str(source),actual_source_sha256=before_sha,
        actual_imported_function_module=actual.docking_progress.__module__,actual_imported_function_file=inspect.getfile(actual.docking_progress),
        candidate_expression=dict(before=old,after=new),candidate_one_expression_in_memory_only=True,
        success_command_cfg_termination_ast_unchanged=True,gamma=gamma,lam=float(ppo.algorithm.lam),
        weight=weight,actual_terminal_arrived_weight=float(cfg.rewards.arrived.weight),
        actual_terminal_failure_weight=float(cfg.rewards.delivery_failure.weight),
        model_scope='Actual all cached diagnostic terms with independently recomputed actual docking/terminal terms; not measured production training rewards.',
        original_ready_sha256=h.verify_ready(h.ORIGINAL)['ready_sha256'],cases={},
        formal_success_eligible=False,production_source_written=False,simulator_constructed=False)

    for label,folder in sources:
        ready=h.verify_ready(folder);assert ready
        initial=h.read(folder/'initial.json')['snapshot'];rows=h.read(folder/'timeseries.json')
        effective=h.read(folder/'effective-config.json');dt=effective['control_dt'];assert dt==.02
        assert all(r['formal_success_eligible'] is False for r in rows)
        names=initial['joint_names'];fold_ids=[i for i,n in enumerate(names) if n.endswith(('HFE','KFE'))]
        patterns=effective['robot_initial_state']['joint_pos']
        assert patterns==cfg.scene.robot.init_state.joint_pos
        defaults=[]
        for name in names:
            matched=[value for pattern,value in patterns.items() if re.fullmatch(pattern,name)]
            assert len(matched)==1;defaults.append(matched[0])
        default=tensor([defaults]);assert torch.equal(default,tensor([initial['joint_position_rad']]))
        for name,w in rows[0]['reward_weight_by_term'].items():assert float(getattr(cfg.rewards,name).weight)==w

        def sample(row,previous):
            s=dict(distance=tensor([row['distance']]),goal=tensor([row['goal']]),speed=tensor([row['speed']]),
                belly_bottom_position=tensor([row['belly_bottom_position']]),belly_clearance_m=tensor([row['belly_clearance_m']]),
                linear_speed=tensor([row['linear_speed']]),previous_linear_speed=tensor([previous['linear_speed']]),
                angular_speed=tensor([row['angular_speed']]),tilt=tensor([max(abs(row['roll_deg']),abs(row['pitch_deg']))]),
                body_contact=torch.tensor([row['body_contact']]),belly_force_n=tensor([row['belly_force_n']]),
                point=tensor([[float('nan')]*3]),recent=torch.tensor([False]),recent_point=tensor([[float('nan')]*3]),
                feet_supported=torch.tensor([row['feet_supported']]),
                min_hfe_abs=tensor([row['min_hfe_abs']]),min_kfe_abs=tensor([row['min_kfe_abs']]),
                cargo_lost=torch.tensor([row['cargo_lost']]))
            assert row['belly_force_n']==0.,'This replay must explicitly model recent contact if contact occurs'
            return s

        def environment(stop_time):
            dock=BatchedDockingState(1,'cpu');dock.phase[:]=2
            clock=ApproachClock(1,'cpu');clock.time_s[:]=stop_time
            data=NS(default_joint_pos=proxy(default),joint_pos=proxy(tensor([initial['joint_position_rad']])),
                root_link_pos_w=proxy(tensor([initial['position']])),root_link_quat_w=proxy(tensor([initial['root_quaternion_xyzw']])),
                root_lin_vel_w=proxy(tensor([initial['linear_velocity_w']])),root_ang_vel_w=proxy(tensor([initial['angular_velocity_w']])))
            cmd=NS(vel_command_b=torch.zeros(1,3));env=NS(cfg=cfg,scene={'robot':NS(data=data)},fold_ids=fold_ids,
                goal_ground=torch.zeros(1),goal=tensor([initial['goal']]),dock=dock,approach=clock,step_dt=dt,
                episode_length_buf=torch.zeros(1,dtype=torch.long),_arrival_tick=torch.full((1,),-1,dtype=torch.long),
                arrival_steps=torch.zeros(1,dtype=torch.long),previous_linear_speed=torch.zeros(1),
                command_manager=NS(get_term=lambda _:cmd),rough_waiting=torch.zeros(1,dtype=torch.bool),
                cargo_relative=tensor([initial['cargo_relative']]),cargo_relative_velocity=tensor([initial['cargo_relative_velocity']]),
                num_envs=1,device='cpu',action_manager=NS(action=torch.zeros(1,12)),
                max_episode_length=int(round(24./dt)),epoch_offset=int(round(stop_time/dt)))
            env._measure_dock=lambda:env.dock_sample
            env._command=lambda:actual.DeliveryEnv._command(env)
            env.termination_manager=NS(get_term=lambda _:env.dock.failed)
            env.previous_dock_potential=actual.dock_potential(env).clone()
            return env,cmd

        def update_physical(env,row,previous,index):
            data=env.scene['robot'].data
            # The previous potential is computed from the preceding independent physical state.
            env.previous_dock_potential=actual.dock_potential(env).clone()
            data.joint_pos.torch=tensor([row['joint_position_rad']])
            data.root_link_pos_w.torch=tensor([row['position']]);data.root_link_quat_w.torch=tensor([row['root_quaternion_xyzw']])
            data.root_lin_vel_w.torch=tensor([row['linear_velocity_w']]);data.root_ang_vel_w.torch=tensor([row['angular_velocity_w']])
            env.cargo_relative=tensor([row['cargo_relative']]);env.cargo_relative_velocity=tensor([row['cargo_relative_velocity']])
            env.action_manager.action=tensor([row['action_raw_received']]);env.teacher_actions=torch.full((1,12),13.)
            env.dock_sample=sample(row,previous);env.episode_length_buf[:]=env.epoch_offset+index
            env._command()

        def terms(env,row,function):
            weights=row['reward_weight_by_term'];out=dict(row['reward_step_contribution'])
            out['docking_progress']=float(function(env)[0])*weights['docking_progress']*dt
            out['arrived']=float(actual.arrival_reward(env)[0])*weights['arrived']*dt
            out['delivery_failure']=float(actual.failure_reward(env)[0])*weights['delivery_failure']*dt
            out['gait_anchor']=float(actual.gait_anchor(env)[0])*weights['gait_anchor']*dt
            assert out['gait_anchor']==0.,'Selected lower path must make the actual teacher gate zero'
            return out

        old_env,old_cmd=environment(7.5);new_env,new_cmd=environment(7.5);previous=initial;replay=[]
        for index,row in enumerate(rows,1):
            update_physical(old_env,row,previous,index);update_physical(new_env,row,previous,index)
            assert h.PHASES[int(old_env.dock.phase[0])]==row['dock_phase'],'Actual command/state replay does not reproduce saved phase'
            before={k:v.clone() for k,v in vars(new_env.dock).items()}
            a=terms(old_env,row,actual.docking_progress);b=terms(new_env,row,candidate)
            assert all(torch.equal(value,getattr(new_env.dock,key)) for key,value in before.items())
            assert torch.equal(old_env.dock.phase,new_env.dock.phase) and torch.equal(old_env.arrival_steps,new_env.arrival_steps)
            assert bool(actual.arrived(old_env)[0])==bool(actual.arrived(new_env)[0])==row['arrived']
            replay.append(dict(step=index,time_s=row['time_s'],phase=row['dock_phase'],old_terms=a,candidate_terms=b,
                old_total=sum(a.values()),candidate_total=sum(b.values()),cached_total=row['reward_cached_total'],
                old_docking_rate=a['docking_progress']/dt,candidate_docking_rate=b['docking_progress']/dt,
                cached_docking_rate=row['reward_weighted_rate']['docking_progress'],
                independent_previous_potential=float(old_env.previous_dock_potential[0]),independent_current_potential=float(actual.dock_potential(old_env)[0]),
                success_unchanged=True,teacher_term_gate_zero=True))
            previous=row
        discounted=lambda values:sum(gamma**i*x for i,x in enumerate(values))
        late_env,late_cmd=environment(11.5);previous=initial;late_old=[];late_new=[]
        for index,row in enumerate(rows,1):
            update_physical(late_env,row,previous,index);previous=row
            a=terms(late_env,row,actual.docking_progress);b=terms(late_env,row,candidate)
            assert a['arrived']==b['arrived']==0.
            late_old.append(sum(a.values()));late_new.append(sum(b.values()))
        assert int(late_env.dock.phase[0])==4 and not bool(actual.arrived(late_env)[0])
        # Constant observed final valid state: a declared synthetic tail, not a new physical rollout.
        tail_steps=max(0,int(round((24.-11.5-len(rows)*dt)/dt)))
        tail_old=[];tail_new=[];last=rows[-1]
        for offset in range(1,tail_steps+1):
            update_physical(late_env,last,last,len(rows)+offset)
            a=terms(late_env,last,actual.docking_progress);b=terms(late_env,last,candidate)
            assert a['arrived']==b['arrived']==0. and int(late_env.dock.phase[0])==4
            tail_old.append(sum(a.values()));tail_new.append(sum(b.values()))
        assert bool(cfg.terminations.time_out.func(late_env)[0]) and effective['full_cfg']['is_finite_horizon'] is True

        def scenario(sequence,*,stop_time=7.5,repeat_last=True):
            env,cmd=environment(stop_time);previous=initial;scored=[]
            budget=int(round((24.-stop_time)/dt))
            for index in range(1,budget+1):
                row=sequence[index-1] if index<=len(sequence) else sequence[-1]
                update_physical(env,row,previous,index);previous=row
                a=terms(env,row,actual.docking_progress);b=terms(env,row,candidate)
                arrived=bool(actual.arrived(env)[0]);failed=bool(actual.delivery_failure(env)[0]);timeout=bool(cfg.terminations.time_out.func(env)[0])
                scored.append(dict(step=index,absolute_time_s=float(env.episode_length_buf[0])*dt,
                    measured_pose_row=row['diagnostic_step'],phase=h.PHASES[int(env.dock.phase[0])],held_s=float(env.dock.held_s[0]),
                    old_terms=a,candidate_terms=b,old_total=sum(a.values()),candidate_total=sum(b.values()),
                    arrived=arrived,failed=failed,timeout=timeout,terminated=arrived or failed or timeout))
                if scored[-1]['terminated']:break
            assert scored[-1]['terminated']
            return dict(steps=len(scored),termination=scored[-1],
                old_discounted=discounted([r['old_total'] for r in scored]),candidate_discounted=discounted([r['candidate_total'] for r in scored]),
                old_undiscounted=sum(r['old_total'] for r in scored),candidate_undiscounted=sum(r['candidate_total'] for r in scored),
                per_term_old_undiscounted={name:sum(r['old_terms'][name] for r in scored) for name in scored[0]['old_terms']},
                per_term_candidate_undiscounted={name:sum(r['candidate_terms'][name] for r in scored) for name in scored[0]['candidate_terms']},
                per_term_old_discounted={name:discounted([r['old_terms'][name] for r in scored]) for name in scored[0]['old_terms']},
                per_term_candidate_discounted={name:discounted([r['candidate_terms'][name] for r in scored]) for name in scored[0]['candidate_terms']},
                samples=scored,scope='Synthetic sequence/repetition of saved physical samples, actual state-machine/command/terminal and reward function calls; other cached terms held to the selected samples. Not new measured dynamics.')

        first_hold=next(i for i,r in enumerate(rows) if r['dock_phase']=='hold')
        invalid_before=rows[first_hold-1]
        actual_reset=next(r for i,r in enumerate(rows) if i and rows[i-1]['dock_phase']=='hold' and r['dock_phase']=='lower')
        mid=first_hold+min(8,next(i for i,r in enumerate(rows[first_hold:],first_hold) if r['dock_phase']=='lower')-first_hold-1)
        before_delay=rows[:first_hold]+[invalid_before]*50+rows[first_hold:]
        mid_delay=rows[:mid+1]+[actual_reset]*50+rows[mid+1:]
        mid_stall=rows[:mid+1]+[actual_reset]
        failure=copy.deepcopy(rows[0]);failure['body_contact']=True;failure['unsafe_body_contact']=True
        scenarios=dict(on_time=scenario(rows),late_valid_completion=scenario(rows,stop_time=11.5),
            before_phase3_delay_1s=scenario(before_delay),mid_phase3_reset_delay_1s=scenario(mid_delay),
            before_phase3_invalid_stall_to_timeout=scenario(rows[:first_hold]+[invalid_before]),
            mid_phase3_invalid_reset_stall_to_timeout=scenario(mid_stall),
            lower_idle_unfolded_to_timeout=scenario([rows[0]]),failure_immediate_unsafe=scenario([failure]))
        assert scenarios['mid_phase3_reset_delay_1s']['samples'][mid+1]['phase']=='lower'
        assert scenarios['mid_phase3_reset_delay_1s']['samples'][mid+1]['held_s']==0.
        assert scenarios['failure_immediate_unsafe']['termination']['failed']
        assert scenarios['lower_idle_unfolded_to_timeout']['termination']['timeout']
        on_time_return=scenarios['on_time']['candidate_discounted']
        ranking={name:case['candidate_discounted']<on_time_return for name,case in scenarios.items() if name!='on_time'}
        rates={phase:{name:h.stats(r[name] for r in replay if r['phase']==phase) for name in ('old_docking_rate','candidate_docking_rate','cached_docking_rate')}
            for phase in ('lower','hold','done')}
        result=dict(readiness={k:v for k,v in ready.items() if k!='marker'},observed_rows=len(rows),observed_duration_s=len(rows)*dt,
            trace_sha256=h.digest(folder/'timeseries.json'),independent_default_joint_source=patterns,defaults_match_reset_exact=True,
            default_joint_position_rad=defaults,potential_formula_source='actual imported dock_potential(default regex*3.6, recorded joint/root, flat goal_ground0)',
            cached_reward_used_to_infer_potential=False,phase_rates=rates,
            old_cached_docking_rate_residual=h.stats(abs(r['old_docking_rate']-r['cached_docking_rate']) for r in replay),
            old_cached_total_residual=h.stats(abs(r['old_total']-r['cached_total']) for r in replay),
            success_phase_clock_arrival_failure_unchanged=True,actual_teacher_gate_zero_all_rows=True,
            requested_scenarios=scenarios,controlled_same_path_on_time_strictly_preferred=ranking,
            controlled_rank_pass=all(ranking.values()),actual_finite_horizon_cfg=True,actual_timeout_method_reached=True,
            on_time_actual_posepath=dict(first_supported_stop_counterfactual_s=7.5,terminal_at_s=7.5+len(rows)*dt,
                old_undiscounted=sum(r['old_total'] for r in replay),candidate_undiscounted=sum(r['candidate_total'] for r in replay),
                old_discounted_from_lower=discounted([r['old_total'] for r in replay]),candidate_discounted_from_lower=discounted([r['candidate_total'] for r in replay])),
            late_valid_constant_tail=dict(first_supported_stop_counterfactual_s=11.5,observed_pose_completion_at_s=11.5+len(rows)*dt,
                synthetic_tail_steps=tail_steps,horizon_s=24.,terminal_eligibility_old=False,terminal_eligibility_candidate=False,
                old_discounted_from_lower=discounted(late_old+tail_old),candidate_discounted_from_lower=discounted(late_new+tail_new),
                old_undiscounted=sum(late_old+tail_old),candidate_undiscounted=sum(late_new+tail_new),
                scope='Same saved posepath with explicit clock intervention, then constant observed valid state. Tail is synthetic, not measured dynamics.'),
            replay=replay)
        report['cases'][label]=result
    assert h.digest(source)==before_sha
    report.update(cuda_initialized=torch.cuda.is_initialized(),source_sha_unchanged_after_replay=True,
        full_episode_approach_training_reward_measured=False,timeout_critic_tensor_measured=False,
        timeout_critic_bootstrap_source_audited=True,
        timeout_audit_reference=dict(path=str(WORKSPACE/'hold-return-bounds.json'),
            sha256=h.digest(WORKSPACE/'hold-return-bounds.json'),
            actual_finite_horizon=True,effective_successor_value_and_gae_contribution=0.,
            critic_tensor_itself_not_asserted_zero=True),
        controlled_rank_pass=all(case['controlled_rank_pass'] for case in report['cases'].values()),
        adoption=('PASS: controlled same-prefix/posepath requested rankings; no global optimality claim.'
            if all(case['controlled_rank_pass'] for case in report['cases'].values())
            else 'BLOCK: at least one requested controlled ranking is reversed.'),
        conservative_bounds=dict(extension_only_infinite_discounted_upper=16.*.02/(1.-gamma),
            all_noncompletion_lower_hold_discounted_upper=47.,assumptions='phase>=2, commandXY<=.04, no positive feet_air_time, positive tracking<=1.5/s, potential in[0,2], remaining terms nonpositive; rewards only, not critic bootstrap'))
    h.write_json(WORKSPACE/'hold-objective-replay.json',report)
    lines=['# Hold objective CPU replay','',
        '현재 production 함수의 실제 import와 namespace에서 한 식만 바꾼 메모리 후보를 호출했다. 소스·GPU·가중치는 변경하지 않았다. 실제 default joint regex, 저장된 joint/root, 직전 물리행으로 potential을 계산했으며 reward cache로 역추정하지 않았다.','',
        '전체 weighted cached 항 중 docking·arrival·failure·gait는 actual 함수로 다시 계산했다. 나머지는 동일한 실제 저장 항을 보존했다. 선택 궤적은 전부 phase>=2라 actual teacher gate0이며, production 접근 학습 total reward의 실측은 아니다.','',
        '| saved path | old on-time DG | candidate on-time DG | old late + synthetic tail DG | candidate late + synthetic tail DG | max docking cached residual per s |',
        '|---|---:|---:|---:|---:|---:|']
    for label,c in report['cases'].items():
        a=c['on_time_actual_posepath'];b=c['late_valid_constant_tail']
        lines.append(f"| {label} | {a['old_discounted_from_lower']:.6f} | {a['candidate_discounted_from_lower']:.6f} | {b['old_discounted_from_lower']:.6f} | {b['candidate_discounted_from_lower']:.6f} | {c['old_cached_docking_rate_residual']['max']:.6g} |")
    lines+=['','| path / requested scenario | old DG | candidate DG | terminal arrived / failure / timeout |', '|---|---:|---:|---|']
    for label,c in report['cases'].items():
        for name,s in c['requested_scenarios'].items():
            t=s['termination'];lines.append(f"| {label}/{name} | {s['old_discounted']:.6f} | {s['candidate_discounted']:.6f} | {t['arrived']} / {t['failed']} / {t['timeout']} |")
    lines+=['','DG는 실제 PPO gamma=.99를 사용한 보상 할인 합이다. 7.5/11.5초 clock은 비교용 명시적 개입이고, delay/late 이후 반복 샘플은 합성 유지다. 모든20개 cached 항의 full sum을 보존하며 docking·terminal·gait는 actual 함수로 재평가했다. formal 성공률·새 물리 실측으로 집계하지 않는다.',
        'Actual DockingState·ApproachClock·DeliveryEnv._command·arrived/failure 판정을 재생하여 성공 상태가 보상 식과 무관하게 동일한지 확인했다. phase2/3은 보상 변화가 없고 phase4만 +16/s다.',
        '무기한 phase3 유지는 actual state machine에서 가능하지 않다. 위 mid-delay/stall은 실제 관측된 invalid sample로 held를0으로 되돌려 phase2로 reset한 뒤 평가했다. 물리적 반복 동역학은 실측하지 않았으므로 그 범위와 conservative 상한47을 함께 유지한다.',
        '동일 common approach prefix의 teacher 및 다른 모든 보상은 분기 순위에서 상쇄된다. 서로 다른 전체 물리 경로의 전역 최적성은 이번 요청 범위가 아니다. 현재 finite horizon=true이고 actual timeout 메서드에서24초 종료를 확인했다. RSL wrapper/PPO의 종료 뒤 유효 value contribution0 근거는 hold-return-bounds timeout 감사에 있다. Controlled 조건의 통과 여부는 JSON controlled_rank_pass에 기록하며 production 적용은 부모 검토 후 수행한다.']
    (WORKSPACE/'hold-objective-replay.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('actual_source_sha256','gamma','cuda_initialized','source_sha_unchanged_after_replay','adoption')},indent=2))

if __name__=='__main__':main()
