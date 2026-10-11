"""Read cached native state for diagnostic attribution; never evaluate a reward or update physics."""
import math

def _tensor(value):
    return getattr(value,'torch',value)

def _row(value,index):
    value=_tensor(value)
    return value[index].detach().cpu().tolist()

def collect_balance(env, policy_action=None, policy_observation=None, index=0):
    robot=env.scene['robot'];data=robot.data
    action=env.action_manager.get_term('joint_pos')
    names=list(action._joint_names)
    ids=action._joint_ids
    result={'joint_names':list(robot.joint_names),'action_joint_names':names,
            'joint_position_rad':_row(data.joint_pos,index),
            'joint_velocity_rad_s':_row(data.joint_vel,index),
            'processed_joint_target_rad':_row(action.processed_actions,index),
            'processed_action_joint_ids':list(range(len(names))) if isinstance(ids,slice) else [int(i) for i in ids],
            'action_raw_received':_row(action.raw_actions,index),
            'action_clip_config':action.cfg.clip,
            'action_scale':action.cfg.scale,
            'reward_terms_source':'cached RewardManager._step_reward, weighted rate; step contribution = rate * control_dt; no reward re-evaluation',
            'balance_diagnostic_only':True}
    if policy_action is not None:
        result['policy_action_before_wrapper_clip']=_row(policy_action,index)
        result['wrapper_clip_changed_action']=any(abs(a-b)>1e-7 for a,b in zip(result['policy_action_before_wrapper_clip'],result['action_raw_received']))
    if policy_observation is not None:
        # runner_for disables observation normalization; code/runtime metadata verifies this separately.
        result['policy_observation_raw']=_row(policy_observation['policy'],index)
    if action.cfg.clip is not None:
        # The processed target includes an offset: compare exact affine output below, not the raw action amplitude.
        affine=action.raw_actions*action._scale+action._offset
        result['action_clip_saturation_by_joint']=_row((affine-action.processed_actions).abs()>1e-7,index)
    else:result['action_clip_saturation_by_joint']=None
    if hasattr(data,'soft_joint_pos_limits'):
        limits=_tensor(data.soft_joint_pos_limits)[index]
        selected=limits[ids]
        target=action.processed_actions[index]
        result['joint_soft_limits_rad']=limits.detach().cpu().tolist()
        result['target_outside_soft_limit']=( (target<selected[:,0]) | (target>selected[:,1]) ).detach().cpu().tolist()
    for key in ('applied_torque','computed_torque','joint_pos_target','joint_effort_target'):
        if hasattr(data,key):result[key]=_row(getattr(data,key),index)
    sensor=env.scene['contact_forces']
    foot_ids=env.foot_sensor_ids
    force=_tensor(sensor.data.net_normal_forces_w)[index,foot_ids]
    body_names=list(sensor.body_names)
    foot_names=[body_names[i] for i in foot_ids]
    force_list=force.detach().cpu().tolist()
    result['foot_names']=foot_names
    result['foot_normal_force_world_n']=dict(zip(foot_names,force_list))
    magnitude=[math.sqrt(sum(v*v for v in f)) for f in force_list]
    result['foot_normal_force_magnitude_n']=dict(zip(foot_names,magnitude))
    result['feet_supported_mask_gt1n']=dict(zip(foot_names,[f>1. for f in magnitude]))
    left=[i for i,n in enumerate(foot_names) if n.startswith(('LF','LH'))]
    right=[i for i,n in enumerate(foot_names) if n.startswith(('RF','RH'))]
    result['left_foot_upward_force_n']=sum(force_list[i][2] for i in left)
    result['right_foot_upward_force_n']=sum(force_list[i][2] for i in right)
    result['left_right_force_difference_n']=result['left_foot_upward_force_n']-result['right_foot_upward_force_n']
    # Sensor normals are actual measured contact forces, not an inferred payload mass distribution.
    result['cargo_relative_body_m']=env.cargo_relative[index].detach().cpu().tolist()
    rewards=env.reward_manager
    rates=_row(rewards._step_reward,index)
    result['reward_weighted_rate']=dict(zip(rewards._term_names,rates))
    result['reward_step_contribution']=dict(zip(rewards._term_names,[v*env.step_dt for v in rates]))
    result['reward_weight_by_term']={name:cfg.weight for name,cfg in zip(rewards._term_names,rewards._term_cfgs)}
    result['reward_cached_total']=float(rewards._reward_buf[index])
    return result
