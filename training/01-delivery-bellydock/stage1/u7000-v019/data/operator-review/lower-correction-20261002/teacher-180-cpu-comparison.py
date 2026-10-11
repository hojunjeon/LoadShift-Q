"""Frozen diagnostic actions vs exact live official-teacher adapter, CPU only.

Runs no physics, optimization, policy rollout, simulator, or external command.
The derived anchor is an estimate on saved diagnostic states, never a training measurement.
CUDA visibility and the native CPU-import cache are set only by the outer child invocation.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib
import json
import math
import os
import statistics
import sys

REPO = Path(r"C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q")
OUT = Path(__file__).resolve().parent
CASE = REPO / "runs/delivery/20261001-143859/diagnostics/heading-7000-baseline-20261002-1527/heading-180"
TEACHER = REPO / "assets/pretrained/anymal-c-flat-official.pt"
assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Mask CUDA only in the CPU child invocation"
assert os.environ.get("WARP_CACHE_PATH"), "Set a permitted temporary CPU-import cache externally"
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

trace_path = CASE / "timeseries.json"
input_hashes = {"timeseries.json": sha(trace_path), "official_teacher.pt": sha(TEACHER)}
rows = json.loads(trace_path.read_text(encoding="utf-8"))
assert len(rows) == 400
assert all(len(r["policy_observation_actor_raw_concat"]) == 49 for r in rows)
assert all(r["dock_phase"] == "approach" for r in rows)
assert all(r["reward_weighted_rate"]["gait_anchor"] == 0 for r in rows)

import torch
from tensordict import TensorDict
from delivery_workflow import runner_for, load_policy

torch.set_num_threads(8)
obs = torch.tensor([r["policy_observation_actor_raw_concat"] for r in rows], dtype=torch.float32, device="cpu")
student = torch.tensor([r["policy_action_before_wrapper_clip"] for r in rows], dtype=torch.float32, device="cpu")
received = torch.tensor([r["action_raw_received"] for r in rows], dtype=torch.float32, device="cpu")
assert torch.equal(student, received)
assert all(r["policy_observation_actor_raw_concat"] == r["policy_observation_actor_normalized"] for r in rows)
assert all(r["policy_command_b"] == r["policy_observation_actor_raw_concat"][9:12] for r in rows)
assert all(r["reward_weight_by_term"]["gait_anchor"] == 2. for r in rows)
assert student.shape == (400, 12)

class RunnerEnv:
    num_envs = 400
    num_actions = 12
    max_episode_length = 1200
    device = "cpu"
    cfg = NS()
    unwrapped = NS(cfg=NS(docking_required=True))

    def get_observations(self):
        return TensorDict({"policy": obs}, batch_size=[self.num_envs])

runner = runner_for(RunnerEnv())
saved = load_policy(runner, TEACHER, pretrained=True)
runner.alg.eval_mode()
assert all(p.device.type == "cpu" for p in runner.alg.actor.parameters())
first = next(m for m in runner.alg.actor.modules() if isinstance(m, torch.nn.Linear))
original = torch.load(TEACHER, map_location="cpu", weights_only=True)
original_weight = original["model_state_dict"]["actor.0.weight"]
assert original_weight.shape == (128, 48)
assert first.weight.shape == (128, 49)
assert torch.equal(first.weight[:, :48], original_weight)
assert torch.count_nonzero(first.weight[:, 48]) == 0
assert type(runner.alg.actor.obs_normalizer).__name__ == "Identity"
actor_input = []
hook = first.register_forward_pre_hook(lambda _, args: actor_input.append(args[0].detach().clone()))
with torch.inference_mode():
    teacher = runner.get_inference_policy("cpu")(TensorDict({"policy": obs}, batch_size=[400]))
hook.remove()
assert torch.equal(actor_input[-1], obs)
assert teacher.shape == student.shape
assert torch.isfinite(teacher).all()
with torch.inference_mode():
    alternate = obs.clone()
    alternate[:, 48] = 1.
    alternate_teacher = runner.get_inference_policy("cpu")(TensorDict({"policy": alternate}, batch_size=[400]))
assert torch.equal(teacher, alternate_teacher)

# phase<2 is true for all these heading-180 saved states. This is the exact
# training reward expression on the saved mean-policy actions, not measured PPO actions.
mse = (student - teacher).square().mean(-1)
mask = torch.tensor([r["phase_to"] < 2 for r in rows], dtype=torch.float32)
assert torch.all(mask == 1)
estimated_anchor = -2. * mse * mask
term_names = ["turn_error", "flat_orientation_l2", "action_rate_l2", "dof_torques_l2", "dof_acc_l2"]

def stats(values):
    return dict(mean=statistics.mean(values), min=min(values), max=max(values),
                undiscounted_step_sum=sum(values) * .02)

windows = {}
for name, indices in (("first_2s", list(range(100))), ("last_2s", list(range(300,400))), ("all_8s", list(range(400)))):
    anchor = [float(estimated_anchor[i]) for i in indices]
    cached = {term: stats([rows[i]["reward_weighted_rate"][term] for i in indices]) for term in term_names}
    sample_mse = [float(mse[i]) for i in indices]
    windows[name] = dict(samples=len(indices), time_start_s=rows[indices[0]]["time_s"], time_end_s=rows[indices[-1]]["time_s"],
        estimated_weighted_anchor_rate=stats(anchor), student_teacher_action_mse_mean=statistics.mean(sample_mse),
        student_teacher_action_rmse=math.sqrt(statistics.mean(sample_mse)), measured_cached_penalty_rates=cached,
        cached_runtime_gait_anchor_rate=0.,
        anchor_magnitude_larger_than_turn_error_fraction=sum(-anchor[j] > -rows[i]["reward_weighted_rate"]["turn_error"] for j,i in enumerate(indices))/len(indices),
        anchor_magnitude_larger_than_selected_penalty_sum_fraction=sum(-anchor[j] > -sum(rows[i]["reward_weighted_rate"][term] for term in term_names) for j,i in enumerate(indices))/len(indices))

action_names = rows[0]["action_joint_names"]
joint_stats = []
for j,name in enumerate(action_names):
    difference = (student[:,j]-teacher[:,j]).double()
    joint_stats.append(dict(name=name,student_action_mean=float(student[:,j].mean()),teacher_action_mean=float(teacher[:,j].mean()),
        difference_mean=float(difference.mean()),difference_rmse=float(difference.square().mean().sqrt()),
        difference_max_abs=float(difference.abs().max())))

for name,path in (("timeseries.json",trace_path),("official_teacher.pt",TEACHER)):
    assert sha(path) == input_hashes[name], "Immutable input changed during CPU analysis"

source_paths = ["src/loadshift_q/training_gate.py", "scripts/delivery_workflow.py", "src/loadshift_q/isaac/rsl_rl_cfg.py",
                "src/loadshift_q/isaac/delivery.py", "configs/gui_learning.json"]
result = dict(schema="teacher-180-cpu-comparison-v1", runtime="CPU tensors and exact production runner_for/load_policy; no environment/physics/GPU/optimizer steps",
    case=str(CASE),input_sha256=input_hashes,source_sha256={p:sha(REPO/p) for p in source_paths},
    exact_teacher=dict(path=str(TEACHER),sha256=input_hashes["official_teacher.pt"],original_first_layer_shape=[128,48],
        adapted_first_layer_shape=[128,49],first_48_columns_bitwise_preserved=True,phase_column_all_zero=True,phase_ablation_output_bitwise_equal=True,
        obs_normalizer="Identity",actor_input_bitwise_equals_saved_actual_student_actor_input=True,device="cpu",action_shape=list(teacher.shape),
        actual_runner_gamma=runner.alg.gamma,fixed_profile=runner.cfg["algorithm"]),
    reward_expression="estimated_rate = -2*mean((saved_diagnostic_student_action-exact_official_teacher_action_on_saved_actor_obs)^2)*phase<2",
    estimate_only=True,actual_training_anchor_measured=False,diagnostic_teacher_absent=True,
    action_index_order=action_names,windows=windows,per_joint_action_differences=joint_stats,
    per_sample=[dict(time_s=r["time_s"],policy_command_b=r["policy_command_b"],body_omega_z_rad_s=r["angular_velocity_b"][2],
        student_action=student[i].tolist(),teacher_action=teacher[i].tolist(),estimated_anchor_weighted_rate=float(estimated_anchor[i]),
        student_teacher_mse=float(mse[i]),actual_cached_penalty_rates={t:r["reward_weighted_rate"][t] for t in term_names},cached_gait_anchor=0.) for i,r in enumerate(rows)],
    limitations=["Teacher has not driven native physics; action similarity does not measure teacher yaw tracking or docking skill.",
        "Saved student actions are deterministic frozen-policy diagnostic actions; actual PPO actions include exploration and training state distributions differ.",
        "Teacher and student inputs use saved pre-action observations; cached other rewards were measured after the subsequent physics step.",
        "These finite diagnostic estimates do not establish causality between gait anchoring and poor yaw tracking.",
        "GPU teacher comparison is proposal only and requires parent authorization and the single-GPU lock after the current job."],
    no_repo_mutations=True,no_simulator_or_gpu_started=True)
output = OUT / "teacher-180-cpu-comparison.json"
output.write_text(json.dumps(result,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
print(json.dumps(dict(output=str(output),teacher_sha256=input_hashes["official_teacher.pt"],windows=windows,per_joint=joint_stats),ensure_ascii=False,indent=2))
