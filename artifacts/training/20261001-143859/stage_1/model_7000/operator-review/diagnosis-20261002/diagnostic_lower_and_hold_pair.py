"""Isolated lower/hold counterfactual inference diagnostics from frozen7000.

--plan is stdlib-only and does not import Isaac Lab, Torch, or the repository.
Actual execution must use the project's approved GPU interpreter and native Detach launcher.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

CHECKPOINT_SHA = "d05b0b89a2a6482683b601987313c4c9e6050a158b1ac1d4613f116f3d6ff233"
ACTUAL_SEEDS = (16131165, 1804557059)
EVIDENCE_SEEDS = (1237471689, 2107591899)
COMPLETED = 7000
MASTER = 20260930
CONTROL_DT = .02


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def plain(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if callable(value):
        return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', type(value).__name__)}"
    if hasattr(value, "to_dict"):
        return plain(value.to_dict())
    if hasattr(value, "tolist"):
        return plain(value.tolist())
    return str(value)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(plain(value), indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def canonical_sha(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True).encode()).hexdigest()


def cases(experiment):
    common = dict(evidence_seed=EVIDENCE_SEEDS[0], actual_seed=ACTUAL_SEEDS[0])
    if experiment == "lower-pair":
        return [dict(**common, name="lower-offtarget", heading_deg=90, steps=400,
                     diagnostic_goal_distance_m=.4, synthetic_phase=2),
                dict(**common, name="lower-centered", heading_deg=0, steps=400,
                     diagnostic_goal_distance_m=0., synthetic_phase=2)]
    if experiment == "hold-pair":
        return [dict(**common, name="original-0", heading_deg=None, steps=1200,
                     diagnostic_goal_distance_m=None, synthetic_phase=None)]
    raise ValueError("Unknown experiment")


def verify_source(cli):
    """Only complete original evidence may establish the frozen source."""
    evidence = cli.source_evidence.resolve()
    ready = read_json(evidence / "READY.json")
    if ready.get("complete") is not True or ready.get("checkpoint_sha256") != CHECKPOINT_SHA:
        raise ValueError("Original READY must describe complete frozen7000 evidence")
    files = ready.get("files")
    if not isinstance(files, list) or canonical_sha(files) != ready.get("files_sha256"):
        raise ValueError("Original READY manifest aggregate mismatch")
    for entry in files:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe original manifest path")
        item = evidence / relative
        if not item.is_file() or item.stat().st_size != entry["bytes"] or digest(item) != entry["sha256"]:
            raise ValueError(f"Original evidence hash mismatch: {relative}")
    report = read_json(evidence / "evaluation.json")
    freeze = read_json(evidence.parent / "freeze.json")
    if digest(cli.checkpoint) != CHECKPOINT_SHA or freeze.get("checkpoint_sha256") != CHECKPOINT_SHA:
        raise ValueError("Checkpoint is not the exact frozen7000 policy")
    if report.get("completed_updates") != COMPLETED or report.get("master_seed") != MASTER:
        raise ValueError("Original count/master seed mismatch")
    if report.get("level") != 0 or report.get("cargo_mass") != 8. or report.get("mission_distance") != 2.:
        raise ValueError("Original flat/8kg/2m configuration mismatch")
    if [trial["seed"] for trial in report["trials"]] != list(ACTUAL_SEEDS):
        raise ValueError("Original actual scenario seeds mismatch")
    if report.get("freeze_sha256") != digest(evidence.parent / "freeze.json"):
        raise ValueError("Original freeze SHA mismatch")
    without_hash = {k: v for k, v in report.items() if k != "evaluation_sha256"}
    if canonical_sha(without_hash) != report.get("evaluation_sha256"):
        raise ValueError("Original canonical evaluation SHA mismatch")
    if digest(cli.repo / "configs/gui_learning.json") != freeze.get("profile_sha256"):
        raise ValueError("Current PPO profile differs from original frozen7000")
    if digest(cli.repo / "assets/generated/anymal_c_box.usda") != freeze.get("asset_sha256"):
        raise ValueError("Generated asset differs from original; runner never rebuilds/downloads it")
    return dict(checkpoint=str(cli.checkpoint.resolve()), checkpoint_sha256=CHECKPOINT_SHA,
                original_evidence=str(evidence), original_ready_sha256=digest(evidence / "READY.json"),
                original_freeze_sha256=digest(evidence.parent / "freeze.json"),
                original_evaluation_sha256=report["evaluation_sha256"],
                profile_sha256=freeze["profile_sha256"], asset_sha256=freeze["asset_sha256"])


def validate_target(cli):
    target = cli.run.resolve()
    repo = cli.repo.resolve()
    if target == repo or target == cli.source_evidence.resolve() or target in cli.source_evidence.resolve().parents:
        raise ValueError("Diagnostic target must never replace a repository/evidence ancestor")
    boundary = cli.source_evidence.resolve().parent
    if target == boundary or boundary in target.parents:
        raise ValueError("Diagnostic target must stay outside the entire original model7000 boundary")
    if repo in target.parents and "diagnostics" not in target.relative_to(repo).parts:
        raise ValueError("Repository diagnostic output must be inside an explicit diagnostics directory")
    return target


def reference_physical(path):
    """Read only a fully READY completed job, never another process's partial cases."""
    if path is None:
        return {}, None
    path = path.resolve()
    ready = read_json(path / "READY.json")
    files = ready.get("files")
    if ready.get("complete") is not True or not isinstance(files, list) or canonical_sha(files) != ready.get("files_sha256"):
        raise ValueError("Reference diagnostic job is not fully READY/hash-consistent")
    for entry in files:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe reference manifest path")
        item = path / relative
        if not item.is_file() or item.stat().st_size != entry["bytes"] or digest(item) != entry["sha256"]:
            raise ValueError(f"Reference diagnostic file changed: {relative}")
    report = read_json(path / "diagnostic-report.json")
    if report.get("source", {}).get("checkpoint_sha256") != CHECKPOINT_SHA:
        raise ValueError("Reference diagnostic checkpoint differs from frozen7000")
    physical = {}
    for case in report["cases"]:
        key = str(case["case"]["actual_seed"])
        value = case["initial_physical_sha256"]
        if key in physical and physical[key] != value:
            raise ValueError("Reference has inconsistent same-seed initial physical hashes")
        physical[key] = value
    return physical, dict(path=str(path), ready_sha256=digest(path / "READY.json"),
                          report_sha256=digest(path / "diagnostic-report.json"),
                          initial_physical_sha256_by_actual_seed=physical,
                          initial_actuator_state_sha256_by_case={case['case']['name']:case.get('initial_actuator_state_sha256') for case in report['cases']},
                          initial_scenario_control_sha256_by_case={case['case']['name']:case.get('initial_scenario_control_sha256') for case in report['cases']},
                          process_start_code_sha256=report.get("process_start_code_sha256"))


def effective_config(env):
    cfg = env.cfg
    return dict(full_cfg=plain(cfg.to_dict()), level=cfg.level, cargo_mass=cfg.cargo_mass,
                mission_distance=cfg.mission_distance, evaluation=cfg.evaluation,
                goal_heading_cfg=cfg.goal_heading, num_envs=cfg.scene.num_envs,
                sim_dt=cfg.sim.dt, decimation=cfg.decimation, control_dt=env.env.step_dt,
                wrapper_clip_actions=env.wrapped.clip_actions,
                reset_base=plain(cfg.events.reset_base.params),
                robot_initial_state=plain(cfg.scene.robot.init_state.to_dict()))


def physical_state(env):
    result = {}
    for body in ("robot", "cargo"):
        data = env.env.scene[body].data
        for key in ("root_link_pos_w", "root_link_quat_w", "root_lin_vel_w", "root_ang_vel_w"):
            value = getattr(data, key)
            value = getattr(value, "torch", value)
            result[f"{body}.{key}"] = value[0].detach().cpu().tolist()
        if body == "robot":
            for key in ("joint_pos", "joint_vel"):
                value = getattr(data, key)
                value = getattr(value, "torch", value)
                result[f"{body}.{key}"] = value[0].detach().cpu().tolist()
    return result


def cached_actuator_state(env):
    """Copy existing recurrent buffers; never compute/reset an actuator."""
    result = {}
    for name, actuator in env.env.scene['robot'].actuators.items():
        buffers = {}
        for key in ('sea_hidden_state','sea_cell_state','sea_input'):
            if hasattr(actuator,key):
                value = getattr(actuator,key)
                buffers[key] = dict(shape=list(value.shape),dtype=str(value.dtype),values=value.detach().cpu().tolist())
        result[name] = dict(type=f'{type(actuator).__module__}.{type(actuator).__qualname__}',buffers=buffers)
    return result


def apply_intervention(env, spec):
    """Declared goal/phase counterfactual after the normal seeded reset.

    Leaving cfg.goal_heading=None consumes the original random heading draw and preserves
    the following cargo RNG draws. Refresh only the command/observation affected by the goal.
    """
    degrees = spec["heading_deg"]
    if degrees is None:
        return dict(kind="none", goal_changed=False)
    import torch
    native = env.env
    before = physical_state(env)
    old_goal = native.goal[0].detach().cpu().tolist()
    old_phase = int(native.dock.phase[0])
    radians = math.radians(degrees)
    delta = torch.tensor([math.cos(radians), math.sin(radians)], device=native.device,
                         dtype=native.goal.dtype) * spec["diagnostic_goal_distance_m"]
    native.goal[0, :2] = native.scene["robot"].data.root_link_pos_w.torch[0, :2] + delta
    native.dock.phase[0] = spec["synthetic_phase"]
    native._command()
    native.obs_buf = native.observation_manager.compute()
    native._show_goal()
    if physical_state(env) != before:
        raise RuntimeError("Goal/phase intervention changed robot/cargo physical state")
    return dict(kind="synthetic-lower-goal-xy-and-phase-only", heading_deg=degrees,
                goal_changed=True, original_goal=old_goal,
                controlled_goal=native.goal[0].detach().cpu().tolist(),
                original_phase=old_phase, forced_initial_phase=spec["synthetic_phase"],
                observed_initial_phase_after_refresh=int(native.dock.phase[0]),
                diagnostic_goal_distance_m=spec["diagnostic_goal_distance_m"],
                original_cfg_mission_distance_m=native.cfg.mission_distance,
                formal_approach_observed=False, formal_success_eligible=False,
                cfg_goal_heading_remains=None,
                explicit_refresh_calls=["_command", "observation_manager.compute", "_show_goal"],
                reward_recomputed=False, physics_stepped=False)


def load_balance(path):
    spec = importlib.util.spec_from_file_location("diagnostic_balance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.collect_balance


def run_case(cli, wf, spec, collect_balance, status, physical_reference):
    import torch
    import imageio.v2 as imageio
    folder = cli.run / spec["name"]
    folder.mkdir(exist_ok=False)
    local = argparse.Namespace(gui=True, viewer=False, preview=False, level=0,
                               seed=spec["evidence_seed"], episode_start=0,
                               cargo_mass=8., distance=2., device="cuda:0",
                               display_phase=f"DIAGNOSTIC ONLY {spec['name']}; frozen7000; no training",
                               display_completed=COMPLETED)
    wf.write_json(folder / "WRITING.json", dict(pid=os.getpid(), case=spec))
    env = None
    trace = None
    started = time.monotonic()
    try:
        status.update(state="BUILDING_CASE", case=spec["name"], case_step=0, case_sim_s=0,
                      actual_scenario_seed=spec["actual_seed"], started_at=wf.stamp())
        atomic_json(cli.run / "status.json", status)
        print(json.dumps(status), flush=True)
        env = wf.EpisodeEnv(local, folder, baseline=False, record_dir=folder)
        env.env.completed_updates = COMPLETED
        if env.scenario["seed"] != spec["actual_seed"] or env.scenario["terrain_sha256"] != "flat-plane":
            raise RuntimeError("Actual scenario seed or flat terrain mismatch")
        config = effective_config(env)
        if config["num_envs"] != 1 or abs(config["control_dt"] - CONTROL_DT) > 1e-9 or config["goal_heading_cfg"] is not None:
            raise RuntimeError("Diagnostic physical/single-world configuration mismatch")
        wf.write_json(folder / "effective-config.json", config, sanitize=True)
        initial_physical = physical_state(env)
        initial_sha = canonical_sha(initial_physical)
        initial_actuator = cached_actuator_state(env)
        initial_actuator_sha = canonical_sha(initial_actuator)
        expected_actuator = cli.reference_actuator.get(spec['name'])
        if expected_actuator is not None and expected_actuator != initial_actuator_sha:
            raise RuntimeError('Paired case initial actuator recurrent state differs')
        scenario_key = str(spec["actual_seed"])
        if scenario_key in physical_reference and physical_reference[scenario_key] != initial_sha:
            raise RuntimeError("Same actual scenario seed did not reproduce initial robot/cargo/joints/velocities")
        physical_reference[scenario_key] = initial_sha
        before = env.env.snapshot()
        before.update(collect_balance(env.env))
        wf.write_json(folder / "initial-original.json", dict(snapshot=before, physical=initial_physical,
                       physical_sha256=initial_sha,actuator_state=initial_actuator,
                       actuator_state_sha256=initial_actuator_sha), sanitize=True)
        intervention = apply_intervention(env, spec)
        control_sha = canonical_sha(dict(goal=env.env.goal[0].detach().cpu().tolist(),phase=int(env.env.dock.phase[0])))
        expected_control = cli.reference_control.get(spec['name'])
        if expected_control is not None and expected_control != control_sha:
            raise RuntimeError('Paired case initial goal or phase differs')
        runner = wf.runner_for(env)
        saved = wf.load_policy(runner, cli.checkpoint, pretrained=False)
        if saved.get("iter") != COMPLETED or saved.get("infos", {}).get("completed_updates") != COMPLETED:
            raise RuntimeError("Loaded checkpoint count mismatch")
        policy = runner.get_inference_policy(env.device)
        policy_meta = dict(policy_type=f"{type(policy).__module__}.{type(policy).__qualname__}",
                           obs_normalization_cfg=policy.obs_normalization, wrapper_clip_actions=env.wrapped.clip_actions,
                           optimizer_state_loaded=True, optimizer_steps=0, policy_updates=0,
                           inference_mode=True)
        actor_normalizer = getattr(policy, "obs_normalizer", None)
        policy_meta["normalizer_type"] = None if actor_normalizer is None else f"{type(actor_normalizer).__module__}.{type(actor_normalizer).__qualname__}"
        if actor_normalizer is None or policy.obs_normalization is not False:
            raise RuntimeError("Unexpected policy normalizer; frozen profile requires normalization disabled")
        normalization_capture = {}
        def observe_normalizer(module, inputs, output):
            # Observe the actual forward pass; never call a normalizer/observation term again.
            normalization_capture["raw_concat"] = inputs[0][0].detach().cpu().tolist()
            normalization_capture["normalized"] = output[0].detach().cpu().tolist()
        normalization_hook = actor_normalizer.register_forward_hook(observe_normalizer)
        policy_meta.update(actual_normalizer_forward_hook=True, observation_recomputed_for_logging=False,
                           actor_observation_groups=list(policy.obs_groups), actor_observation_dimension=policy.obs_dim)
        wf.write_json(folder / "policy-input-contract.json", policy_meta)
        initial = env.env.snapshot()
        initial.update(collect_balance(env.env))
        wf.write_json(folder / "initial.json", dict(snapshot=initial, intervention=intervention,
                       physical_sha256=initial_sha, configured_case=spec), sanitize=True)
        wf.preview_frame(folder)
        rows = []
        trace = (folder / "timeseries.live.jsonl").open("x", encoding="utf-8", buffering=1)
        status.update(state="RUNNING", case=spec["name"], case_step=0,
                      actual_scenario_seed=spec["actual_seed"], started_at=wf.stamp())
        atomic_json(cli.run / "status.json", status)
        rollout_started = time.monotonic()
        for step in range(spec["steps"]):
            if env.env.stop_requested or (cli.run / "STOP_REQUESTED").exists():
                raise KeyboardInterrupt("Diagnostic stop requested; production checkpoint untouched")
            with torch.inference_mode():
                obs = env.get_observations()
                action = policy(obs)
                result = env.step(action)
                snapshot = dict(env.history[-1]) if bool(result[2][0]) else env.env.snapshot()
                snapshot.update(collect_balance(env.env, policy_action=action, policy_observation=obs))
                if step == 0:
                    snapshot['actuator_state_after_first_step'] = cached_actuator_state(env)
                snapshot.update(policy_observation_actor_raw_concat=normalization_capture["raw_concat"],
                                policy_observation_actor_normalized=normalization_capture["normalized"])
            snapshot["diagnostic_case"] = spec["name"]
            snapshot["diagnostic_step"] = step + 1
            snapshot["diagnostic_initial_goal_radius_m"] = spec["diagnostic_goal_distance_m"]
            snapshot["synthetic_initial_phase"] = spec["synthetic_phase"]
            snapshot["formal_success_eligible"] = False
            rows.append(plain(snapshot))
            trace.write(json.dumps(rows[-1], allow_nan=False) + "\n")
            if (step + 1) % 20 == 0:
                trace.flush()
                os.fsync(trace.fileno())
                elapsed = time.monotonic() - started
                rollout_elapsed = time.monotonic() - rollout_started
                status.update(case_step=step + 1, case_sim_s=(step + 1) * CONTROL_DT,
                              case_wall_s=elapsed, case_eta_wall_s=rollout_elapsed / (step + 1) * (spec["steps"] - step - 1),
                              last_snapshot={k: snapshot.get(k) for k in ("time_s", "distance", "dock_phase", "roll_deg", "pitch_deg", "goal_heading_error_rad")})
                atomic_json(cli.run / "status.json", status)
                print(json.dumps(status), flush=True)
            env.env.camera_mode = "follow" if snapshot.get("dock_phase") in ("lower", "hold", "done") else "overview"
            env.env._camera()
            if bool(result[2][0]):
                break
        trace.close()
        trace = None
        normalization_hook.remove()
        steps = len(rows)
        scenario, audit, recorder = env.scenario, env.audit, env.cfg.video_recorders[0]
        env.close()
        env = None
        video = folder / "mission_0000.mp4"
        if not video.is_file():
            raise RuntimeError("Native diagnostic video missing")
        reader = imageio.get_reader(video)
        frames, shape = reader.count_frames(), reader.get_data(0).shape
        reader.close()
        recording = audit.summary(steps, recorder.frame_stride, recorder.video_length, frames, shape)
        wf.write_json(folder / "recording.json", recording)
        wf.write_json(folder / "timeseries.json", rows, sanitize=True)
        if not recording["complete"]:
            raise RuntimeError("Diagnostic recording incomplete; case remains unready")
        labeled = wf.annotate_video(video, rows, cli.checkpoint, 0, spec["actual_seed"])
        reader = imageio.get_reader(labeled)
        total = reader.count_frames()
        for frame in sorted(set(range(0, total, 25)) | {total - 1}):
            imageio.imwrite(folder / f"frame-{frame:04d}.png", reader.get_data(frame))
        reader.close()
        result_record = dict(case=spec, actual_scenario=scenario, initial_physical_sha256=initial_sha,
                             initial_actuator_state_sha256=initial_actuator_sha,
                             initial_actuator_reference_verified=expected_actuator is not None,
                             initial_scenario_control_sha256=control_sha,
                             initial_scenario_control_reference_verified=expected_control is not None,
                             effective_config_sha256=digest(folder / "effective-config.json"),
                             intervention=intervention, steps=steps, duration_s=steps * CONTROL_DT,
                             termination_observed=steps < spec["steps"] or bool(result[2][0]),
                             budget_reached=steps == spec["steps"], final=rows[-1], recording=recording,
                             promotion_eligible=False, optimizer_steps=0, policy_updates=0,
                             source_checkpoint_sha256=CHECKPOINT_SHA,
                             raw_video_sha256=digest(video), labeled_video_sha256=digest(labeled),
                             diagnostic_8s_prefix_samples=min(400, steps))
        wf.write_json(folder / "diagnostic-case.json", result_record, sanitize=True)
        if wf.provenance_drift() or digest(Path(__file__)) != status["runner_sha256"] or digest(cli.balance_helper) != status["balance_helper_sha256"]:
            raise RuntimeError("Process-start code/config provenance changed during diagnostic")
        (folder / "WRITING.json").unlink()
        wf.write_ready(folder, scope="diagnostic-lower-hold", gate_scope="diagnostic", promotion_eligible=False,
                       checkpoint_sha256=CHECKPOINT_SHA, completed_updates=COMPLETED, recording_complete=True)
        result_record["case_ready_sha256"] = digest(folder / "READY.json")
        return result_record
    except BaseException as exc:
        marker = "INTERRUPTED.json" if isinstance(exc, KeyboardInterrupt) else "FAILED.json"
        wf.write_json(folder / marker, dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-6000:]))
        raise
    finally:
        if trace is not None:
            trace.flush()
            trace.close()
        if env is not None:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--source-evidence", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--balance-helper", type=Path, default=Path(__file__).with_name("diagnostic_balance.py"))
    parser.add_argument("--experiment", required=True, choices=("lower-pair", "hold-pair"))
    parser.add_argument("--code-label", required=True, help="Descriptive source condition; actual code SHA is authoritative")
    parser.add_argument("--reference-run", type=Path, help="Optional fully READY diagnostic job; assert same-seed initial physical SHA across code versions")
    parser.add_argument("--plan", action="store_true")
    cli = parser.parse_args()
    cli.repo, cli.checkpoint = cli.repo.resolve(), cli.checkpoint.resolve()
    cli.run = validate_target(cli)
    source = verify_source(cli)
    reference, reference_record = reference_physical(cli.reference_run)
    cli.reference_actuator = {} if reference_record is None else reference_record.get('initial_actuator_state_sha256_by_case',{})
    cli.reference_control = {} if reference_record is None else reference_record.get('initial_scenario_control_sha256_by_case',{})
    specs = cases(cli.experiment)
    plan = dict(diagnostic=True, promotion_eligible=False, policy_updates=0, optimizer_steps=0,
                source=source, cases=specs, total_sim_s=sum(s["steps"] for s in specs) * CONTROL_DT,
                runner_sha256=digest(Path(__file__)), balance_helper_sha256=digest(cli.balance_helper),
                output=str(cli.run), intervention="normal original reset, then controlled goal XY only; cfg.goal_heading remains None",
                experiment=cli.experiment, code_label=cli.code_label,
                reference_diagnostic=reference_record,
                pairing="Run each selected experiment under both code versions using this exact same script/checkpoint/seeds; compare code SHAs and initial physical-state SHAs",
                production_resume="parent must continue preserved latest7026 lineage, never this diagnostic7000 source")
    plan["intervention"] = ("normal original reset then goalXY and dock.phase=2 only; physical state and cfg mission_distance2m remain original; synthetic counterfactual, no formal approach"
                            if cli.experiment == "lower-pair" else "none: originaltrial0 full24s scenario under selected code version")
    if cli.plan:
        print(json.dumps(plan, indent=2))
        return
    if cli.run.exists():
        raise FileExistsError("Diagnostic directory already exists; choose a new ID. Completed cases/partial traces are never overwritten")
    sys.path.insert(0, str(cli.repo / "src"))
    sys.path.insert(0, str(cli.repo / "scripts"))
    import delivery_workflow as wf
    from filelock import FileLock, Timeout
    lock = FileLock(str(cli.repo / "runs/delivery/gpu.lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError("Another GPU run owns gpu.lock; diagnostic did not start") from exc
    try:
        os.chdir(cli.repo)
        os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
        if tuple(wf.evidence_seeds(CHECKPOINT_SHA, MASTER, COMPLETED, wf.FULL_SWEEP, 2)) != EVIDENCE_SEEDS:
            raise RuntimeError("Current evidence seed derivation differs from original7000")
        if tuple(wf.scenario_seed(seed, 0, "evaluation") for seed in EVIDENCE_SEEDS) != ACTUAL_SEEDS:
            raise RuntimeError("Current actual scenario seed derivation differs from original7000")
        import warp as wp
        wp.config.enable_backward = False
        import torch
        provenance = wf.provenance()
        torch.set_num_threads(provenance["profile"]["cpu_threads"])
        cli.run.mkdir(parents=True, exist_ok=False)
        wf.write_json(cli.run / "WRITING.json", dict(pid=os.getpid(), diagnostic=True, source_checkpoint_sha256=CHECKPOINT_SHA))
        wf.write_json(cli.run / "diagnostic-plan.json", plan)
        wf.write_json(cli.run / "process-provenance.json", dict(**provenance, diagnostic_runner_sha256=plan["runner_sha256"],
                      balance_helper_sha256=plan["balance_helper_sha256"], argv=sys.argv), sanitize=True)
        status = dict(pid=os.getpid(), state="STARTING", completed_cases=[], **{k: plan[k] for k in ("runner_sha256", "balance_helper_sha256")})
        atomic_json(cli.run / "status.json", status)
        collect_balance = load_balance(cli.balance_helper)
        physical_reference, results = dict(reference), []
        try:
            for spec in specs:
                results.append(run_case(cli, wf, spec, collect_balance, status, physical_reference))
                status.update(state="CASE_COMPLETE", completed_cases=[r["case"]["name"] for r in results])
                atomic_json(cli.run / "status.json", status)
            if wf.provenance_drift():
                raise RuntimeError("Code/config drift at diagnostic completion")
            wf.write_json(cli.run / "diagnostic-report.json", dict(diagnostic=True, promotion_eligible=False,
                          source=source, cases=results, process_start_code_sha256=provenance["code"],
                          experiment=cli.experiment, code_label=cli.code_label,
                          optimizer_steps=0, policy_updates=0, complete=True), sanitize=True)
            status.update(state="COMPLETE", case=None)
            atomic_json(cli.run / "status.json", status)
            (cli.run / "WRITING.json").unlink()
            wf.write_ready(cli.run, scope="diagnostic-lower-hold", gate_scope="diagnostic", promotion_eligible=False,
                           checkpoint_sha256=CHECKPOINT_SHA, completed_updates=COMPLETED,
                           missions=len(results), recording_complete=True)
            print(json.dumps(dict(state="COMPLETE", diagnostic=str(cli.run), promotion_eligible=False)), flush=True)
        except BaseException as exc:
            status.update(state="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED", error=str(exc))
            atomic_json(cli.run / "status.json", status)
            wf.write_json(cli.run / ("INTERRUPTED.json" if isinstance(exc, KeyboardInterrupt) else "FAILED.json"),
                          dict(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-6000:],
                               completed_cases=status["completed_cases"]))
            raise
        finally:
            wf.release_recording_window()
            close_shared = getattr(wf, "close_shared_viewer", None)
            if close_shared is not None:
                close_shared()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
