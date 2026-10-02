"""Record the existing initial checkpoint attempting a loaded 2 m delivery mission."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from loadshift_q.balance import scenario

ROOT = Path(__file__).resolve().parents[1]
INITIAL = ROOT / "logs/rsl_rl/loadshift_q/2026-09-30_11-33-06/model_0.pt"


def mission_result(rows):
    failure = next((r for r in rows if abs(r["roll_deg"]) > 45 or abs(r["pitch_deg"]) > 45
                    or r["base_height_m"] < 0.25), None)
    reached = next((r for r in rows if r["forward_m"] >= 2 and abs(r["lateral_m"]) <= 0.5), None)
    return dict(success=failure is None and reached is not None,
                failure_time_s=failure["time_s"] if failure else None,
                goal_time_s=reached["time_s"] if reached else None,
                final_forward_m=rows[-1]["forward_m"],
                max_forward_m=max(r["forward_m"] for r in rows))


def record(terrain, checkpoint, output):
    from balance_experiment import configure_env
    from checkpoint_workflow import prepare_hidden_gl
    os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
    prepare_hidden_gl()
    import numpy as np
    import torch
    import yaml
    import warp as wp
    wp.config.enable_backward = False
    from pxr import Usd, UsdGeom
    from isaaclab.app import launch_simulation
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
    from isaaclab_assets.robots.anymal import ANYDRIVE_3_LSTM_ACTUATOR_CFG
    from isaaclab_visualizers.newton import NewtonGLVisualizerCfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from loadshift_q.isaac.environment import LoadShiftQEnv
    from build_asset import build

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    input_dim = saved["actor_state_dict"]["mlp.0.weight"].shape[1]
    if input_dim != 47:
        raise ValueError("This initial-checkpoint replay expects its original 47-input schema")
    source = next((ROOT / "vendor/assets").rglob("anymal_c.usd"))
    asset = output / "mission_robot.usda"
    build(source, asset, 8.0, mode="sliding", offset=0.0)
    spec = scenario("flat-sliding" if terrain == "flat" else "rough-mild-sliding", 0, 20260930)
    spec.update(kp=40.0, kd=5.0, offset=0.0)
    cfg = configure_env(spec, asset, 12.0)
    # Replay the original checkpoint's schema without changing the current study's whitelist.
    # Its 47 inputs include both rail q/dq: this is a legacy initial-model diagnostic only.
    cfg.observations.policy.joint_pos.params["asset_cfg"] = SceneEntityCfg("robot")
    cfg.observations.policy.joint_vel.params["asset_cfg"] = SceneEntityCfg("robot")
    cfg.actions.joint_pos.preserve_order = False
    cfg.scene.robot.actuators["legs"] = ANYDRIVE_3_LSTM_ACTUATOR_CFG.copy()
    cfg.actions.passive_rail.pulse_duration = 0.0
    command = cfg.commands.base_velocity
    command.rel_standing_envs = 0.0
    command.resampling_time_range = (100.0, 100.0)
    cfg.sim.visualizer_cfgs = [NewtonGLVisualizerCfg(
        headless=True, window_width=1280, window_height=720, streaming_view=False,
        eye=(3.0, -3.4, 2.2), lookat=(0.6, 0.0, 0.35),
        enable_shadows=True, enable_picking=False,
    )]
    cfg.video_recorders = [VideoRecorderCfg(
        source="visualizer:newton", output_dir=str(output), video_length=600,
        fps=25, frame_stride=2, output_filename_prefix=f"initial-{terrain}",
    )]
    manifest = dict(terrain=terrain, checkpoint=str(checkpoint),
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    checkpoint_iteration=saved["iter"], training_updates_reported=1,
                    mission="8 kg passive payload; command forward 0.3 m/s after 1 s; target 2 m within 12 s without fall",
                    observation_dim=47, legacy_rail_q_dq_inputs=True, payload_adaptation=False,
                    terrain_seed=spec["terrain_seed"], gpu=torch.cuda.get_device_name(0),
                    physics="Newton/MJWarp", physics_dt=0.005, control_dt=0.02,
                    controller="existing model_0 policy with original ANYdrive LSTM actuator")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with launch_simulation(cfg, {"headless": True, "device": "cuda:0"}):
        env = LoadShiftQEnv(cfg)
        try:
            wrapped = RslRlVecEnvWrapper(env)
            # Use the checkpoint's saved runner configuration, already normalized by its native trainer.
            agent_cfg = yaml.safe_load((checkpoint.parent / "params/agent.yaml").read_text(encoding="utf-8"))
            runner = OnPolicyRunner(wrapped, agent_cfg, log_dir=None, device=env.device)
            runner.load(str(checkpoint))
            policy = runner.get_inference_policy(device=env.device)
            obs = wrapped.get_observations()
            if obs["policy"].shape[-1] != input_dim:
                raise RuntimeError("Checkpoint observation schema mismatch")
            data = env.scene["robot"].data
            start = data.root_link_pos_w.torch[0].clone()
            if terrain == "rough":
                mesh = UsdGeom.Mesh(env.sim.stage.GetPrimAtPath("/World/ground/terrain/mesh"))
                vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
                manifest["terrain_sha256"] = hashlib.sha256(vertices.tobytes()+faces.tobytes()).hexdigest()
                np.savez_compressed(output / "terrain.npz", vertices=vertices, faces=faces)
            else:
                manifest["terrain_sha256"] = "flat-plane"
            rows = []
            with torch.inference_mode():
                for step in range(600):
                    velocity = 0.0 if step < 50 else 0.3
                    cmd = env.command_manager.get_term("base_velocity")
                    cmd.vel_command_b[:, 0] = velocity
                    cmd.vel_command_b[:, 1:] = 0.0
                    cmd.cfg.ranges.lin_vel_x = (velocity, velocity)
                    obs = wrapped.get_observations()
                    actions = policy(obs)
                    obs, _, _, _ = wrapped.step(actions)
                    g = data.projected_gravity_b.torch[0].cpu().tolist()
                    delta = (data.root_link_pos_w.torch[0]-start).cpu().tolist()
                    row = dict(time_s=(step+1)*0.02, command_m_s=velocity,
                               forward_m=delta[0], lateral_m=delta[1],
                               base_height_m=float(data.root_link_pos_w.torch[0, 2]-env.scene.env_origins[0, 2]),
                               roll_deg=math.degrees(math.atan2(-g[1], -g[2])),
                               pitch_deg=math.degrees(math.atan2(g[0], math.hypot(g[1], g[2]))))
                    if not all(math.isfinite(v) for v in row.values()):
                        raise RuntimeError("Non-finite mission state")
                    rows.append(row)
            with (output / "timeseries.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            manifest["result"] = mission_result(rows)
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(json.dumps(manifest["result"]), flush=True)
        finally:
            env.close()
    video = output / f"initial-{terrain}_0000.mp4"
    if not video.is_file() or video.stat().st_size < 1024:
        raise RuntimeError("Native recorder did not produce a usable video")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=INITIAL)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/experiments/initial-mission-20260930")
    parser.add_argument("--worker", choices=("flat", "rough"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if not args.checkpoint.is_file():
        parser.error("Initial checkpoint is missing; no alternative policy will be substituted")
    if args.worker:
        record(args.worker, args.checkpoint.resolve(), output)
        return
    output.mkdir(parents=True, exist_ok=False)
    for terrain in ("flat", "rough"):
        case = output / terrain
        case.mkdir()
        with (case / "runtime.log").open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--checkpoint", str(args.checkpoint.resolve()),
                                     "--output", str(case), "--worker", terrain], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Recording failed; inspect {case / 'runtime.log'}")
        print(f"Recorded {terrain}: {case}", flush=True)


if __name__ == "__main__":
    main()
