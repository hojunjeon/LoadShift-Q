"""Run staged standing-balance experiments with new terrain geometry for each rough trial."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

from loadshift_q.balance import STAGES, scenario, support_margin

ROOT = Path(__file__).resolve().parents[1]


def configure_env(spec, asset, duration):
    from isaaclab_assets.robots.anymal import ANYDRIVE_3_SIMPLE_ACTUATOR_CFG
    from isaaclab.terrains import TerrainGeneratorCfg, HfRandomUniformTerrainCfg
    from isaaclab_tasks.utils import parse_env_cfg
    from loadshift_q.isaac import register_tasks

    register_tasks()
    cfg = parse_env_cfg("LoadShift-Q-Rough-Anymal-C-v0", num_envs=1,
                        overrides=["physics=newton_mjwarp"])
    cfg.seed = spec["terrain_seed"]
    cfg.scene.robot.spawn.usd_path = str(asset)
    cfg.scene.robot.actuators["legs"] = ANYDRIVE_3_SIMPLE_ACTUATOR_CFG.copy()
    cfg.scene.robot.actuators["legs"].stiffness = {".*": spec["kp"]}
    cfg.scene.robot.actuators["legs"].damping = {".*": spec["kd"]}
    if spec["payload_mode"] != "sliding":
        cfg.actions.passive_rail = None
        cfg.scene.robot.actuators.pop("rail")
    else:
        cfg.scene.robot.init_state.joint_pos["payload_slide"] = spec["offset"]
        cfg.actions.passive_rail.pulse_duration = 0.4
        cfg.actions.passive_rail.pulse_acceleration = 1.5 if spec["offset"] <= 0 else -1.5
    terrain = cfg.scene.terrain
    terrain.visual_material = None
    terrain.max_init_terrain_level = None
    if spec["height_noise"] == 0:
        terrain.terrain_type = "plane"
        terrain.terrain_generator = None
    else:
        h = spec["height_noise"]
        terrain.terrain_generator = TerrainGeneratorCfg(
            seed=spec["terrain_seed"], size=(6.0, 6.0), num_rows=1, num_cols=1,
            use_cache=False, curriculum=False, horizontal_scale=0.1, vertical_scale=0.001,
            sub_terrains={"random_ground": HfRandomUniformTerrainCfg(
                proportion=1.0, noise_range=(-h, h), noise_step=0.001,
                downsampled_scale=0.4,
            )},
        )
    cfg.curriculum.terrain_levels = None
    for name in ("add_base_mass", "base_com", "physics_material", "push_robot", "base_external_force_torque"):
        setattr(cfg.events, name, None)
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.reset_base.params["velocity_range"] = {}
    cfg.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
    cfg.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
    command = cfg.commands.base_velocity
    command.heading_command = False
    command.debug_vis = False
    command.rel_standing_envs = 1.0
    command.ranges.lin_vel_x = command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0.0, 0.0)
    # The runner owns fall detection; automatic resets must not erase terminal measurements.
    cfg.terminations.base_contact = None
    cfg.terminations.time_out = None
    cfg.episode_length_s = duration + 1
    cfg.observations.policy.enable_corruption = False
    return cfg


def run_trial(spec, folder, duration):
    os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
    import numpy as np
    import torch
    import warp as wp
    wp.config.enable_backward = False
    from pxr import Usd, UsdGeom, UsdPhysics
    from isaaclab.app import launch_simulation
    from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path
    from build_asset import build

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no simulated/fake result will be substituted")
    source = Path(retrieve_file_path(ISAACLAB_NUCLEUS_DIR + "/Robots/ANYbotics/ANYmal-C/anymal_c.usd",
                                    download_dir=str(ROOT / "vendor/assets")))
    source_stage = Usd.Stage.Open(str(source))
    robot_mass = sum(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0 for p in source_stage.Traverse()
                     if p.HasAPI(UsdPhysics.RigidBodyAPI))
    spec["payload_mass_kg"] = robot_mass * 1.03 * spec["mass_ratio"]
    asset = folder / "robot.usda"
    build(source, asset, max(spec["payload_mass_kg"], 0.001), spec["payload_mode"], spec["offset"])
    cfg = configure_env(spec, asset, duration)
    spec.update(controller="default_pose_pd", scope="standing_balance_not_locomotion",
                physics="newton_mjwarp", physics_dt=cfg.sim.dt, control_dt=cfg.sim.dt*cfg.decimation,
                gpu=torch.cuda.get_device_name(0), warmup_seconds=1.0,
                pulse_start=2.0 if spec["payload_mode"] == "sliding" else None)
    np.random.seed(spec["terrain_seed"])
    torch.manual_seed(spec["payload_seed"])
    from loadshift_q.isaac.environment import LoadShiftQEnv
    with launch_simulation(cfg, {"headless": True, "device": "cuda:0", "visualizer": []}):
        env = LoadShiftQEnv(cfg)
        try:
            env.reset()
            robot = env.scene["robot"]
            data = robot.data
            feet, _ = robot.find_bodies(".*FOOT")
            contacts = env.scene["contact_forces"]
            sensor_feet, _ = contacts.find_bodies(".*FOOT")
            rail = robot.find_joints("payload_slide")[0] if spec["payload_mode"] == "sliding" else []
            legs, _ = robot.find_joints(".*HAA|.*HFE|.*KFE")
            mesh_prim = env.sim.stage.GetPrimAtPath("/World/ground/terrain/mesh")
            if spec["height_noise"]:
                mesh = UsdGeom.Mesh(mesh_prim)
                vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
                faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
                spec["terrain_sha256"] = hashlib.sha256(vertices.tobytes()+faces.tobytes()).hexdigest()
                np.savez_compressed(folder / "terrain.npz", vertices=vertices, faces=faces)
            else:
                spec["terrain_sha256"] = "flat-plane"
            (folder / "scenario.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
            action = torch.zeros(1, 12, device=env.device)
            rows = []
            reason = "duration_completed"
            start = time.perf_counter()
            with torch.inference_mode():
                for step in range(math.ceil(duration / env.step_dt)):
                    env.step(action)
                    t = (step+1)*env.step_dt
                    g = data.projected_gravity_b.torch[0].cpu().tolist()
                    roll = math.atan2(-g[1], -g[2])
                    pitch = math.atan2(g[0], math.hypot(g[1], g[2]))
                    positions = data.body_com_pos_w.torch[0]
                    masses = data.body_mass.torch[0]
                    com = ((positions*masses[:, None]).sum(0)/masses.sum()).cpu().tolist()
                    foot_pos = data.body_link_pose_w.torch[0, feet, :3].cpu().tolist()
                    forces = getattr(contacts.data.net_forces_w, "torch", contacts.data.net_forces_w)[0, sensor_feet]
                    load = forces[:, 2].cpu().tolist()
                    supports = [p[:2] for p, f in zip(foot_pos, load) if f > 5.0]
                    margin = support_margin(com[:2], supports)
                    rail_pos = float(data.joint_pos.torch[0, rail[0]]) if rail else 0.0
                    height = float(data.root_link_pos_w.torch[0, 2]-env.scene.env_origins[0, 2])
                    row = dict(time_s=t, roll_rad=roll, pitch_rad=pitch, base_height_m=height,
                               com_x_m=com[0], com_y_m=com[1], com_z_m=com[2], rail_pos_m=rail_pos,
                               support_margin_m=margin, contact_feet=len(supports),
                               leg_torque_rms_nm=float(robot.actuators.applied_effort.torch[0, legs].square().mean().sqrt()))
                    if not all(math.isfinite(v) for v in row.values() if v is not None):
                        raise RuntimeError("non-finite physics state")
                    rows.append(row)
                    if abs(roll) > math.pi/4 or abs(pitch) > math.pi/4 or height < 0.25:
                        reason = "fall"
                        break
                    if rail and abs(rail_pos) > 0.155:
                        raise RuntimeError("payload escaped rail limits")
            with (folder / "timeseries.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            measured = [r for r in rows if r["time_s"] > 1.0]
            summary = dict(stage=spec["stage"], trial=spec["trial"], status="observed", reason=reason,
                           simulated_seconds=rows[-1]["time_s"], wall_seconds=time.perf_counter()-start,
                           terrain_seed=spec["terrain_seed"], terrain_sha256=spec["terrain_sha256"],
                           mass_ratio=spec["mass_ratio"], payload_mass_kg=spec["payload_mass_kg"],
                           roll_rms_deg=math.degrees(math.sqrt(sum(r["roll_rad"]**2 for r in measured)/len(measured))) if measured else None,
                           pitch_rms_deg=math.degrees(math.sqrt(sum(r["pitch_rad"]**2 for r in measured)/len(measured))) if measured else None,
                           rail_excursion_m=max(r["rail_pos_m"] for r in rows)-min(r["rail_pos_m"] for r in rows),
                           min_support_margin_m=min((r["support_margin_m"] for r in measured if r["support_margin_m"] is not None), default=None))
            summary["pulse_reached"] = spec["payload_mode"] == "sliding" and rows[-1]["time_s"] >= 2.0
            (folder / "result.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
            print(json.dumps(summary))
        finally:
            env.close()


def write_report(folder, results):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = ["# Standing balance baseline", "", "Controller: default joint-pose PD. Real Newton/MJWarp GPU physics; no locomotion policy.", "",
             "| Stage | Trials | Duration completed | Falls | Mean roll RMS (deg) | Mean pitch RMS (deg) |",
             "|---|---:|---:|---:|---:|---:|"]
    for stage in dict.fromkeys(r["stage"] for r in results):
        group = [r for r in results if r["stage"] == stage]
        def mean(key):
            vals = [r[key] for r in group if r[key] is not None]
            return f"{sum(vals)/len(vals):.3f}" if vals else "n/a"
        lines.append(f"| {stage} | {len(group)} | {sum(r['reason']=='duration_completed' for r in group)} | "
                     f"{sum(r['reason']=='fall' for r in group)} | {mean('roll_rms_deg')} | {mean('pitch_rms_deg')} |")
    lines += ["", "RMS excludes the first 1 s. Early-fall runs may have no post-warmup RMS; those are not counted as zero.",
              "A completed duration is a standing-balance observation, not delivery success. Support margin is a quasi-static horizontal-projection diagnostic.",
              "", "Each rough trial has a new recorded terrain seed and an actual collision-geometry SHA256. Replay requires the same master seed and software versions."]
    (folder / "REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    rough = [r for r in results if r["terrain_sha256"] != "flat-plane"]
    if rough:
        fig, axes = plt.subplots(math.ceil(len(rough)/4), 4, figsize=(14, 3.4*math.ceil(len(rough)/4)), squeeze=False)
        for ax, result in zip(axes.flat, rough):
            data = np.load(folder / f"{result['stage']}-{result['trial']:03d}" / "terrain.npz")
            vertices = data["vertices"]
            colors = ax.tripcolor(vertices[:, 0], vertices[:, 1], data["faces"].reshape(-1, 3), vertices[:, 2],
                         shading="gouraud", cmap="terrain", vmin=-0.04, vmax=0.04)
            ax.set_title(f"{result['stage']} / {result['trial']}\nseed {result['terrain_seed']}", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
        for ax in list(axes.flat)[len(rough):]:
            ax.axis("off")
        fig.suptitle("Actual generated rough collision meshes (height colors)")
        fig.tight_layout(rect=(0, 0, 0.92, 0.96))
        color_ax = fig.add_axes((0.94, 0.15, 0.012, 0.7))
        fig.colorbar(colors, cax=color_ax, label="height (m)")
        fig.savefig(folder / "terrain-gallery.png", dpi=140, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--kp", type=float, default=80.0, help="leg PD stiffness, Nm/rad")
    parser.add_argument("--kd", type=float, default=5.0, help="leg PD damping, Nm*s/rad")
    parser.add_argument("--seed", type=int, default=None, help="omit for fresh maps; supply to replay")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (not all(math.isfinite(v) for v in (args.duration, args.kp, args.kd))
            or args.duration <= 1 or args.trials < 1 or args.kp <= 0 or args.kd < 0):
        parser.error("finite duration >1s, positive trials/kp and nonnegative kd are required")
    if args.worker:
        spec = json.loads((args.worker / "scenario.json").read_text(encoding="utf-8"))
        run_trial(spec, args.worker, args.duration)
        return
    seed = secrets.randbelow(2**31) if args.seed is None else args.seed
    if len(set(args.stages)) != len(args.stages):
        parser.error("stages must not repeat")
    specs = [scenario(stage, trial, seed, args.split) for stage in args.stages for trial in range(args.trials)]
    for spec in specs:
        spec.update(kp=args.kp, kd=args.kd)
    folder = args.output.resolve() if args.output else ROOT / "runs/experiments/balance" / f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    manifest = dict(seed=seed, duration=args.duration, controller="default_pose_pd", scope="standing_balance_not_locomotion",
                    scenarios=specs, status="running")
    manifest_path = folder / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    results = []
    for spec in specs:
        trial_folder = folder / f"{spec['stage']}-{spec['trial']:03d}"
        trial_folder.mkdir()
        (trial_folder / "scenario.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
        with (trial_folder / "runtime.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(trial_folder),
                                        "--duration", str(args.duration)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode:
            manifest["status"] = "failed"
            manifest["failed_trial"] = trial_folder.name
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            raise RuntimeError(f"Physics trial failed; inspect {trial_folder / 'runtime.log'}")
        results.append(json.loads((trial_folder / "result.json").read_text(encoding="utf-8")))
        print(f"{trial_folder.name}: {results[-1]['reason']}", flush=True)
    hashes = [r["terrain_sha256"] for r in results if r["terrain_sha256"] != "flat-plane"]
    if len(hashes) != len(set(hashes)):
        manifest["status"] = "failed"
        manifest["error"] = "identical rough geometry"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise RuntimeError("rough trials unexpectedly reused identical geometry")
    manifest["status"] = "completed"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (folder / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(folder, results)
    print(f"Results: {folder}")


if __name__ == "__main__":
    main()
