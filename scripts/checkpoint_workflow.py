"""Headless or live GUI PPO training, checkpoint playback, and video recording.

`train` forwards to the continuous delivery pipeline (scripts/delivery_workflow.py); `--legacy` keeps the historical rail runner.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]
TASK = "LoadShift-Q-Rough-Anymal-C-v0"
PROFILE = ROOT / "configs/gui_learning.json"
LEGACY_ITERATIONS = 1500
LEGACY_SAVE_INTERVAL = 50
# Options only the historical rail runner understands. The continuous delivery pipeline has no iteration limit and takes
# its environment count from the frozen profile, so there they are errors, never reinterpreted as limits or overrides.
LEGACY_ONLY = (("task", "--task"), ("num_envs", "--num-envs"), ("iterations", "--iterations"), ("save_interval", "--save-interval"))


def prepare_hidden_gl() -> None:
    """Initialize Windows WGL before Newton's headless EGL flag; its window stays hidden."""
    if sys.platform == "win32":
        import pyglet
        pyglet.options["headless"] = False
        import pyglet.gl
        import pyglet.window


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def checkpoints(root: Path = ROOT) -> list[Path]:
    return sorted(
        (p for p in (root / "logs/rsl_rl/loadshift_q").glob("*/model_*.pt")
         if p.is_file() and p.stat().st_size > 0),
        key=lambda p: p.stat().st_mtime_ns,
    )


def resolve_checkpoint(value: str | None, root: Path = ROOT) -> Path:
    if value is None:
        found = checkpoints(root)
        if not found:
            raise FileNotFoundError("No LoadShift-Q checkpoint; train first or pass --checkpoint.")
        return found[-1]
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty checkpoint: {path}")
    return path.resolve()


def backend_args(args: argparse.Namespace, root: Path = ROOT) -> list[str]:
    if args.gui and args.mode != "train":
        raise ValueError("--gui is only supported with train; use replay to view a checkpoint")
    seed = args.seed if args.seed is not None else (
        secrets.randbelow(2**31) if args.mode == "train" else 20260930
    )
    argv = ["--rl_library", "rsl_rl", "--task", args.task or TASK,
            "physics=newton_mjwarp", "--seed", str(seed),
            "--num_envs", str(args.num_envs or ((8 if args.gui else 32) if args.mode == "train" else 1))]
    if args.mode == "train":
        argv += (["--viz", "newton_gl", "--max_visible_envs", "1", "env.gui_training=True"] if args.gui
                 else ["--headless", "--viz", "none"])
        argv += ["--logger", "tensorboard",
                 "--experiment_name", "loadshift_q",
                 "--max_iterations", str(args.iterations or LEGACY_ITERATIONS),
                 f"agent.save_interval={args.save_interval or LEGACY_SAVE_INTERVAL}"]
        if args.checkpoint:
            argv += ["--checkpoint", str(resolve_checkpoint(args.checkpoint, root))]
    else:
        argv += ["--checkpoint", str(resolve_checkpoint(args.checkpoint, root)), "--viz", "newton_gl"]
        if args.mode == "video":
            argv += ["--headless", "--video", "--video_length", str(args.video_steps),
                     "--video_interval", "0"]
        else:
            argv += ["--real-time"]
    return argv


def delivery_argv(args: argparse.Namespace) -> list[str]:
    """Arguments forwarded to `delivery_workflow.py train`. None of them can reach the frozen profile.

    A checkpoint is never forwarded: it would start a delivery policy outside the stage-local count, lineage and human-stop checks.
    """
    argv = ["train"] + (["--gui"] if args.gui else [])
    if args.seed is not None:
        argv += ["--seed", str(args.seed)]
    return argv


def delivery_plan(argv: list[str], profile: Path = PROFILE) -> dict:
    """The forwarded command plus what it will run with, read from the frozen profile and the pipeline's own constants."""
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.append(src)
    from loadshift_q.training_gate import BOUNDARY_INTERVAL, PIPELINE, SWEEP_INTERVAL
    return {"entrypoint": "scripts/delivery_workflow.py", "argv": argv, "pipeline": PIPELINE,
            "num_envs": json.loads(profile.read_text(encoding="utf-8"))["num_envs"], "num_envs_source": "configs/gui_learning.json",
            "counter": "stage-local", "current_stage_evidence_every": BOUNDARY_INTERVAL, "full_sweep_every": SWEEP_INTERVAL}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("mode", choices=("train", "replay", "video", "status"))
    result.add_argument("--task", help="Rail registry task, for replay/video or train --legacy. Delivery train rejects it.")
    result.add_argument("--checkpoint", help="Local file; replay/video default to latest LoadShift-Q rail checkpoint, train --legacy resumes it. Delivery train rejects it: restart a delivery policy with scripts/delivery_workflow.py continue, correct or resume.")
    result.add_argument("--num-envs", type=positive, help="Rail environment count, for replay/video or train --legacy. Delivery train rejects it and uses num_envs from configs/gui_learning.json.")
    result.add_argument("--gui", action="store_true", help="Show live training in the Newton GUI with 1 visible environment (rail default 8 envs, delivery frozen-profile num_envs).")
    result.add_argument("--legacy", action="store_true", help="Run train on the historical rail runner. Without it, train forwards to the continuous delivery pipeline, which rejects --task/--num-envs/--iterations/--save-interval.")
    result.add_argument("--iterations", type=positive, help=f"Rail PPO updates (default {LEGACY_ITERATIONS}), train --legacy only. The delivery pipeline has no iteration limit and rejects it.")
    result.add_argument("--save-interval", type=positive, help=f"Rail checkpoint period (default {LEGACY_SAVE_INTERVAL}), train --legacy only. Delivery freezes model_<N>.pt at stage-local 500/10000 updates and rejects it.")
    result.add_argument("--video-steps", type=positive, default=500)
    result.add_argument("--seed", type=int, help="Delivery: master seed, default 20260930 from delivery_workflow.py. Rail train: fresh random seed when omitted.")
    result.add_argument("--dry-run", action="store_true", help="Print the forwarded delivery command with its frozen-profile values, or the native rail arguments, without starting simulation.")
    return result


def main() -> int:
    p = parser()
    args = p.parse_args()
    if args.seed is not None and not 0 <= args.seed < 2**31:
        p.error("--seed must be in 0..2147483647")
    if args.mode == "train" and not args.legacy:
        given = [flag for name, flag in LEGACY_ONLY if getattr(args, name) is not None]
        if given:
            p.error(f"{', '.join(given)} apply only with --legacy (the historical rail runner). The continuous delivery pipeline "
                    "has no iteration limit, takes num_envs from the frozen configs/gui_learning.json and freezes model_<N>.pt "
                    "at stage-local 500/10000 updates.")
        if args.checkpoint:
            p.error("--checkpoint is not forwarded to the delivery pipeline: a delivery policy would start outside its stage-local count, "
                    "lineage and human-stop checks. Restart a delivery run with scripts/delivery_workflow.py continue, correct or resume "
                    "(or pass --legacy for the historical rail runner).")
        argv = delivery_argv(args)
        print(json.dumps(delivery_plan(argv), indent=2), flush=True)
        if args.dry_run:
            return 0
        from delivery_workflow import main as delivery_main
        sys.argv = ["delivery_workflow.py", *argv]
        delivery_main()
        return 0
    try:
        argv = backend_args(args) if args.mode != "status" or args.gui else None
    except (FileNotFoundError, ValueError) as exc:
        p.error(str(exc))
    if args.mode == "status":
        found = checkpoints()
        print(json.dumps({"count": len(found), "latest": str(found[-1]) if found else None,
                          "checkpoints": [{"path": str(path), "bytes": path.stat().st_size,
                                           "modified_unix": path.stat().st_mtime}
                                          for path in found[-10:]]}, indent=2))
        return 0
    print(json.dumps({"mode": args.mode, "argv": argv}, indent=2), flush=True)
    if args.dry_run:
        return 0
    os.chdir(ROOT)
    os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
    if args.mode == "video":
        prepare_hidden_gl()
    import warp as wp
    wp.config.enable_backward = False
    from loadshift_q.isaac import register_tasks
    register_tasks()
    from isaaclab_rl.entrypoints import run_play_cli, run_train_cli
    return (run_train_cli if args.mode == "train" else run_play_cli)(argv)


if __name__ == "__main__":
    raise SystemExit(main())
