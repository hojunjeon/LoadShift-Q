"""Headless or live GUI PPO training, checkpoint playback, and video recording."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import sys

ROOT = Path(__file__).resolve().parents[1]
TASK = "LoadShift-Q-Rough-Anymal-C-v0"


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
    argv = ["--rl_library", "rsl_rl", "--task", args.task,
            "physics=newton_mjwarp", "--seed", str(seed),
            "--num_envs", str(args.num_envs or ((8 if args.gui else 32) if args.mode == "train" else 1))]
    if args.mode == "train":
        argv += (["--viz", "newton_gl", "--max_visible_envs", "1", "env.gui_training=True"] if args.gui
                 else ["--headless", "--viz", "none"])
        argv += ["--logger", "tensorboard",
                 "--experiment_name", "loadshift_q", "--max_iterations", str(args.iterations),
                 f"agent.save_interval={args.save_interval}"]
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


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("mode", choices=("train", "replay", "video", "status"))
    result.add_argument("--task", default=TASK)
    result.add_argument("--checkpoint", help="Local file; replay/video default to latest LoadShift-Q checkpoint.")
    result.add_argument("--num-envs", type=positive)
    result.add_argument("--gui", action="store_true", help="Show live training in Newton GUI; default 8 envs, 1 visible.")
    result.add_argument("--legacy", action="store_true", help="Use the historical rail task; default training uses box delivery and 500 boundaries.")
    result.add_argument("--iterations", type=positive, default=1500)
    result.add_argument("--save-interval", type=positive, default=50)
    result.add_argument("--video-steps", type=positive, default=500)
    result.add_argument("--seed", type=int)
    result.add_argument("--dry-run", action="store_true", help="Print the native arguments without starting simulation.")
    return result


def main() -> int:
    p = parser()
    args = p.parse_args()
    if args.seed is not None and not 0 <= args.seed < 2**31:
        p.error("--seed must be in 0..2147483647")
    if args.mode=="train" and not args.legacy:
        if args.iterations!=1500 or args.save_interval!=50 or args.num_envs not in (None,1):
            p.error("Delivery uses absolute 500 boundaries and one env for fresh episode meshes; use --legacy for the old rail runner")
        delivery=["train"]+(["--gui"] if args.gui else [])
        if args.seed is not None:delivery += ["--seed",str(args.seed)]
        if args.checkpoint:delivery += ["--checkpoint",args.checkpoint]
        if args.dry_run:
            print(json.dumps({"entrypoint":"scripts/delivery_workflow.py","argv":delivery,"first_boundary":500,"num_envs":1}));return 0
        from delivery_workflow import main as delivery_main
        sys.argv=["delivery_workflow.py",*delivery]
        delivery_main();return 0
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
