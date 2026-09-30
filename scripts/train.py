"""Thin entrypoint over Isaac Lab's official RSL-RL trainer."""
from __future__ import annotations
import sys

from loadshift_q.isaac import register_tasks

def main() -> None:
    register_tasks()
    from isaaclab_rl.entrypoints.backends.train_rsl_rl import run
    argv = [
        "--task", "LoadShift-Q-Rough-Anymal-C-v0",
        "--physics", "newton_mjwarp",
        *sys.argv[1:],
    ]
    run(argv)

if __name__ == "__main__":
    main()
