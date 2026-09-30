import gymnasium as gym

TASK_ID = "LoadShift-Q-Rough-Anymal-C-v0"

def register_tasks() -> None:
    if TASK_ID in gym.registry:
        return
    gym.register(
        id=TASK_ID,
        entry_point="loadshift_q.isaac.environment:LoadShiftQEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": "loadshift_q.isaac.env_cfg:LoadShiftQRoughEnvCfg",
            "rsl_rl_cfg_entry_point": "loadshift_q.isaac.rsl_rl_cfg:LoadShiftQPPORunnerCfg",
        },
    )
