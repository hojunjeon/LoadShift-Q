"""Named hardware modes (고성능모드 / 저소음모드). A mode changes speed, CPU load and noise only, never the PPO profile."""
import json
import subprocess
from pathlib import Path

MODES_PATH = Path(__file__).resolve().parents[2]/"configs"/"power-modes.json"


def resolve(name, path=MODES_PATH):
    """The mode record for a mode name or alias, with its canonical name."""
    modes = json.loads(Path(path).read_text(encoding="utf-8"))["modes"]
    key = str(name).strip()
    for canonical, mode in modes.items():
        if key == canonical or key.lower() in (a.lower() for a in mode["aliases"]):
            return {"name": canonical, **mode}
    raise ValueError(f"Unknown power mode {name!r}; use one of {list(modes)}")


def gpu_power_limit_w():
    """The GPU power limit the OS currently requests, from nvidia-smi; None when unreadable."""
    try:
        text = subprocess.run(["nvidia-smi", "-q", "-d", "POWER"], capture_output=True, text=True, timeout=20).stdout
        # The OS-requested limit is stable; the current limit moves with boost and temperature.
        for key in ("Requested Power Limit", "Current Power Limit"):
            for line in text.splitlines():
                if key in line:return float(line.split(":")[1].split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return None


def check(mode, limit=None):
    """Whether the OS power mode matches the named mode. The trainer records the result and never changes OS settings."""
    limit = gpu_power_limit_w() if limit is None else limit
    low, high = mode.get("gpu_power_limit_w_min"), mode.get("gpu_power_limit_w_max")
    ok = limit is not None and (low is None or limit >= low) and (high is None or limit <= high)
    return {"mode": mode["name"], "gpu_power_limit_w": limit, "os_mode_matches": ok, "tile_workers": mode["tile_workers"], "num_envs": mode["num_envs"],
            "expected": mode["expected"]}
