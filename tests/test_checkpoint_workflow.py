"""Check workflow boundaries without starting a GPU simulator."""
from pathlib import Path
import runpy

import pytest

workflow = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/checkpoint_workflow.py"))


def test_training_and_playback_have_separate_rendering(tmp_path):
    checkpoint = tmp_path / "model_50.pt"
    checkpoint.write_bytes(b"path-resolution-only")
    parse = workflow["parser"]().parse_args
    command = workflow["backend_args"]
    train = command(parse(["train", "--seed", "42"]))
    assert "--headless" in train and train[train.index("--viz") + 1] == "none"
    assert "--video" not in train and "agent.save_interval=50" in train
    gui = command(parse(["train", "--gui", "--seed", "42"]))
    assert "--headless" not in gui and gui[gui.index("--viz") + 1] == "newton_gl"
    assert gui[gui.index("--num_envs") + 1] == "8"
    assert gui[gui.index("--max_visible_envs") + 1] == "1"
    assert "env.gui_training=True" in gui and "env.gui_training=True" not in train
    assert "--checkpoint" not in gui and "agent.save_interval=50" in gui
    with pytest.raises(ValueError):
        command(parse(["replay", "--gui", "--checkpoint", str(checkpoint)]))
    replay = command(parse(["replay", "--checkpoint", str(checkpoint)]))
    assert "--headless" not in replay and "newton_gl" in replay and "--video" not in replay
    video = command(parse(["video", "--checkpoint", str(checkpoint), "--video-steps", "100"]))
    assert "--headless" in video and "newton_gl" in video and "--video" in video
    assert video[video.index("--video_length") + 1] == "100"


def test_missing_checkpoint_does_not_start_or_substitute_pretrained(tmp_path):
    with pytest.raises(FileNotFoundError):
        workflow["resolve_checkpoint"](None, tmp_path)
    run = tmp_path / "logs/rsl_rl/loadshift_q/run"
    run.mkdir(parents=True)
    (run / "model_0.pt").touch()
    with pytest.raises(FileNotFoundError):
        workflow["resolve_checkpoint"](None, tmp_path)
    checkpoint = run / "model_50.pt"
    checkpoint.write_bytes(b"path-resolution-only")
    assert workflow["resolve_checkpoint"](None, tmp_path) == checkpoint
