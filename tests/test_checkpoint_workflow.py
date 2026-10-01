"""Check workflow boundaries without starting a GPU simulator."""
import json
from pathlib import Path
import runpy
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
workflow = runpy.run_path(str(ROOT / "scripts/checkpoint_workflow.py"))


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


def test_default_train_forwards_continuous_delivery_and_keeps_historical_flags_legacy_only(monkeypatch, capsys):
    """CPU only: delivery_workflow is a call-capped fake, so a wrong forward fails fast and never starts a simulator."""
    calls = []

    def delivery_main():
        calls.append(list(sys.argv))
        assert len(calls) <= 1, "train must reach the delivery pipeline exactly once"

    fake = types.ModuleType("delivery_workflow")
    fake.main = delivery_main
    monkeypatch.setitem(sys.modules, "delivery_workflow", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["checkpoint_workflow.py", *argv])
        return workflow["main"]()

    profile = json.loads((ROOT / "configs/gui_learning.json").read_text(encoding="utf-8"))
    assert run("train", "--gui", "--seed", "7") == 0
    assert calls == [["delivery_workflow.py", "train", "--gui", "--seed", "7"]]
    plan = json.loads(capsys.readouterr().out)
    assert plan["argv"] == ["train", "--gui", "--seed", "7"]
    assert plan["num_envs"] == profile["num_envs"] != 1 and plan["num_envs_source"] == "configs/gui_learning.json"
    assert plan["counter"] == "stage-local" and "first_boundary" not in plan
    assert (plan["current_stage_evidence_every"], plan["full_sweep_every"]) == (500, 10000)

    calls.clear()
    assert run("train", "--gui", "--dry-run") == 0 and calls == []
    assert json.loads(capsys.readouterr().out)["argv"] == ["train", "--gui"]

    # Historical options never become stop limits or a profile override on the delivery path.
    for flags in (["--iterations", "10"], ["--save-interval", "5"], ["--num-envs", "1"],
                  ["--num-envs", str(profile["num_envs"])], ["--task", "Other-v0"]):
        with pytest.raises(SystemExit) as refused:
            run("train", "--gui", *flags)
        assert refused.value.code == 2 and calls == []
    capsys.readouterr()

    # The rail runner keeps its options and defaults.
    assert run("train", "--legacy", "--gui", "--iterations", "2", "--save-interval", "1", "--num-envs", "4", "--dry-run") == 0
    rail = json.loads(capsys.readouterr().out)["argv"]
    assert rail[rail.index("--max_iterations") + 1] == "2" and "agent.save_interval=1" in rail
    assert rail[rail.index("--num_envs") + 1] == "4"
    assert run("train", "--legacy", "--dry-run") == 0
    rail = json.loads(capsys.readouterr().out)["argv"]
    assert rail[rail.index("--max_iterations") + 1] == "1500" and "agent.save_interval=50" in rail
    assert rail[rail.index("--task") + 1] == workflow["TASK"] and rail[rail.index("--num_envs") + 1] == "32"
    assert calls == []


def test_delivery_train_never_forwards_a_checkpoint_but_legacy_still_resumes_one(monkeypatch, capsys, tmp_path):
    """A delivery policy started through the wrapper would skip the count, lineage and human-stop checks of continue/correct/resume."""
    calls = []
    fake = types.ModuleType("delivery_workflow")
    fake.main = lambda: calls.append(list(sys.argv))
    monkeypatch.setitem(sys.modules, "delivery_workflow", fake)
    monkeypatch.setattr(sys, "path", list(sys.path))
    checkpoint = tmp_path / "model_1500.pt"
    checkpoint.write_bytes(b"path-resolution-only")

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["checkpoint_workflow.py", *argv])
        return workflow["main"]()

    parse = workflow["parser"]().parse_args
    assert "--checkpoint" not in workflow["delivery_argv"](parse(["train", "--seed", "3", "--checkpoint", str(checkpoint)]))
    for extra in ([], ["--dry-run"], ["--gui"], ["--seed", "9"]):
        with pytest.raises(SystemExit) as refused:
            run("train", "--checkpoint", str(checkpoint), *extra)
        assert refused.value.code == 2
    assert calls == []
    error = capsys.readouterr().err
    assert "continue, correct or resume" in error and "--legacy" in error
    # Only the historical rail runner still takes a checkpoint.
    assert run("train", "--legacy", "--checkpoint", str(checkpoint), "--dry-run") == 0
    rail = json.loads(capsys.readouterr().out)["argv"]
    assert rail[rail.index("--checkpoint") + 1] == str(checkpoint.resolve()) and calls == []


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
