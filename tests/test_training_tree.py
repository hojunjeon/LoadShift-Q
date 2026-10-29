"""training/ layout (2026-10-11): readable checkpoint names, trainlog versions, byte-preserving layout, readable execution names."""
import hashlib
import json
from datetime import datetime

import pytest

from loadshift_q import training_tree as tt


def test_names_and_versions_follow_the_trainlog():
    entries = [(datetime(2026, 10, 10, 17, 30), 57, "posture"), (datetime(2026, 10, 11, 2, 34), 58, "goal reach"), (datetime(2026, 10, 12, 9, 0), 59, "speed")]
    assert tt.version("2026-10-11T17:13:00+09:00", 58, entries) == 58
    assert tt.version("2026-10-12T10:00:00+09:00", 58, entries) == 59
    assert tt.version("2026-10-11T01:00:00+09:00", 58, entries) == 58  # never below the lineage's first entry
    assert tt.version("2026-10-10T22:46:00+09:00", 1, entries) == 57
    assert tt.checkpoint_name("model_2000", 58) == "u2000-v058" and tt.checkpoint_name("model_10500", 41) == "u10500-v041"
    assert tt.checkpoint_name("manual-exam_772", 3) == "u0772-exam-v003"
    with pytest.raises(ValueError):tt.checkpoint_name("full-sweep", 1)


def test_build_keeps_every_byte_and_pulls_out_model_and_videos(tmp_path):
    src = tmp_path/"model_500";sweep = src/"full-sweep"
    for k in range(2):
        (sweep/f"trial-{k}").mkdir(parents=True);(sweep/f"trial-{k}/mission-labeled.mp4").write_bytes(b"video%d" % k)
        (sweep/f"trial-{k}/mission_0000.mp4").write_bytes(b"raw%d" % k);(sweep/f"trial-{k}/timeseries.json").write_text("[]")
    (src/"model_500.pt").write_bytes(b"policy");(sweep/"evaluation.json").write_text(json.dumps({"trials": [{"arrived": True}, {"arrived": False}]}))
    window = tmp_path/"episodes-0-500.json";window.write_text(json.dumps([{"x": 1}]*100))
    before = {p.relative_to(src).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in src.rglob("*") if p.is_file()}
    target = tmp_path/"training/02-goal-reach/stage1/u0500-v058"
    records = tt.build(src, target, move=True)
    assert not src.exists() and (target/"model.pt").read_bytes() == b"policy"
    assert (target/"mission-1.mp4").read_bytes() == b"video0" and (target/"mission-2.mp4").read_bytes() == b"video1"
    assert (target/"data/full-sweep/trial-0/mission_0000.mp4").read_bytes() == b"raw0"
    assert {r["from"]: r["sha256"] for r in records} == before
    layout = json.loads((target/"data/layout.json").read_text(encoding="utf-8"))
    assert {r["to"] for r in layout["files"]} >= {"model.pt", "mission-1.mp4", "data/full-sweep/evaluation.json"}
    tt.write_summary(target, "02-goal-reach", 1, target.name)
    summary = (target/"summary.md").read_text(encoding="utf-8")
    assert "u0500-v058" in summary and "| 1 |" in summary and "도착" in summary and "미도착" in summary and "심사 전" in summary


def test_training_windows_are_recorded_not_published(tmp_path, monkeypatch):
    run = tmp_path/"runs/delivery/goal-reach-20261011";model = run/"stage_1/model_500";(model/"training-windows").mkdir(parents=True)
    (model/"model_500.pt").write_bytes(b"p");(model/"freeze.json").write_text(json.dumps({"frozen_at": "2026-10-11T06:10:00+09:00"}))
    (model/"training-windows/episodes-0-37.json").write_text("[]")
    window = tmp_path/"episodes-37-500.json";window.write_bytes(b'[{"a": 1}]'*1000)
    monkeypatch.setattr(tt, "TREE", tmp_path/"training")
    monkeypatch.setattr(tt, "trainlog_entries", lambda root=None: [(datetime(2026, 10, 11, 2, 34), 58, "goal reach")])
    target = tt.publish(model, "goal-reach-20261011", [window])
    assert target == tmp_path/"training/02-goal-reach/stage1/u0500-v058" and (model/"model_500.pt").is_file()  # publish copies
    assert not (target/"data/training-windows").exists() and window.is_file()
    layout = {r["from"]: r for r in json.loads((target/"data/layout.json").read_text(encoding="utf-8"))["files"]}
    assert layout[str(window)]["to"] is None and layout[str(window)]["sha256"] == hashlib.sha256(window.read_bytes()).hexdigest()
    assert layout["training-windows/episodes-0-37.json"]["to"] is None
    assert (tmp_path/"training/README.md").is_file() and (tmp_path/"training/02-goal-reach/README.md").is_file()


def test_publish_leaves_png_frames_in_the_source(tmp_path, monkeypatch):
    run = tmp_path/"runs/delivery/goal-reach-20261011";model = run/"stage_1/model_500";frames = model/"operator-review/video-frames"
    frames.mkdir(parents=True);(frames/"m0-001.png").write_bytes(b"png");(model/"full-sweep/trial-0").mkdir(parents=True)
    (model/"full-sweep/trial-0/frame-0000.PNG").write_bytes(b"png");(frames/"m0-002.jpg").write_bytes(b"jpg");(model/"model_500.pt").write_bytes(b"p")
    (model/"freeze.json").write_text(json.dumps({"frozen_at": "2026-10-11T06:10:00+09:00"}))
    monkeypatch.setattr(tt, "TREE", tmp_path/"training")
    monkeypatch.setattr(tt, "trainlog_entries", lambda root=None: [(datetime(2026, 10, 11, 2, 34), 58, "goal reach")])
    target = tt.publish(model, "goal-reach-20261011")
    assert not [p for p in target.rglob("*") if p.suffix.lower() in (".png", ".jpg")] and (frames/"m0-001.png").is_file()
    layout = {r["from"]: r for r in json.loads((target/"data/layout.json").read_text(encoding="utf-8"))["files"]}
    assert layout["operator-review/video-frames/m0-001.png"]["to"] is None and layout["full-sweep/trial-0/frame-0000.PNG"]["sha256"]
    assert layout["model_500.pt"]["to"] == "model.pt"


def test_execution_folders_get_readable_ordered_names(tmp_path):
    from pathlib import Path
    # delivery_workflow imports Isaac Lab; run only this pure helper.
    source = (Path(__file__).resolve().parents[1]/"scripts/delivery_workflow.py").read_text(encoding="utf-8")
    start = source.index("def execution_name(");end = source.index("\ndef create_execution(")
    namespace = {"Path": Path};exec(source[start:end], namespace)
    runtime = tmp_path/"runtime";runtime.mkdir()
    assert namespace["execution_name"](runtime, "train", 1, 0) == "01-train-s1-u0000"
    (runtime/"01-train-s1-u0000").mkdir();(runtime/"continue-s1-u37-1791654871635494800").mkdir()
    assert namespace["execution_name"](runtime, "continue", 1, 1312) == "03-continue-s1-u1312"


def test_install_refuses_an_incomplete_copy_and_keeps_identical_locked_files(tmp_path):
    target = tmp_path/"u2000-v058";(target/"data").mkdir(parents=True)
    (target/"model.pt").write_bytes(b"p");(target/"data/evaluation.json").write_text("{}")
    empty = tmp_path/"u2000-v058.partial";empty.mkdir();(empty/"model.pt").write_bytes(b"p")
    with pytest.raises(RuntimeError):tt.install(empty, target)  # a drained staging copy must not delete the evidence
    assert (target/"data/evaluation.json").is_file()
    full = tmp_path/"u2000-v058.partial2";(full/"data").mkdir(parents=True)
    (full/"model.pt").write_bytes(b"p");(full/"data/evaluation.json").write_text('{"new": 1}');(full/"data/layout.json").write_text("{}")
    tt.install(full, target)
    assert (target/"data/evaluation.json").read_text() == '{"new": 1}' and (target/"data/layout.json").is_file() and not full.exists()
