"""Consolidation preserves frozen bytes, stops before collisions, and retries."""
import importlib.util
import json
from pathlib import Path

import pytest


def test_nested_to_session_and_retry(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("consolidate_runs", Path(__file__).parents[1] / "scripts/consolidate_runs.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "ROOT", tmp_path)
    delivery = tmp_path / "runs/delivery"
    monkeypatch.setattr(m, "DELIVERY", delivery)
    logical = delivery / "session"
    old = logical / "continue-old"
    newest = delivery / "continue-new"
    for run, source in [(logical, None), (old, logical), (newest, old)]:
        m.write(run / "manifest.json", {"level": 0})
        m.write(run / "lineage.json", {"source_run": str(source) if source else None, "session_id": "session"})
    checkpoint = newest / "interrupt_6961.pt"
    checkpoint.write_bytes(b"saved policy and optimizer")
    m.write(newest / "state.json", {"status": "stopped", "user_stopped": True, "completed_updates": 6961, "checkpoint": str(checkpoint)})
    state_bytes = (newest / "state.json").read_bytes()
    (old / "model_500.pt").write_bytes(b"frozen checkpoint")
    boundary = old / "model_500"
    m.write(boundary / "freeze.json", {"checkpoint_name": "model_500.pt", "checkpoint_sha256": m.digest(old / "model_500.pt"), "scopes_due": ["current-stage"]})
    scope = boundary / "current-stage"
    m.write(scope / "evaluation.json", {"success": False})
    m.write(scope / "READY.json", {"complete": True, "files": [{"path": "evaluation.json", "bytes": (scope / "evaluation.json").stat().st_size, "sha256": m.digest(scope / "evaluation.json")}]})
    m.write(delivery / "active-run.json", {"run": str(newest)})
    journal = m.plan()
    journal_path = logical / "migration-journal.json"
    m.write(journal_path, journal)
    target = logical / "runtime/continue-new/interrupt_6961.pt"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"collision")
    with pytest.raises(ValueError, match="Target differs"):
        m.apply(journal_path, journal)
    assert checkpoint.exists()
    target.unlink()
    m.apply(journal_path, journal)
    m.apply(journal_path, journal)
    assert target.read_bytes() == b"saved policy and optimizer"
    assert (target.parent / "state.json").read_bytes() == state_bytes
    assert not old.exists() and not newest.exists()
    assert (logical / "stage_1/model_500/model_500.pt").read_bytes() == b"frozen checkpoint"
    assert m.read(delivery / "active-run.json")["run"] == str(target.parent)
    assert m.read(journal_path)["status"] == "complete"
    m.write(delivery / "active-run.json", {"run": str(logical / "runtime/later-execution")})
    with pytest.raises(ValueError, match="newer active execution"):
        m.apply(journal_path, journal)
    assert m.read(delivery / "active-run.json")["run"].endswith("later-execution")
