"""Plan/apply byte-preserving consolidation of the stopped active session.

Default only writes a hash inventory. --apply consumes that inventory, never
recalculates it after a partial move. No checkpoint or evidence JSON is rewritten.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DELIVERY = ROOT / "runs/delivery"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def checked(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Outside workspace: {path}")
    return path


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def intact(path, entry):
    return path.is_file() and path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"]


def no_workers():
    # Return PIDs only; command lines/prompts can contain private data.
    command = "Get-CimInstance Win32_Process | Where-Object { ($_.Name -like 'python*' -and $_.CommandLine -match 'scripts[/\\\\]delivery_workflow.py') -or ($_.Name -like '*powershell*' -and $_.CommandLine -match '-File\\s+.*gui_learning\\.ps1.*-Mode\\s+ControllerLauncher') } | Select-Object -ExpandProperty ProcessId"
    result = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True, check=True)
    if result.stdout.strip():
        raise RuntimeError("Training/controller process still exists: " + result.stdout.strip())


def chain(active):
    runs, seen = [], set()
    run = checked(active)
    while run:
        if run in seen:
            raise ValueError("Cyclic run lineage")
        seen.add(run)
        runs.append(run)
        lineage = read(run / "lineage.json") if (run / "lineage.json").exists() else {}
        source = lineage.get("source_run")
        run = checked(source) if source else (run.parent if (run.parent / "manifest.json").exists() else None)
    return list(reversed(runs))


def plan():
    active = read(DELIVERY / "active-run.json")
    if (Path(active["run"]) / "run-link.json").exists():
        raise ValueError("Active session is already consolidated; reuse its completed journal only for verification")
    runs = chain(active["run"])
    state = read(runs[-1] / "state.json")
    if not state.get("user_stopped") or state.get("status") != "stopped":
        raise RuntimeError("Explicit user-stopped state required")
    session = read(runs[-1] / "lineage.json").get("session_id") or runs[0].name
    if not re.fullmatch(r"[\w-]+", session):
        raise ValueError("Unsafe session ID")
    logical = checked(DELIVERY / session)
    entries, redirects, links, boundaries = [], [], [], []
    destinations = {}

    def route(source, target):
        source, target = checked(source), checked(target)
        redirects.append({"from": str(source), "to": str(target)})
        files = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.is_file())
        for file in files:
            if file.is_symlink():
                raise ValueError(f"Symlink source: {file}")
            destination = target if source.is_file() else target / file.relative_to(source)
            entry = {"from": str(file), "to": str(checked(destination)), "bytes": file.stat().st_size, "sha256": digest(file)}
            previous = destinations.get(str(destination))
            if previous and (previous["sha256"], previous["bytes"]) != (entry["sha256"], entry["bytes"]):
                raise ValueError(f"Destination collision: {destination}")
            if destination.exists() and not intact(destination, entry):
                raise ValueError(f"Existing target differs: {destination}")
            destinations[str(destination)] = entry
            entries.append(entry)

    for i, run in enumerate(runs):
        manifest = read(run / "manifest.json")
        level = int(manifest.get("level", manifest.get("stage", 1) - 1))
        runtime = logical / "runtime" / run.name
        links.append({"path": str(runtime / "run-link.json"), "value": {
            "session_id": session, "logical_run": str(logical), "execution_id": run.name,
            "source_run": str(logical / "runtime" / runs[i-1].name) if i else None,
            "original_run": str(run), "level": level, "stage": level+1,
            "stage_root": str(logical / f"stage_{level+1}")}})
        redirects.append({"from": str(run), "to": str(runtime)})
        for item in sorted(run.iterdir()):
            if item in runs:
                continue
            match = re.fullmatch(r"model_(\d+)(\.pt)?", item.name)
            if match:
                count = int(match[1])
                target = logical / f"stage_{level+1}" / f"model_{count}"
                if match[2]:
                    target = target / item.name
                else:
                    freeze = read(item / "freeze.json")
                    checkpoint = run / freeze["checkpoint_name"]
                    if digest(checkpoint) != freeze["checkpoint_sha256"]:
                        raise ValueError(f"Frozen checkpoint mismatch: {checkpoint}")
                    for scope in freeze.get("scopes_due", []):
                        if not (item / scope / "READY.json").exists():
                            raise ValueError(f"Unfinished boundary: {item / scope}")
                    for ready in item.rglob("READY.json"):
                        data = read(ready)
                        if not data.get("complete"):
                            raise ValueError(f"Incomplete READY: {ready}")
                        for f in data.get("files", []):
                            source_file = checked(ready.parent / f["path"])
                            if not intact(source_file, f):
                                raise ValueError(f"READY file mismatch: {source_file}")
                    boundaries.append({"stage": level+1, "count": count, "source": str(item), "target": str(target)})
            elif item.name.endswith(".log") or item.name == "controller-turns":
                target = ROOT / "logs/learning" / session / run.name / item.name
            elif item.is_dir() and item.name not in {"git", "gui", "training-windows"}:
                target = logical / "diagnostics" / run.name / item.name
            else:
                target = runtime / item.name
            route(item, target)
    return {"schema": "run-consolidation-v1", "status": "planned", "session_id": session,
            "logical_run": str(logical), "active_before": active, "state_before": state,
            "active_execution": str(logical / "runtime" / runs[-1].name),
            "original_runs": [str(p) for p in runs], "entries": entries,
            "redirects": redirects, "links": links, "boundaries": boundaries}


def apply(journal_path, journal):
    current = read(DELIVERY / "active-run.json")
    permitted = {journal["active_before"]["run"], journal["active_execution"]}
    if current.get("run") not in permitted:
        raise ValueError("A newer active execution exists; this migration must not replace its pointer")
    entries = journal["entries"]
    mapped = {e["from"]: e["to"] for e in entries}
    original_state = checked(Path(journal["active_before"]["run"]) / "state.json")
    state_path = original_state if original_state.exists() else checked(mapped[str(original_state)])
    if not read(state_path).get("user_stopped"):
        raise RuntimeError("User-stopped state no longer holds")
    # Validate the whole plan before moving its first file, and again on retry.
    for e in entries:
        source, target = checked(e["from"]), checked(e["to"])
        if source.exists() and not intact(source, e):
            raise ValueError(f"Source changed after planning: {source}")
        if target.exists() and not intact(target, e):
            raise ValueError(f"Target differs: {target}")
        if not source.exists() and not intact(target, e):
            raise ValueError(f"Missing source and verified target: {source}")
    journal["status"] = "moving"
    write(journal_path, journal)
    for e in entries:
        source, target = checked(e["from"]), checked(e["to"])
        if source == target or not source.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            # A matching collision is a retry/duplicate, verified above.
            source.unlink()
        else:
            os.replace(source, target)
        if not intact(target, e):
            raise RuntimeError(f"Post-move verification failed: {target}")
    for link in journal["links"]:
        write(checked(link["path"]), link["value"])
    registry = DELIVERY / "path-redirects.json"
    previous = read(registry).get("redirects", []) if registry.exists() else []
    combined = {r["from"]: r for r in previous + journal["redirects"]}
    write(registry, {"schema": "run-path-redirects-v1", "redirects": list(combined.values())})
    logical = checked(journal["logical_run"])
    write(logical / "run.json", {"session_id": journal["session_id"], "active_execution": journal["active_execution"], "status": "user_stopped"})
    active = dict(journal["active_before"], run=journal["active_execution"], logical_run=str(logical), session_id=journal["session_id"])
    # Preserve old embedded evidence paths; resolve_path translates them.
    active["evidence_index"] = str(Path(journal["active_execution"]) / "evidence-index.json")
    write(DELIVERY / "active-run.json", active)
    # Only empty containers, deepest first. Never delete evidence recursively.
    for old in sorted((checked(p) for p in journal["original_runs"]), key=lambda p: len(p.parts), reverse=True):
        if not old.exists():
            continue
        for directory, dirs, files in os.walk(old, topdown=False):
            p = checked(directory)
            if p == logical or p.is_relative_to(logical / "runtime") or p.is_relative_to(logical / "diagnostics") or any(p.is_relative_to(logical / f"stage_{b['stage']}") for b in journal["boundaries"]):
                continue
            try:
                p.rmdir()
            except OSError:
                pass
    for e in entries:
        if not intact(checked(e["to"]), e):
            raise RuntimeError(f"Final inventory mismatch: {e['to']}")
    journal["status"] = "complete"
    journal["verified_files"] = len(entries)
    write(journal_path, journal)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true")
    p.add_argument("--journal", type=Path)
    args = p.parse_args()
    no_workers()
    sys.path.insert(0, str(ROOT / "vendor/IsaacLab/.venv/Lib/site-packages"))
    from filelock import FileLock
    with ExitStack() as stack:
        stack.enter_context(FileLock(str(DELIVERY / "gpu.lock"), timeout=0))
        # Native controller holds this file with FileShare.None on Windows.
        stack.enter_context((DELIVERY / "controller.lock").open("a+b"))
        if args.apply:
            if not args.journal:
                p.error("--apply requires the previously written --journal")
            journal_path = checked(args.journal)
            journal = read(journal_path)
            apply(journal_path, journal)
        else:
            journal = plan()
            journal_path = checked(args.journal or Path(journal["logical_run"]) / "migration-journal.json")
            if journal_path.exists():
                raise FileExistsError("Existing journal preserved; use --apply or choose another --journal")
            write(journal_path, journal)
        print(json.dumps({"status": journal["status"], "journal": str(journal_path), "files": len(journal["entries"]), "bytes": sum(e["bytes"] for e in journal["entries"]), "boundaries": len(journal["boundaries"]), "user_stopped": journal["state_before"]["user_stopped"], "completed_updates": journal["state_before"]["completed_updates"]}))


if __name__ == "__main__":
    main()
