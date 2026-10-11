"""training/ result tree: migrate the old artifacts/training publications once, publish a frozen checkpoint, rebuild the indexes (2026-10-11).

  python scripts/training_tree.py migrate [--apply]      artifacts/training -> training/ (moves, byte checks, migration record)
  python scripts/training_tree.py publish <runs/.../stage_S/model_N> [--window <runs/.../episodes-A-B.json> ...]
  python scripts/training_tree.py index
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from loadshift_q import training_tree as tt  # noqa: E402

OLD = ROOT/"artifacts/training"
EARLY = ("stage-1-20260930-2136", "stage-1-fresh-20260930-230040")


def plan():
    entries = tt.trainlog_entries(); rows = []
    for session, (run, first, _) in tt.RUNS.items():
        for folder in sorted((OLD/session).glob("stage_*/*")):
            if not folder.is_dir():continue
            stage = int(folder.parent.name.split("_")[1])
            name = tt.checkpoint_name(folder.name, tt.version(tt.frozen_at(folder), first, entries))
            rows.append((folder, tt.TREE/run/f"stage{stage}"/name, run, stage, name))
    targets = [r[1] for r in rows]
    if len(set(targets)) != len(targets):raise SystemExit("name collision in the plan")
    return rows


def migrate(apply):
    rows = plan()
    for src, dst, *_ in rows:print(f"{src.relative_to(ROOT).as_posix()}  ->  {dst.relative_to(ROOT).as_posix()}")
    print(len(rows), "checkpoints;", "early sessions ->", [f"training/_archive/{e}" for e in EARLY])
    if not apply:return
    record = {"moved_at": datetime.now().astimezone().isoformat(timespec="seconds"), "reason": "user request 2026-10-11: one human-facing result tree",
              "checkpoints": []}
    for src, dst, run, stage, name in rows:
        files = tt.build(src, dst, move=True)
        record["checkpoints"].append({"from": src.relative_to(ROOT).as_posix(), "to": dst.relative_to(ROOT).as_posix(), "files": len(files),
                                      "bytes": sum(f["bytes"] for f in files)})
        tt.write_summary(dst, run, stage, name)
        print("moved", dst.relative_to(ROOT).as_posix(), len(files), "files", flush=True)
    for session, (run, *_ ) in tt.RUNS.items():
        for leftover in sorted((OLD/session).glob("*")):
            if leftover.is_file():leftover.replace(tt.TREE/run/leftover.name);record.setdefault("run_files", []).append(f"{leftover.relative_to(ROOT).as_posix()} -> training/{run}/{leftover.name}")
        for d in sorted((OLD/session).glob("stage_*")):d.rmdir()
        (OLD/session).rmdir()
    (tt.TREE/"_archive").mkdir(parents=True, exist_ok=True)
    for early in EARLY:
        (OLD/early).replace(tt.TREE/"_archive"/early);record.setdefault("early_sessions", []).append(f"artifacts/training/{early} -> training/_archive/{early}")
    (tt.TREE/"migration-20261011.json").write_text(json.dumps(record, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
    tt.write_indexes()


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("migrate"); m.add_argument("--apply", action="store_true")
    q = sub.add_parser("publish"); q.add_argument("model_dir", type=Path); q.add_argument("--window", type=Path, action="append", default=[])
    sub.add_parser("index")
    a = p.parse_args()
    if a.command == "migrate":migrate(a.apply)
    elif a.command == "publish":
        session = a.model_dir.resolve().parents[1].name
        print(tt.publish(a.model_dir.resolve(), session, a.window).relative_to(ROOT).as_posix())
    else:tt.write_indexes()


if __name__ == "__main__":
    main()
