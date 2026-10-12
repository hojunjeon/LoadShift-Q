"""CPU-only event waiter for the Claude conductor session (no model, no GPU work). Moved into the repo 2026-10-12 after a temp-folder cleanup removed the copy.

Blocks until one condition needs the conductor, prints one JSON line (also appended to logs/operator/conductor-wait.log) and exits:
  READY          new full-sweep READY.json or new queued ready-review event
  RECOVERY       new queued recovery event
  EVENT          any other new event file in review-events
  LEARNER-GONE   the active learner PID is no longer alive
  ACTIVE-CHANGED active-run.json now points to another PID or run
  STATUS         the active state.json status is not training/starting
  STALLED        completed_updates unchanged for STALL_MIN minutes
  VRAM-HIGH      GPU memory >= VRAM_LIMIT MiB for VRAM_HOLD seconds
Usage: python scripts/conductor_wait.py [stall minutes, default 45] [VRAM limit MiB, default 7600]
"""
import ctypes
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DELIVERY = ROOT/"runs"/"delivery"
EVENTS = DELIVERY/"review-events"
LOG = ROOT/"logs"/"operator"/"conductor-wait.log"
POLL_S = 20
STALL_MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 45.
VRAM_LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else 7600  # raise it when another GPU app of the user holds memory
VRAM_HOLD = 120


def emit(record):
    record.setdefault("at", datetime.now().isoformat(timespec="seconds"))
    line = json.dumps(record, ensure_ascii=False)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:f.write(line+"\n")
    print(line, flush=True)


def read(path):
    try:return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):return {}


def alive(pid):
    """Windows process liveness through OpenProcess/GetExitCodeProcess; never os.kill (it terminates on Windows)."""
    if not pid:return False
    k = ctypes.windll.kernel32
    handle = k.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:return False
    code = ctypes.c_ulong()
    try:return bool(k.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
    finally:k.CloseHandle(handle)


def vram_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):return None


def ready_files():
    return {str(p) for p in DELIVERY.glob("*/stage_*/model_*/full-sweep/READY.json")}


def events():
    return {p.name: read(p) for p in EVENTS.glob("*.json") if not p.name.endswith(".result.json")}


active = read(DELIVERY/"active-run.json");run = Path(active.get("run", ""));pid = active.get("pid")
state_path = run/"state.json"
known_events, known_ready = set(events()), ready_files()
last_count, last_change, high_since = read(state_path).get("completed_updates"), time.time(), None
emit({"armed": datetime.now().isoformat(timespec="seconds"), "pid": pid, "run": str(run), "known_events": len(known_events), "known_ready": len(known_ready), "stall_min": STALL_MIN, "vram_limit_mib": VRAM_LIMIT})
while True:
    time.sleep(POLL_S)
    for name, record in events().items():
        if name in known_events:continue
        kind = "RECOVERY" if name.startswith("recovery") else ("READY" if record.get("kind") == "ready-review" or record.get("ready_sha256") else "EVENT")
        emit({"event": str(EVENTS/name), "status": record.get("status"), "completed_updates": record.get("completed_updates"), "evidence": record.get("evidence"), "kind": kind});sys.exit(0)
    new_ready = ready_files()-known_ready
    if new_ready:emit({"ready": sorted(new_ready), "note": "READY.json without new event file yet", "kind": "READY"});sys.exit(0)
    now_active = read(DELIVERY/"active-run.json")
    if now_active.get("run") != active.get("run") or now_active.get("pid") != pid:
        emit({"kind": "ACTIVE-CHANGED", "from": {"run": str(run), "pid": pid}, "to": {"run": now_active.get("run"), "pid": now_active.get("pid")}});sys.exit(0)
    state = read(state_path)
    if state.get("status") not in (None, "training", "starting"):
        emit({"status": state.get("status"), "completed_updates": state.get("completed_updates"), "user_stopped": state.get("user_stopped"), "kind": "STATUS"});sys.exit(0)
    if not alive(state.get("pid") or pid):
        emit({"kind": "LEARNER-GONE", "pid": state.get("pid") or pid, "status": state.get("status"), "completed_updates": state.get("completed_updates")});sys.exit(0)
    count = state.get("completed_updates")
    if count != last_count:last_count, last_change = count, time.time()
    elif time.time()-last_change > STALL_MIN*60:
        emit({"kind": "STALLED", "completed_updates": count, "minutes": round((time.time()-last_change)/60, 1)});sys.exit(0)
    used = vram_mib()
    if used is not None and used >= VRAM_LIMIT:
        high_since = high_since or time.time()
        if time.time()-high_since >= VRAM_HOLD:emit({"kind": "VRAM-HIGH", "mib": used});sys.exit(0)
    else:high_since = None
