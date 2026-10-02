"""Finite resource probe: same profile and code, several --num-envs values, one after another, report only.

Runs `delivery_workflow.py train --gui --smoke-updates N --num-envs E` (the existing benchmark path, flat stage 1), samples NVIDIA total VRAM, RAM, GPU
temperature and GUI responsiveness while it runs, and writes report.json/report.md with an advisory recommendation. It never edits configs/gui_learning.json,
never restarts production and never kills a process it did not start.

Exclusive GPU: one project GPU job at a time. Preflight and the gap between probes need no foreign compute process, an idle GPU and a low VRAM baseline;
a foreign compute process seen in any sample makes the probe non-comparable and ends the sequence without a recommendation. A human stop of a probe
(GUI save-stop, closed window, Ctrl+C, a stop file) ends the sequence too: the next candidate is not launched. Profile, code, build_asset.py, terrain_lookup.py
and the generated asset are hashed; drift keeps the partial report and samples, states the reason and recommends nothing.

    python scripts/resource_probe.py --plan          # preflight, gate and exact commands, nothing launched
    python scripts/resource_probe.py                 # 8192 then 12288, 20 updates each (GUI, GPU)
    python scripts/resource_probe.py --self-test     # fake children and a fake GPU only: no GPU, no nvidia-smi
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from ctypes import wintypes
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
CODE_FILES = ("scripts/delivery_workflow.py", "src/loadshift_q/isaac/delivery.py", "src/loadshift_q/docking.py", "src/loadshift_q/training_gate.py",
              "scripts/build_asset.py", "src/loadshift_q/terrain_lookup.py", "scripts/live_viewer.py", "src/loadshift_q/mission_speed.py", "src/loadshift_q/glass_visual.py")
ASSET_FILE = "assets/generated/anymal_c_box.usda"
NO_WINDOW, NEW_GROUP = 0x08000000, 0x200
GATE_POLL_SECONDS = 2.0
EXIT_CODES = {"complete": 0, "error": 1, "refused": 2, "invalid_drift": 3, "non_comparable": 4, "gate_failed": 5, "probe_failed": 6, "human_stopped": 130}
SCOPE = {
    "terrain": "flat stage 1 (internal level 0); finite --smoke-updates runs that end as interrupt_<N>.pt, never a boundary or a recovery source",
    "claim_limit": "A capacity ceiling for flat batches only. Rough stages build global collision geometry and memory that this probe does not exercise, so no rough "
                   "throughput, VRAM or all-nine-stage maximum is claimed (UNVERIFIED); stage >= 2 probes need that stage unlocked. Two env counts do not show an optimum.",
    "vram": "nvidia_total_* is the whole GPU (all processes, display included) from nvidia-smi. torch_reserved_peak_mib is the Torch allocator only. "
            "The rest (Warp buffers, CUDA context, GL interop) is not instrumented in the workflow: unattributed_delta_mib is that remainder, not a Warp measurement.",
}


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- paths and file identity: production by default, a temp tree in --self-test ----------------------------------------------------------------------------
class Paths:
    def __init__(self, root: Path = ROOT, workflow: Path | None = None):
        self.root = root
        self.delivery = root / "runs/delivery"
        self.profile = root / "configs/gui_learning.json"
        self.workflow = workflow or root / "scripts/delivery_workflow.py"
        self.code = [root / rel for rel in CODE_FILES]
        self.asset = root / ASSET_FILE

    def command(self, run: Path, envs: int, updates: int) -> list[str]:
        return [sys.executable, str(self.workflow), "train", "--gui", "--run", str(run), "--stage", "1", "--smoke-updates", str(updates), "--num-envs", str(envs)]


def snapshot(paths: Paths) -> dict:
    return {"profile": digest(paths.profile), "code": {p.relative_to(paths.root).as_posix(): (digest(p) if p.exists() else None) for p in paths.code},
            "asset": digest(paths.asset) if paths.asset.exists() else None}


def drift_between(reference: dict, current: dict, check_asset: bool) -> list[str]:
    """Why two snapshots are not the same code. The generated asset is built by the workflow's setup() when it is missing or stale, so only the first
    probe may change it; callers pass check_asset=False until that first probe has fixed the reference."""
    why = []
    if reference["profile"] != current["profile"]:
        why.append("configs/gui_learning.json changed")
    why += [f"{rel} changed" for rel, sha in reference["code"].items() if current["code"].get(rel) != sha]
    if check_asset and reference["asset"] != current["asset"]:
        why.append(f"{ASSET_FILE} changed")
    return why


# ---- samplers -------------------------------------------------------------------------------------------------------------------------------------------
def nvidia(apps: bool = False):
    """GPU-wide numbers (WDDM hides per-process VRAM, so memory.used is the only honest total) or the compute-app lines. None when nvidia-smi fails."""
    try:
        if apps:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW, check=True).stdout
            return [line.strip() for line in out.splitlines() if line.strip()]
        fields = "name,memory.used,memory.total,temperature.gpu,utilization.gpu,power.draw,clocks.sm"
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15, creationflags=NO_WINDOW, check=True).stdout
        name, used, total, temp, util, power, clock = [v.strip() for v in out.strip().splitlines()[0].split(", ")]
        num = lambda v: float(v) if v.replace(".", "", 1).isdigit() else None
        return {"name": name, "used_mib": num(used), "total_mib": num(total), "temp_c": num(temp), "util_pct": num(util), "power_w": num(power), "sm_mhz": num(clock)}
    except Exception:
        return None


def parse_apps(lines) -> list[int]:
    return [int(line.split(",")[0]) for line in lines or [] if line.split(",")[0].strip().isdigit()]


def tree(pid: int):
    try:
        root = psutil.Process(pid)
        return [root] + root.children(recursive=True)
    except psutil.Error:
        return []


def memory(procs):
    rss = peak = private = 0
    for p in procs:
        try:
            m = p.memory_info()
            rss += m.rss; peak += getattr(m, "peak_wset", m.rss); private += getattr(m, "private", 0)
        except psutil.Error:
            pass
    return rss / 2**20, peak / 2**20, private / 2**20


if sys.platform == "win32":
    user32 = ctypes.windll.user32
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.IsWindowVisible.argtypes = user32.IsIconic.argtypes = user32.IsHungAppWindow.argtypes = [wintypes.HWND]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.SendMessageTimeoutW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM, wintypes.UINT, wintypes.UINT, ctypes.POINTER(wintypes.DWORD)]
    user32.SendMessageTimeoutW.restype = wintypes.LPARAM


def gui_window(pids):
    """Visible top-level window of the probe process tree, preferring the Newton viewer."""
    if sys.platform != "win32":
        return None
    found = []

    @WNDENUMPROC
    def visit(hwnd, _):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value in pids and user32.IsWindowVisible(hwnd):
            title = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, title, 256)
            found.append((hwnd, title.value, bool(user32.IsIconic(hwnd))))
        return True

    user32.EnumWindows(visit, 0)
    found.sort(key=lambda w: "newton" not in w[1].lower())
    return found[0] if found else None


def gui_ping(hwnd, timeout_ms: int = 1000):
    """WM_NULL round trip: responding flag, latency, and Windows' own not-responding verdict (no message pumped for ~5 s)."""
    result = wintypes.DWORD()
    start = time.perf_counter()
    ok = user32.SendMessageTimeoutW(hwnd, 0, 0, 0, 0x2, timeout_ms, ctypes.byref(result))
    return bool(ok), (time.perf_counter() - start) * 1000.0, bool(user32.IsHungAppWindow(hwnd))


def read_updates(log: Path) -> list[dict]:
    rows = []
    try:
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith('{"completed_updates"'):
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return rows


# ---- exclusive-GPU gate ---------------------------------------------------------------------------------------------------------------------------------
def gpu_gate(args, own=frozenset()) -> dict:
    """The GPU must be idle and exclusive: no compute process except `own`, low utilization, low VRAM baseline. Read-only: it never touches another process."""
    seen = []
    for i in range(args.gate_samples):
        if i:
            time.sleep(args.gate_spacing_seconds)
        seen.append((nvidia(), nvidia(apps=True)))
    gpus = [g for g, _ in seen if g]
    reasons = []
    if len(gpus) < len(seen) or any(a is None for _, a in seen):
        reasons.append("nvidia-smi query failed, so exclusive GPU use cannot be shown")
    foreign = sorted({pid for _, a in seen if a is not None for pid in parse_apps(a) if pid not in own})
    if foreign:
        reasons.append(f"foreign compute process(es) on the GPU: {foreign} (not stopped by this tool)")
    utils = [g["util_pct"] for g in gpus if g["util_pct"] is not None]
    used = [g["used_mib"] for g in gpus if g["used_mib"] is not None]
    if utils and statistics.median(utils) > args.max_idle_util_pct:
        reasons.append(f"GPU utilization {statistics.median(utils):.0f}% is above the idle limit {args.max_idle_util_pct}%")
    if used and max(used) > args.max_baseline_vram_mib:
        reasons.append(f"GPU memory in use {max(used):.0f} MiB is above the baseline limit {args.max_baseline_vram_mib} MiB")
    gpu = dict(gpus[-1]) if gpus else {}
    if used:
        gpu["used_mib"] = statistics.median(used)
    return {"ok": not reasons, "reasons": reasons, "foreign_compute_pids": foreign, "util_pct_median": statistics.median(utils) if utils else None,
            "used_mib_max": max(used) if used else None, "gpu": gpu}


def wait_for_gate(args) -> dict:
    """Between probes our own VRAM release takes a moment: poll, bounded, until the GPU is idle and exclusive again."""
    end = time.monotonic() + args.gate_wait_seconds
    while True:
        info = gpu_gate(args)
        if info["ok"] or time.monotonic() >= end:
            return info
        time.sleep(GATE_POLL_SECONDS)


# ---- one probe ------------------------------------------------------------------------------------------------------------------------------------------
def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(q * len(values)) - 1)] if values else None


def run_probe(paths: Paths, envs: int, args, out: Path, baseline: dict, command=None) -> dict:
    folder = out / f"resource-probe-{envs}"
    run = folder / "run"
    folder.mkdir(parents=True, exist_ok=True)
    stdout_log, stderr_log = folder / "stdout.log", folder / "stderr.log"
    cmd = command(run, envs, args.updates) if command else paths.command(run, envs, args.updates)
    env = dict(os.environ, PXR_WORK_THREAD_LIMIT="1", PYTHONUNBUFFERED="1")
    begin, samples, abort, stop_at, first_update_s, gui_title, interrupted = time.monotonic(), [], None, None, None, None, False
    streak = longest = 0.0
    last_print = -10.0

    def request_stop():
        (run / "control.json").parent.mkdir(parents=True, exist_ok=True)
        (run / "control.json").write_text(json.dumps({"action": "stop"}))   # existing cooperative stop: saves at the next update boundary

    with open(stdout_log, "wb") as out_f, open(stderr_log, "wb") as err_f:
        proc = subprocess.Popen(cmd, cwd=paths.root, env=env, stdin=subprocess.DEVNULL, stdout=out_f, stderr=err_f, creationflags=NO_WINDOW | NEW_GROUP, close_fds=True)
        next_at = begin
        try:
            while proc.poll() is None:
                now = time.monotonic() - begin
                gpu = nvidia()
                apps = nvidia(apps=True)
                procs = tree(proc.pid)
                own = {p.pid for p in procs} | {proc.pid}
                rss, peak, private = memory(procs)
                listed = parse_apps(apps) if apps is not None else None
                foreign = sorted({pid for pid in listed if pid not in own}) if listed is not None else None
                sample = {"t": round(now, 2), "rss_mib": rss, "peak_wset_mib": peak, "private_mib": private, "free_ram_mib": psutil.virtual_memory().available / 2**20,
                          "compute_pids": listed, "foreign_compute_pids": foreign, "compute_query_failed": apps is None, **(gpu or {})}
                window = gui_window({p.pid for p in procs})
                if window:
                    ok, latency, hung = gui_ping(window[0])
                    gui_title = window[1]
                    sample.update(gui_ok=ok, gui_ms=round(latency, 1), gui_hung=hung, gui_minimized=window[2])
                    streak = streak + args.sample_seconds if not ok else 0.0
                    longest = max(longest, streak)
                samples.append(sample)
                rows = read_updates(stdout_log)
                if rows and first_update_s is None:
                    first_update_s = round(now, 1)
                reason = None
                if foreign:
                    reason = f"foreign compute process appeared: {foreign} (left running; this probe is non-comparable)"
                elif gpu and gpu["used_mib"] is not None and gpu["total_mib"] and gpu["used_mib"] / gpu["total_mib"] > args.abort_vram_fraction:
                    reason = f"VRAM above {args.abort_vram_fraction:.0%} of the GPU"
                elif gpu and gpu["temp_c"] is not None and gpu["temp_c"] > args.abort_temp_c:
                    reason = f"GPU temperature above {args.abort_temp_c} C"
                elif sample["free_ram_mib"] < args.abort_free_ram_mib:
                    reason = f"available RAM below {args.abort_free_ram_mib} MiB"
                elif now > args.timeout_minutes * 60:
                    reason = f"timeout after {args.timeout_minutes} min"
                if reason and abort is None:
                    abort, stop_at = reason, now
                    request_stop()
                if stop_at is not None and now - stop_at > args.stop_grace_seconds:
                    for p in reversed(tree(proc.pid)):   # only this probe's own processes
                        p.kill()
                if now - last_print >= 10:
                    last_print = now
                    print(f"[{envs}] t={now:5.0f}s updates={len(rows)}/{args.updates} vram={sample.get('used_mib')} MiB temp={sample.get('temp_c')} C gui={'n/a' if 'gui_ok' not in sample else ('ok' if sample['gui_ok'] else 'NOT RESPONDING')}", flush=True)
                next_at += args.sample_seconds
                time.sleep(max(0.0, next_at - time.monotonic()))
        except KeyboardInterrupt:
            interrupted = True
            request_stop()
            try:
                proc.wait(timeout=args.stop_grace_seconds)
            except subprocess.TimeoutExpired:
                for p in reversed(tree(proc.pid)):
                    p.kill()
    rows = read_updates(stdout_log)
    state = json.loads((run / "state.json").read_text()) if (run / "state.json").exists() else {}
    manifest = json.loads((run / "manifest.json").read_text()) if (run / "manifest.json").exists() else {}
    stderr_tail = stderr_log.read_text(encoding="utf-8", errors="replace")[-4000:]
    errors = [needle for needle in ("out of memory", "OutOfMemory", "CUDA error", "Traceback") if needle.lower() in stderr_tail.lower()]
    steady = [r for r in rows if r["completed_updates"] > args.warmup_updates]
    update_s = [r["collect_s"] + r["learn_s"] for r in steady]
    tps = [r["transitions_per_s"] for r in steady]
    used = [s["used_mib"] for s in samples if s.get("used_mib") is not None]
    temps = [s["temp_c"] for s in samples if s.get("temp_c") is not None]
    gui = [s for s in samples if "gui_ok" in s]
    torch_peak = max((r["vram_peak_mib"] for r in rows), default=None)
    total = next((s["total_mib"] for s in samples if s.get("total_mib")), baseline.get("total_mib"))
    peak_used = max(used) if used else None
    foreign_all = sorted({pid for s in samples for pid in (s.get("foreign_compute_pids") or [])})
    query_failures = sum(1 for s in samples if s.get("compute_query_failed"))
    non_comparable = ([f"foreign compute process(es) {foreign_all} seen in {sum(1 for s in samples if s.get('foreign_compute_pids'))} sample(s)"] if foreign_all else []) \
        + ([f"compute-app query failed in {query_failures} sample(s), so exclusivity is unverified"] if query_failures else [])
    human = interrupted or (abort is None and state.get("user_stopped") is True)
    return {
        "envs": envs, "requested_updates": args.updates, "completed_updates": (rows[-1]["completed_updates"] if rows else 0), "exit_code": proc.returncode,
        "state_status": state.get("status"), "aborted_reason": abort, "human_stopped": human, "human_stop_note": ("operator interrupt" if interrupted else state.get("stop_reason")) if human else None,
        "clean": proc.returncode == 0 and abort is None and not human and bool(rows) and rows[-1]["completed_updates"] == args.updates and not errors,
        "non_comparable": non_comparable, "exclusivity": {"foreign_compute_pids": foreign_all, "query_failures": query_failures, "samples": len(samples)},
        "stderr_error_markers": errors, "run": str(run), "stdout_log": str(stdout_log), "stderr_log": str(stderr_log), "samples": len(samples), "first_update_after_s": first_update_s,
        "manifest": {"num_envs": manifest.get("num_envs"), "profile_sha256": manifest.get("profile_sha256"), "code_sha256": manifest.get("code_sha256")},
        "throughput": {"warmup_updates_skipped": args.warmup_updates, "transitions_per_s_median": statistics.median(tps) if tps else None, "transitions_per_s_mean": statistics.fmean(tps) if tps else None,
                       "update_s_median": statistics.median(update_s) if update_s else None, "update_s_p95": pct(update_s, .95), "update_s_max": max(update_s) if update_s else None},
        "nvidia": {"baseline_used_mib": baseline.get("used_mib"), "total_mib": total, "total_peak_used_mib": peak_used, "delta_mib": (peak_used - baseline["used_mib"]) if peak_used is not None and baseline.get("used_mib") is not None else None,
                   "peak_fraction": (peak_used / total) if peak_used is not None and total else None, "headroom_mib": (total - peak_used) if peak_used is not None and total else None, "torch_reserved_peak_mib": torch_peak,
                   "unattributed_delta_mib": (peak_used - baseline["used_mib"] - torch_peak) if peak_used is not None and torch_peak is not None and baseline.get("used_mib") is not None else None,
                   "temp_peak_c": max(temps) if temps else None, "temp_mean_c": statistics.fmean(temps) if temps else None,
                   "util_mean_pct": statistics.fmean([s["util_pct"] for s in samples if s.get("util_pct") is not None]) if any(s.get("util_pct") is not None for s in samples) else None,
                   "power_peak_w": max((s["power_w"] for s in samples if s.get("power_w") is not None), default=None)},
        "ram": {"working_set_peak_mib": max((s["peak_wset_mib"] for s in samples), default=None), "private_peak_mib": max((s["private_mib"] for s in samples), default=None),
                "system_free_min_mib": min((s["free_ram_mib"] for s in samples), default=None)},
        "gui": {"window": gui_title, "samples": len(gui), "not_responding_samples": sum(1 for s in gui if s["gui_hung"]), "ping_timeouts": sum(1 for s in gui if not s["gui_ok"]),
                "latency_ms_p50": pct([s["gui_ms"] for s in gui], .5), "latency_ms_p95": pct([s["gui_ms"] for s in gui], .95), "latency_ms_max": max((s["gui_ms"] for s in gui), default=None),
                "longest_unresponsive_s": longest, "minimized_samples": sum(1 for s in gui if s["gui_minimized"]), "preview_png": (run / "gui-preview.png").exists(), "updates_seen": len(rows)},
        "_samples": samples,
    }


# ---- advisory decision ----------------------------------------------------------------------------------------------------------------------------------
def disqualifiers(probe: dict, args, base: dict | None = None) -> list[str]:
    why, nv = [], probe["nvidia"]
    if probe.get("non_comparable"):
        why.append("non-comparable: " + "; ".join(probe["non_comparable"]))
    if not probe["clean"]:
        why.append(f"probe not clean (exit {probe['exit_code']}, {probe['completed_updates']}/{probe['requested_updates']} updates, abort={probe['aborted_reason']}, human stop={probe.get('human_stopped')}, errors={probe['stderr_error_markers']})")
    if nv["total_peak_used_mib"] is None:
        why.append("NVIDIA total VRAM not measured")
    else:
        if nv["peak_fraction"] > args.max_vram_fraction:
            why.append(f"total VRAM {nv['peak_fraction']:.0%} of the GPU exceeds {args.max_vram_fraction:.0%}")
        if nv["headroom_mib"] < args.min_headroom_mib:
            why.append(f"VRAM headroom {nv['headroom_mib']:.0f} MiB below {args.min_headroom_mib} MiB")
    if nv["temp_peak_c"] is not None and nv["temp_peak_c"] > args.max_temp_c:
        why.append(f"GPU peak {nv['temp_peak_c']:.0f} C above {args.max_temp_c} C")
    if probe["ram"]["system_free_min_mib"] is not None and probe["ram"]["system_free_min_mib"] < args.abort_free_ram_mib:
        why.append("system RAM nearly exhausted")
    gui = probe["gui"]
    if gui["samples"] == 0:
        why.append("GUI window never found (responsiveness not measured)")
    elif (base is None and (gui["not_responding_samples"] or gui["longest_unresponsive_s"] >= args.max_gui_stall_s)) or (
            base is not None and (gui["not_responding_samples"] > base["gui"]["not_responding_samples"]
                                  or gui["longest_unresponsive_s"] > max(args.max_gui_stall_s - 1e-9, base["gui"]["longest_unresponsive_s"]))):
        why.append(f"GUI not responding ({gui['not_responding_samples']} hung samples, longest stall {gui['longest_unresponsive_s']:.0f} s)")
    return why


def recommend(probes: list[dict], args, status: str = "complete") -> dict:
    """Advisory only. Any non-comparable probe, human stop, drift, refusal or incomplete sequence means no recommendation at all."""
    blockers = [f"sequence status is {status}, not a finished comparison"] if status != "complete" else []
    blockers += [f"{p['envs']} non-comparable: " + "; ".join(p["non_comparable"]) for p in probes if p.get("non_comparable")]
    blockers += [f"{p['envs']} was stopped by a human" for p in probes if p.get("human_stopped")]
    if len(probes) < 2:
        blockers.append("fewer than two probes finished")
    if blockers:
        return {"envs": None, "change_profile": False, "basis": blockers}
    base, candidates = probes[0], probes[1:]
    if not base["clean"]:
        return {"envs": None, "change_profile": False, "basis": ["baseline probe failed; nothing can be compared"] + disqualifiers(base, args)}
    base_tps = base["throughput"]["transitions_per_s_median"]
    basis, choice = [f"baseline {base['envs']}: {base_tps:.0f} transitions/s median"], base
    for probe in candidates:
        why, tps = disqualifiers(probe, args, base), probe["throughput"]["transitions_per_s_median"]
        gain = (tps / base_tps - 1) * 100 if tps and base_tps else None
        if why:
            basis.append(f"{probe['envs']} rejected: " + "; ".join(why))
        elif gain is None or gain < args.min_gain_pct:
            basis.append(f"{probe['envs']} safe but gain {gain if gain is None else round(gain, 1)}% is below {args.min_gain_pct}%")
        elif choice is base or tps > choice["throughput"]["transitions_per_s_median"]:
            choice = probe
            basis.append(f"{probe['envs']} qualifies: +{gain:.1f}% transitions/s inside every limit")
    return {"envs": choice["envs"], "change_profile": choice is not base, "basis": basis}


def write_report(out: Path, probes, args, extra: dict, status: str, reason: str | None) -> dict:
    """Written after every probe and again at the end, so a stopped, failed or killed sequence still leaves its numbers on disk."""
    out.mkdir(parents=True, exist_ok=True)
    decision = recommend(probes, args, status)
    report = {"schema": "loadshift-resource-probe-v1", "created_at": extra.get("created_at"), "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "status": status, "reason": reason, "scope": SCOPE,
              **{k: v for k, v in extra.items() if k != "created_at"},
              "limits": {k: getattr(args, k) for k in ("max_vram_fraction", "min_headroom_mib", "max_temp_c", "min_gain_pct", "max_gui_stall_s", "abort_vram_fraction", "abort_temp_c",
                                                         "abort_free_ram_mib", "max_idle_util_pct", "max_baseline_vram_mib")},
              "probes": [{k: v for k, v in p.items() if k != "_samples"} for p in probes],
              "recommendation": {**decision, "advisory_only": True,
                                 "note": "Root decides. This helper never edits configs/gui_learning.json, never restarts production and never stops a process it did not start; every other "
                                         "hyperparameter stays fixed. Changing num_envs changes the frozen-profile hash, so it needs an explicit profile edit, a repair handoff and a restart of the same stage."}}
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for p in probes:
        (out / f"samples-{p['envs']}.jsonl").write_text("\n".join(json.dumps(s) for s in p["_samples"]), encoding="utf-8")
    fmt = lambda v, spec="{:.0f}": "n/a" if v is None else spec.format(v)
    lines = ["# Resource probe", "", f"Status: {status}" + (f" ({reason})" if reason else ""), f"Scope: {SCOPE['terrain']}.", "",
             "| envs | clean | comparable | updates | transitions/s (median) | NVIDIA total peak MiB | delta MiB | Torch reserved MiB | unattributed MiB | GPU temp peak C | RAM WS peak MiB | GUI not responding | longest stall s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in probes:
        nv, gui = p["nvidia"], p["gui"]
        lines.append(f"| {p['envs']} | {p['clean']} | {not p.get('non_comparable')} | {p['completed_updates']}/{p['requested_updates']} | {fmt(p['throughput']['transitions_per_s_median'])} | {fmt(nv['total_peak_used_mib'])} of {fmt(nv['total_mib'])} | "
                     f"{fmt(nv['delta_mib'])} | {fmt(nv['torch_reserved_peak_mib'])} | {fmt(nv['unattributed_delta_mib'])} | {fmt(nv['temp_peak_c'])} | {fmt(p['ram']['working_set_peak_mib'])} | {gui['not_responding_samples']} | {fmt(gui['longest_unresponsive_s'])} |")
    for note in extra.get("not_run", []):
        lines.append(f"- not run: {note}")
    lines += ["", f"Recommendation (advisory): envs={decision['envs']} change_profile={decision['change_profile']}", *[f"- {b}" for b in decision["basis"]], "", f"Claim limit: {SCOPE['claim_limit']}", f"VRAM: {SCOPE['vram']}"]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


# ---- orchestration --------------------------------------------------------------------------------------------------------------------------------------
def pointer_bytes(paths: Paths):
    path = paths.delivery / "active-run.json"
    return path.read_bytes() if path.exists() else None


def restore_pointer_if_owned(paths: Paths, before, out: Path) -> dict:
    """Probe runs must not touch the production pointer (the workflow skips it for smokes). If one still points into this probe's own folder, put the previous
    bytes back; an unchanged pointer is not written, and any other (newer, production or foreign) pointer is preserved untouched."""
    active = paths.delivery / "active-run.json"
    now = pointer_bytes(paths)
    if now == before:
        return {"action": "unchanged"}
    if now is None:
        return {"action": "pointer-missing-left-alone"}
    try:
        data = json.loads(now)
        owned = any(isinstance(data.get(k), str) and Path(data[k]).resolve().is_relative_to(out.resolve()) for k in ("run", "evaluation"))
    except (ValueError, AttributeError, OSError):
        owned = False
    if not owned:
        return {"action": "preserved-foreign-pointer"}
    if before is None:
        active.unlink(missing_ok=True)
    else:
        active.write_bytes(before)
    return {"action": "restored-probe-pointer"}


def preflight(paths: Paths, args, strict: bool = True) -> dict:
    problems = []
    if strict:
        me = {os.getpid(), os.getppid()}
        live = [f"pid {p.info['pid']}" for p in psutil.process_iter(["pid", "name", "cmdline"])
                if p.info["pid"] not in me and (p.info["name"] or "").lower().startswith("python")
                and any(a.endswith(("delivery_workflow.py", "resource_probe.py")) for a in (p.info["cmdline"] or []))]
        if live:
            problems.append("a project GPU job (delivery workflow or another probe) is running (" + ", ".join(live) + "); one GPU job at a time, and none is stopped by this tool")
        controller = paths.delivery / "controller.lock"
        if controller.exists():
            try:
                open(controller, "ab").close()
            except PermissionError:
                problems.append("controller.lock is held: a controller turn is active")
        active = paths.delivery / "active-run.json"
        if active.exists():
            try:
                pid = json.loads(active.read_text()).get("pid")
                if pid and psutil.pid_exists(pid):
                    problems.append(f"active-run.json points to a live process ({pid})")
            except ValueError:
                pass
        missing = [rel for rel, sha in snapshot(paths)["code"].items() if sha is None]
        if missing:
            problems.append(f"code files missing: {missing}")
    gate = gpu_gate(args)
    if not gate["ok"]:
        problems += gate["reasons"]
    return {"gate": gate, "gpu": gate["gpu"], "snapshot": snapshot(paths), "pointer_before": pointer_bytes(paths), "problems": problems}


def execute(paths: Paths, args, out: Path, command=None) -> dict:
    from filelock import FileLock, Timeout

    out.mkdir(parents=True, exist_ok=True)
    created = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    lock = FileLock(str(paths.delivery / "gpu.lock"))
    locked, probes, status, reason, not_run, between = False, [], "running", None, [], []
    start = reference = baseline = gate = pointer_before = None
    asset = {"path": ASSET_FILE}
    pointer = {"action": "not-started"}

    def extra():
        return {"created_at": created, "profile": {"path": "configs/gui_learning.json", "sha256": start and start["profile"], "edited": False},
                "code_sha256": start and start["code"], "asset": asset, "gpu": {"name": (baseline or {}).get("name"), "total_mib": (baseline or {}).get("total_mib"),
                                                                                  "baseline_used_mib": (baseline or {}).get("used_mib")},
                "gate": {"first": gate, "between_probes": between}, "host": {"ram_total_mib": psutil.virtual_memory().total / 2**20}, "not_run": not_run, "active_pointer": pointer}

    try:
        info = preflight(paths, args, strict=not args.self_test)
        start, gate, baseline, pointer_before = info["snapshot"], info["gate"], dict(info["gpu"] or {}), info["pointer_before"]
        reference = {"profile": start["profile"], "code": dict(start["code"]), "asset": start["asset"]}
        asset.update(initial="missing" if start["asset"] is None else "present", sha256_before_first_probe=start["asset"], sha256_after_first_probe=None, rebuilt_by_first_probe=None,
                     note="setup() builds a missing or stale generated asset, so only the first probe may change it; later probes must match the hash seen after it")
        problems = list(info["problems"])
        try:
            lock.acquire(timeout=0)
            locked = True
        except Timeout:
            problems.append("runs/delivery/gpu.lock is held: one project GPU job at a time")
        if problems:
            status, reason = "refused", "; ".join(problems)
            not_run = [f"{e} (preflight refused)" for e in args.envs]
        else:
            for index, envs in enumerate(args.envs):
                if index:
                    print(f"cooldown {args.cooldown_seconds}s, then waiting for an idle, exclusive GPU ...", flush=True)
                    time.sleep(args.cooldown_seconds)
                    info_gate = wait_for_gate(args)
                    between.append({"before_envs": envs, **{k: info_gate[k] for k in ("ok", "reasons", "foreign_compute_pids", "util_pct_median", "used_mib_max")}})
                    if not info_gate["ok"]:
                        status, reason = "gate_failed", "; ".join(info_gate["reasons"])
                        not_run = [f"{e} (gate failed: {reason})" for e in args.envs[index:]]
                        break
                before = snapshot(paths)
                why = drift_between(reference, before, check_asset=index > 0)
                if why:
                    status, reason = "invalid_drift", "before launching " + str(envs) + ": " + "; ".join(why)
                    not_run = [f"{e} (drift: {reason})" for e in args.envs[index:]]
                    break
                lock.release()
                locked = False
                try:
                    probe = run_probe(paths, envs, args, out, baseline, command)
                finally:
                    try:
                        lock.acquire(timeout=30)
                        locked = True
                    except Timeout:
                        pass
                after = snapshot(paths)
                if index == 0:
                    reference["asset"] = after["asset"]
                    asset.update(sha256_after_first_probe=after["asset"], rebuilt_by_first_probe=start["asset"] != after["asset"])
                why = drift_between(reference, after, check_asset=True)
                if why:
                    probe["non_comparable"] = probe["non_comparable"] + ["code or profile drift during the probe: " + "; ".join(why)]
                probe["files"] = {"before": before, "after": after}
                idle = nvidia()
                probe["post_idle"] = {"used_mib": idle and idle["used_mib"], "temp_c": idle and idle["temp_c"],
                                      "released_vram": bool(idle and baseline.get("used_mib") is not None and idle["used_mib"] is not None and idle["used_mib"] <= baseline["used_mib"] + 300)}
                probes.append(probe)
                write_report(out, probes, args, extra(), "running", None)
                if not locked:
                    status, reason = "gate_failed", "runs/delivery/gpu.lock was taken by another process after the probe: one project GPU job at a time"
                    not_run = [f"{e} (gpu.lock taken)" for e in args.envs[index + 1:]]
                    break
                if probe["human_stopped"]:
                    status, reason = "human_stopped", f"probe {envs} was stopped by a human ({probe['human_stop_note']}); the next candidate is not launched"
                    not_run = [f"{e} (human stop)" for e in args.envs[index + 1:]]
                    break
                if why:
                    status, reason = "invalid_drift", "; ".join(why)
                    not_run = [f"{e} (drift)" for e in args.envs[index + 1:]]
                    break
                if probe["exclusivity"]["foreign_compute_pids"] or probe["exclusivity"]["query_failures"]:
                    status, reason = "non_comparable", "; ".join(probe["non_comparable"])
                    not_run = [f"{e} (non-comparable probe)" for e in args.envs[index + 1:]]
                    break
                if not probe["clean"]:
                    status, reason = ("probe_failed", f"baseline probe {envs} did not finish cleanly") if index == 0 else ("complete", f"candidate {envs} did not finish cleanly and is rejected")
                    not_run = [f"{e} (stopped after an unclean probe)" for e in args.envs[index + 1:]]
                    break
            else:
                status = "complete"
    except KeyboardInterrupt:
        status, reason = "human_stopped", "interrupted by the operator; no further candidate is launched"
    except Exception as exc:
        status, reason = "error", f"{type(exc).__name__}: {exc}\n" + "".join(traceback.format_exception(exc)[-4:])
    finally:
        if locked:
            lock.release()
        pointer = restore_pointer_if_owned(paths, pointer_before, out) if pointer_before is not None or (paths.delivery / "active-run.json").exists() else {"action": "unchanged"}
    return write_report(out, probes, args, extra(), status, reason)


# ---- self-test: fake children and a fake GPU only ---------------------------------------------------------------------------------------------------------
FAKE_TRAIN = r'''
import json, os, sys, time, pathlib
a = sys.argv
base = pathlib.Path(__file__).parent
run = pathlib.Path(a[a.index("--run") + 1]); envs = int(a[a.index("--num-envs") + 1]); updates = int(a[a.index("--smoke-updates") + 1])
env = os.environ.get; mode = env("FAKE_MODE", "ok"); step_s = float(env("FAKE_UPDATE_S", "0.5")); run.mkdir(parents=True, exist_ok=True)
(run / "manifest.json").write_text(json.dumps({"num_envs": envs, "profile_sha256": "p", "code_sha256": {}}))
asset = base / "assets/generated/anymal_c_box.usda"
if env("FAKE_ASSET") == "1" and not asset.exists():                      # like ensure_box(): the first probe builds a missing asset
    asset.parent.mkdir(parents=True, exist_ok=True); asset.write_text("asset-v2")
pointer = base / "runs/delivery/active-run.json"
if env("FAKE_POINTER") == "own": pointer.write_text(json.dumps({"run": str(run), "pid": os.getpid()}))
if env("FAKE_POINTER") == "foreign": pointer.write_text(json.dumps({"run": str(base / "elsewhere/production-run"), "pid": 7}))
blob = bytearray(100 * 2**20)
for i in range(0, len(blob), 4096): blob[i] = 1
try:
    if env("FAKE_GUI", "1") != "1": raise RuntimeError("no gui")
    import tkinter as tk
    root = tk.Tk(); root.title("Newton Viewer"); root.geometry("200x100+50+50"); root.update()
except Exception:
    root = None
done = [0]
def finish(status, **fields):
    (run / "state.json").write_text(json.dumps({"status": status, "completed_updates": done[0], **fields}))
    if root: root.destroy()
    else: sys.exit(0)
def step():
    if mode == "hung" and done[0] == 1: time.sleep(9)
    time.sleep(step_s); done[0] += 1
    if done[0] > 200: sys.exit(3)                                         # runaway guard: a broken stop condition fails fast
    print(json.dumps({"completed_updates": done[0], "boundary": 500, "loss": {}, "collect_s": 0.4, "learn_s": 0.1, "transitions_per_s": envs * 32 / 0.5 / 10, "vram_peak_mib": 700.0 + envs / 100}), flush=True)
    (run / "state.json").write_text(json.dumps({"status": "training", "completed_updates": done[0]}))
    if done[0] == 2:
        if env("FAKE_FOREIGN_AT") == "2": (base / "foreign.pid").write_text(env("FAKE_FOREIGN_PID", "0"))
        if env("FAKE_INTERRUPT") == "1": (base / "interrupt.flag").write_text("x")
        if env("FAKE_DRIFT") and int(env("FAKE_DRIFT_ENVS", str(envs))) == envs:
            with open(base / env("FAKE_DRIFT"), "ab") as f: f.write(b"#drift")
    if mode == "humanstop" and done[0] >= 2: return finish("stopped", user_stopped=True, stop_reason="User requested safe stop")
    if (run / "control.json").exists():
        return finish("stopped", user_stopped=True, stop_reason="Explicit stop request")
    if done[0] >= updates: return finish("awaiting_correction")
    if root: root.after(10, step)
if root: root.after(10, step); root.mainloop()
else:
    while True: step()
'''


def self_test() -> int:
    base = Path(tempfile.mkdtemp(prefix="resource-probe-selftest-"))
    saved = globals()["nvidia"]
    try:
        return _self_test(base)
    finally:
        globals()["nvidia"] = saved
        shutil.rmtree(base, ignore_errors=True)


def _self_test(base: Path) -> int:
    results, deadline = [], time.monotonic() + 420

    def check(name, ok, detail=""):
        results.append(bool(ok))
        print(("PASS " if ok else "FAIL ") + name + (f" ({detail})" if detail else ""), flush=True)

    for rel in ("runs/delivery", "configs", "assets/generated", "scripts", "src/loadshift_q"):
        (base / rel).mkdir(parents=True, exist_ok=True)
    (base / "configs/gui_learning.json").write_text('{"num_envs": 8192}')
    for rel in CODE_FILES:
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_text("# stub " + rel)
    fake = base / "fake_train.py"
    fake.write_text(FAKE_TRAIN)
    paths = Paths(base, fake)
    pointer = base / "runs/delivery/active-run.json"
    production_pointer = '{"pid": 1, "marker": "production-pointer"}'
    try:
        import tkinter  # noqa: F401
        has_tk = True
    except Exception:
        has_tk = False

    class FakeGpu:
        """Stands in for nvidia-smi: idle by default; foreign.pid / interrupt.flag files are written by the fake training child."""
        used, util = 300.0, 2.0
        hidden_roots = ()   # the test's foreign stand-in is invisible to the GPU listing until its pid is written to foreign.pid

        def __call__(self, apps=False):
            flag = base / "interrupt.flag"
            if flag.exists():
                flag.unlink()
                raise KeyboardInterrupt
            if apps:
                hidden = {p.pid for root in self.hidden_roots for p in tree(root)}
                listed = [p.pid for p in psutil.Process().children(recursive=True) if p.pid not in hidden]   # includes the probe's own tree: must not count as foreign
                if (base / "foreign.pid").exists():
                    listed.append(int((base / "foreign.pid").read_text()))
                return [f"{pid}, [N/A]" for pid in listed]
            return {"name": "FakeGPU", "used_mib": self.used, "total_mib": 8188.0, "temp_c": 55.0, "util_pct": self.util, "power_w": 20.0, "sm_mhz": 1500.0}

    gpu = FakeGpu()
    globals()["nvidia"] = gpu
    args = argparse.Namespace(envs=[1000, 2000], updates=6, warmup_updates=1, sample_seconds=1.0, timeout_minutes=1.0, cooldown_seconds=0, stop_grace_seconds=20, max_vram_fraction=.85,
                              min_headroom_mib=1024, max_temp_c=83, min_gain_pct=5, max_gui_stall_s=4, abort_vram_fraction=.95, abort_temp_c=88, abort_free_ram_mib=1024,
                              max_idle_util_pct=25, max_baseline_vram_mib=1536, gate_wait_seconds=2, gate_samples=2, gate_spacing_seconds=.1, self_test=True)
    global GATE_POLL_SECONDS
    GATE_POLL_SECONDS = .3
    counter = [0]

    @contextlib.contextmanager
    def scenario(name, **env):
        """One bounded case: env for the fake child, fresh out dir, per-run timeout_minutes, and a global deadline for the whole self-test."""
        assert time.monotonic() < deadline, "self-test deadline exceeded"
        counter[0] += 1
        old = {k: os.environ.get(k) for k in env}
        os.environ.update({k: str(v) for k, v in env.items()})
        for leftover in ("foreign.pid", "interrupt.flag"):
            (base / leftover).unlink(missing_ok=True)
        try:
            yield base / f"out-{counter[0]}-{name}"
        finally:
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
            for leftover in ("foreign.pid", "interrupt.flag"):
                (base / leftover).unlink(missing_ok=True)

    def sleeper():
        return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def run(out, **override):
        local = argparse.Namespace(**{**vars(args), **override})
        return execute(paths, local, out)

    pointer.write_text(production_pointer)
    mtime_before = pointer.stat().st_mtime_ns

    # 1. normal sequence: comparable, asset built by the first probe, pointer untouched, files hashed
    with scenario("normal", FAKE_ASSET=1, FAKE_UPDATE_S=0.6, FAKE_GUI=1 if has_tk else 0) as out:
        report = run(out)
    first, second = report["probes"]
    check("normal: sequence completes with both probes clean", report["status"] == "complete" and first["clean"] and second["clean"] and first["completed_updates"] == 6, f"{report['status']}")
    check("normal: throughput parsed (warmup skipped) and Torch peak kept separate", abs(first["throughput"]["transitions_per_s_median"] - 1000 * 32 / 0.5 / 10) < 1e-6 and first["nvidia"]["torch_reserved_peak_mib"] == 710.0 and "unattributed_delta_mib" in first["nvidia"])
    check("normal: RAM of the child tree measured", first["ram"]["working_set_peak_mib"] and first["ram"]["working_set_peak_mib"] > 90, f"{first['ram']['working_set_peak_mib']:.0f} MiB")
    check("normal: own process tree is not a foreign compute process", first["non_comparable"] == [] and first["exclusivity"]["foreign_compute_pids"] == [] and report["recommendation"]["envs"] is not None)
    check("normal: production pointer neither rewritten nor restored (no production write)", pointer.read_text() == production_pointer and pointer.stat().st_mtime_ns == mtime_before and report["active_pointer"]["action"] == "unchanged")
    check("normal: hashes cover build_asset.py, terrain_lookup.py and the generated asset", {"scripts/build_asset.py", "src/loadshift_q/terrain_lookup.py"} <= set(report["code_sha256"]) and len(report["asset"]["sha256_after_first_probe"] or "") == 64)
    check("normal: initially missing asset is reported truthfully, not as drift", report["asset"]["initial"] == "missing" and report["asset"]["rebuilt_by_first_probe"] is True and report["asset"]["sha256_before_first_probe"] is None and not second["non_comparable"])
    check("normal: report, markdown and samples written", all((out / n).exists() for n in ("report.json", "report.md", "samples-1000.jsonl", "samples-2000.jsonl")))
    check("normal: scope states the flat-only ceiling and the profile is untouched", "rough" in report["scope"]["claim_limit"].lower() and "flat" in report["scope"]["terrain"] and report["profile"]["edited"] is False)
    if has_tk:
        check("normal: GUI window found and responding", first["gui"]["samples"] >= 2 and first["gui"]["not_responding_samples"] == 0 and first["gui"]["window"] == "Newton Viewer", f"{first['gui']['samples']} pings")
        with scenario("hung", FAKE_MODE="hung", FAKE_UPDATE_S=0.6) as out:
            hung = run(out, envs=[1000])["probes"][0]
        check("blocked GUI thread is reported as not responding", hung["gui"]["ping_timeouts"] >= 3 and hung["gui"]["not_responding_samples"] >= 1 and hung["gui"]["longest_unresponsive_s"] >= 4, f"{hung['gui']['ping_timeouts']} timeouts, longest {hung['gui']['longest_unresponsive_s']:.0f} s")
    else:
        print("SKIP GUI checks (tkinter unavailable)")

    # 2. timeout -> cooperative stop, never a recommendation
    with scenario("timeout", FAKE_UPDATE_S=0.5, FAKE_GUI=0) as out:
        report = run(out, envs=[1000, 2000], updates=150, timeout_minutes=0.05)
    aborted = report["probes"][0]
    check("timeout: cooperative stop, probe ends, not clean, no recommendation", aborted["aborted_reason"] and aborted["exit_code"] == 0 and not aborted["clean"] and report["recommendation"]["envs"] is None, f"{aborted['aborted_reason']}, {aborted['completed_updates']} updates, status {report['status']}")

    # 3. human stop (GUI save-stop): the next candidate is never launched, nothing is recommended
    with scenario("humanstop", FAKE_MODE="humanstop", FAKE_UPDATE_S=0.3, FAKE_GUI=0) as out:
        report = run(out)
    check("human stop: sequence ends after the stopped probe, 2000 never launched", report["status"] == "human_stopped" and len(report["probes"]) == 1 and report["probes"][0]["human_stopped"] and not (out / "resource-probe-2000").exists() and any("2000" in n for n in report["not_run"]), report["status"])
    check("human stop: no recommendation, report and samples preserved", report["recommendation"]["envs"] is None and (out / "samples-1000.jsonl").stat().st_size > 0 and (out / "report.json").exists())
    with scenario("interrupt", FAKE_INTERRUPT=1, FAKE_UPDATE_S=0.5, FAKE_GUI=0) as out:
        report = run(out)
    check("operator Ctrl+C: cooperative stop of the probe, sequence ends, next candidate not launched", report["status"] == "human_stopped" and len(report["probes"]) == 1 and report["probes"][0]["human_stopped"] and report["recommendation"]["envs"] is None, report["status"])

    # 4. exclusive GPU: foreign compute processes are detected, never stopped, never recommended
    foreign = sleeper()
    gpu.hidden_roots = (foreign.pid,)
    try:
        with scenario("foreign-preflight") as out:
            (base / "foreign.pid").write_text(str(foreign.pid))
            report = run(out)
        check("foreign PID at preflight: refused, nothing launched, no recommendation, foreign job untouched", report["status"] == "refused" and report["probes"] == [] and report["recommendation"]["envs"] is None and foreign.poll() is None and str(foreign.pid) in (report["reason"] or ""), report["status"])
        with scenario("foreign-mid", FAKE_FOREIGN_AT=2, FAKE_FOREIGN_PID=foreign.pid, FAKE_UPDATE_S=0.8, FAKE_GUI=0) as out:
            report = run(out, updates=40)
        probe = (report["probes"] or [{}])[0]
        check("foreign PID mid-probe: non-comparable, cooperative stop, no 2nd probe, no recommendation, foreign job still running",
              report["status"] == "non_comparable" and len(report["probes"]) == 1 and probe.get("non_comparable") and "foreign" in (probe.get("aborted_reason") or "") and report["recommendation"]["envs"] is None and foreign.poll() is None, f"{report['status']}: {probe.get('aborted_reason')} {report['reason'][:120] if report['reason'] else ''}")
        check("foreign PID mid-probe: samples keep the flagged PID", any(foreign.pid in (s.get("foreign_compute_pids") or []) for s in (json.loads(l) for l in (out / "samples-1000.jsonl").read_text().splitlines())))
        with scenario("foreign-between", FAKE_UPDATE_S=0.3, FAKE_GUI=0) as out:
            original_probe = globals()["run_probe"]

            def then_foreign(*a, **k):                       # the foreign job starts in the gap after probe 1, deterministically
                result = original_probe(*a, **k)
                (base / "foreign.pid").write_text(str(foreign.pid))
                return result

            globals()["run_probe"] = then_foreign
            try:
                report = run(out)
            finally:
                globals()["run_probe"] = original_probe
        check("foreign PID between probes: gate fails, partial report kept, 2000 not launched, no recommendation", report["status"] == "gate_failed" and len(report["probes"]) == 1 and report["gate"]["between_probes"] and not report["gate"]["between_probes"][0]["ok"] and report["recommendation"]["envs"] is None and not (out / "resource-probe-2000").exists(), report["status"])
        check("foreign job survived every scenario", foreign.poll() is None)
    finally:
        gpu.hidden_roots = ()
        for child in tree(foreign.pid)[1:] + [psutil.Process(foreign.pid)] if foreign.poll() is None else []:   # the test's own stand-in, children first
            with contextlib.suppress(psutil.Error):
                child.kill()
    gpu.used = 3000.0
    with scenario("busy-vram") as out:
        report = run(out)
    gpu.used, gpu.util = 300.0, 90.0
    with scenario("busy-util") as out:
        report_util = run(out)
    gpu.util = 2.0
    check("busy baseline (VRAM or utilization) is refused before launching", report["status"] == "refused" and report_util["status"] == "refused" and report["probes"] == [] and "baseline limit" in report["reason"] and "idle limit" in report_util["reason"])
    from filelock import FileLock
    held = FileLock(str(base / "runs/delivery/gpu.lock"))
    held.acquire(timeout=0)
    try:
        with scenario("lock-held") as out:
            report = run(out)
    finally:
        held.release()
    check("held gpu.lock (another project GPU job) is refused", report["status"] == "refused" and "gpu.lock" in report["reason"] and report["probes"] == [])

    # 5. drift keeps the partial report and samples, states the reason, recommends nothing
    with scenario("drift-code", FAKE_DRIFT="src/loadshift_q/terrain_lookup.py", FAKE_UPDATE_S=0.3, FAKE_GUI=0) as out:
        report = run(out)
    check("code drift during a probe: invalid_drift, reason names the file, 2000 not launched, no recommendation", report["status"] == "invalid_drift" and "terrain_lookup.py" in report["reason"] and len(report["probes"]) == 1 and report["recommendation"]["envs"] is None and not (out / "resource-probe-2000").exists(), report["reason"])
    check("code drift: partial report and every sample preserved on disk (no lost data)", json.loads((out / "report.json").read_text())["status"] == "invalid_drift" and len((out / "samples-1000.jsonl").read_text().splitlines()) == report["probes"][0]["samples"] > 0 and EXIT_CODES[report["status"]] != 0)
    with scenario("drift-asset", FAKE_ASSET=1, FAKE_DRIFT="assets/generated/anymal_c_box.usda", FAKE_DRIFT_ENVS=2000, FAKE_UPDATE_S=0.3, FAKE_GUI=0) as out:
        report = run(out)
    check("asset changed during the second probe: invalid_drift, both probes preserved, no recommendation", report["status"] == "invalid_drift" and len(report["probes"]) == 2 and "anymal_c_box.usda" in report["reason"] and report["recommendation"]["envs"] is None, report["reason"])

    # 6. pointers: only a pointer owned by this probe is restored, a newer foreign one is preserved
    with scenario("pointer-own", FAKE_POINTER="own", FAKE_UPDATE_S=0.3, FAKE_GUI=0) as out:
        report = run(out, envs=[1000])
    own_ok = pointer.read_text() == production_pointer and report["active_pointer"]["action"] == "restored-probe-pointer"
    with scenario("pointer-foreign", FAKE_POINTER="foreign", FAKE_UPDATE_S=0.3, FAKE_GUI=0) as out:
        report = run(out, envs=[1000])
    foreign_pointer = json.loads(pointer.read_text())
    check("pointer written by a probe into its own folder is restored", own_ok)
    check("newer foreign/production pointer is preserved, never clobbered", report["active_pointer"]["action"] == "preserved-foreign-pointer" and foreign_pointer.get("pid") == 7, report["active_pointer"]["action"])
    pointer.write_text(production_pointer)

    # 7. an unexpected error still leaves the finished probes on disk
    original, calls = globals()["run_probe"], [0]

    def flaky(*a, **k):
        calls[0] += 1
        if calls[0] == 2:
            raise RuntimeError("injected failure")
        return original(*a, **k)

    globals()["run_probe"] = flaky
    try:
        with scenario("error", FAKE_UPDATE_S=0.3, FAKE_GUI=0) as out:
            report = run(out)
    finally:
        globals()["run_probe"] = original
    check("unexpected error: status error with the reason, finished probe preserved, no recommendation", report["status"] == "error" and "injected failure" in report["reason"] and len(report["probes"]) == 1 and (out / "samples-1000.jsonl").exists() and report["recommendation"]["envs"] is None)

    # 8. advisory logic on synthetic numbers
    lim = argparse.Namespace(**{k: getattr(args, k) for k in ("max_vram_fraction", "min_headroom_mib", "max_temp_c", "min_gain_pct", "max_gui_stall_s", "abort_free_ram_mib")})

    def fake_probe(envs, tps, used, temp=70, hung=0, clean=True, non_comparable=(), human=False):
        return {"envs": envs, "clean": clean, "exit_code": 0, "completed_updates": 20, "requested_updates": 20, "aborted_reason": None, "stderr_error_markers": [], "non_comparable": list(non_comparable), "human_stopped": human,
                "throughput": {"transitions_per_s_median": tps}, "nvidia": {"total_peak_used_mib": used, "total_mib": 8188, "peak_fraction": used / 8188, "headroom_mib": 8188 - used, "temp_peak_c": temp},
                "ram": {"system_free_min_mib": 30000}, "gui": {"samples": 20, "not_responding_samples": hung, "longest_unresponsive_s": 0}}
    check("recommend: faster safe candidate wins", recommend([fake_probe(8192, 40000, 4600), fake_probe(12288, 46000, 6000)], lim)["envs"] == 12288)
    check("recommend: VRAM above the fraction keeps the baseline", recommend([fake_probe(8192, 40000, 4600), fake_probe(12288, 46000, 7300)], lim)["envs"] == 8192)
    check("recommend: GUI stall keeps the baseline", recommend([fake_probe(8192, 40000, 4600), fake_probe(12288, 46000, 6000, hung=3)], lim)["envs"] == 8192)
    check("recommend: gain below the minimum keeps the baseline", recommend([fake_probe(8192, 40000, 4600), fake_probe(12288, 41000, 6000)], lim)["envs"] == 8192)
    check("recommend: failed baseline is undetermined", recommend([fake_probe(8192, 40000, 4600, clean=False), fake_probe(12288, 46000, 6000)], lim)["envs"] is None)
    check("recommend: any non-comparable probe means no recommendation", recommend([fake_probe(8192, 40000, 4600), fake_probe(12288, 46000, 6000, non_comparable=["foreign compute process"])], lim)["envs"] is None)
    check("recommend: human stop, drift or any unfinished status means no recommendation", recommend([fake_probe(8192, 40000, 4600), fake_probe(12288, 46000, 6000, human=True)], lim)["envs"] is None
          and recommend([fake_probe(8192, 40000, 4600), fake_probe(12288, 46000, 6000)], lim, status="invalid_drift")["envs"] is None)
    print(f"Self-test: {sum(results)}/{len(results)} passed")
    return 0 if all(results) else 1


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--envs", type=int, nargs="+", default=[8192, 12288], help="first value is the baseline")
    p.add_argument("--updates", type=int, default=20, help="finite --smoke-updates per probe (stays below 500, never a boundary)")
    p.add_argument("--warmup-updates", type=int, default=2)
    p.add_argument("--sample-seconds", type=float, default=1.0)
    p.add_argument("--timeout-minutes", type=float, default=30)
    p.add_argument("--stop-grace-seconds", type=float, default=120, help="after a cooperative stop request, then the probe's own processes are killed")
    p.add_argument("--cooldown-seconds", type=float, default=45)
    p.add_argument("--gate-wait-seconds", type=float, default=120, help="between probes: how long to wait for an idle, exclusive GPU before the sequence ends")
    p.add_argument("--gate-samples", type=int, default=3)
    p.add_argument("--gate-spacing-seconds", type=float, default=1.0)
    p.add_argument("--max-idle-util-pct", type=float, default=25, help="GPU utilization above this is not idle (preflight and between probes)")
    p.add_argument("--max-baseline-vram-mib", type=float, default=1536, help="GPU memory already in use above this is not a safe baseline")
    p.add_argument("--max-vram-fraction", type=float, default=.85, help="candidate rejected above this share of total GPU memory")
    p.add_argument("--min-headroom-mib", type=float, default=1024)
    p.add_argument("--max-temp-c", type=float, default=83)
    p.add_argument("--min-gain-pct", type=float, default=5)
    p.add_argument("--max-gui-stall-s", type=float, default=4)
    p.add_argument("--abort-vram-fraction", type=float, default=.95)
    p.add_argument("--abort-temp-c", type=float, default=88)
    p.add_argument("--abort-free-ram-mib", type=float, default=4096)
    p.add_argument("--out", type=Path)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    args.self_test = bool(args.self_test)
    if args.self_test:
        return self_test()
    if args.updates < 1 or args.updates >= 500 or any(e < 1 for e in args.envs) or len(args.envs) < 2:
        p.error("need >= 2 positive env counts and 1 <= updates < 500")
    paths = Paths()
    out = args.out or ROOT / "runs/experiments/resource-probes" / time.strftime("resource-%Y%m%d-%H%M%S")
    if args.plan:
        info = preflight(paths, args)
        info.pop("pointer_before")
        print(json.dumps({"out": str(out), "preflight": info, "commands": [paths.command(out / f"resource-probe-{e}" / "run", e, args.updates) for e in args.envs],
                          "env": {"PXR_WORK_THREAD_LIMIT": "1"}, "scope": SCOPE}, indent=2))
        return 0 if not info["problems"] else 1
    report = execute(paths, args, out)
    print((out / "report.md").read_text(encoding="utf-8"))
    print(f"\nstatus: {report['status']}  report: {out / 'report.json'}")
    return EXIT_CODES.get(report["status"], 1)


if __name__ == "__main__":
    raise SystemExit(main())
