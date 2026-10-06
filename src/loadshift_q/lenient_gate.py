"""User-authorized lenient promotion review (user instruction, 2026-10-02).

The user told the overseer to promote a 500n full sweep that is worth promoting without failing it on narrow numeric misses.
This module writes that judgement down so it can be audited. It replays every recorded mission through the docking state
machine of loadshift_q.docking and widens only the magnitude thresholds by TOLERANCE (25 %): the approach deadline, the
supported-stop speed, the posture tilt, the brake radius, the leg-fold angles, the belly clearance, the hold linear/angular
speeds and the touchdown speed.

Never widened: the full mission distance (each corner mission's sampled 5..8 m, or 2 m on legacy records), the .25 m arrival circle (base and belly bottom), >= 3 supported feet, the .5 s supported
stop and the 1 s hold durations, and every safety failure (tilt > 45 deg, cargo loss, belly contact force, body contact the
docking state does not allow). Integrity (READY/freeze/checkpoint/evaluation/video/timeseries hashes, stages 1..current twice,
fresh seeds, complete recordings) stays exactly the strict gate's. Pure Python except the checkpoint check, which loads torch.
"""
import hashlib
import json
import math
from pathlib import Path

from loadshift_q.docking import (BELLY_CLEARANCE_MAX, BRAKE_RADIUS, CONTACT_FORCE_MAX, DOCKING_CONTRACT, GATING_STOP_CLAUSES, HFE_MIN,
    KFE_MIN, RADIUS, TILT_DEG, TOUCHDOWN_SPEED, stop_trigger, stop_view)
from loadshift_q.goals import MISSION_CONTRACT, MISSION_DISTANCE_RANGE

TOLERANCE = 1.25
# These stop clauses are widened below; any other gating clause in criteria.json is applied unchanged.
WIDENED_STOP_CLAUSES = ("distance_in_brake_radius", "horizontal_speed", "tilt", "three_feet_contact")
FALL_TILT_DEG = 45.
STOP_S = .5
HOLD_S = 1.
STEP_S = .02
EPS = 1e-9
INSTRUCTION = "승급할만 하다 싶으면 너무 엄격하게 보지 말고 승급시켜"


def thresholds(tolerance=TOLERANCE):
    """The docking magnitudes after widening; tolerance 1 is the strict contract."""
    return {"approach_deadline_scale": tolerance, "brake_radius": BRAKE_RADIUS*tolerance, "stable_speed": .05*tolerance,
        "tilt_deg": TILT_DEG*tolerance, "hfe_min": HFE_MIN/tolerance, "kfe_min": KFE_MIN/tolerance,
        "clearance_max": BELLY_CLEARANCE_MAX*tolerance, "hold_linear_speed": .05*tolerance, "hold_angular_speed": .2*tolerance,
        "touchdown_speed": TOUCHDOWN_SPEED*tolerance}


def replay(series, deadline, tolerance=TOLERANCE):
    """One recorded mission through the docking state machine with widened magnitudes: the measured result and its first failure."""
    t = thresholds(tolerance)
    phase, stopped, held, best_hold, touchdown = "approach", 0., 0., 0., 0.
    approach_time = done_at = hold_start = failure = None
    previous_time, previous_linear, max_tilt = 0., None, 0.
    for s in series:
        # Whole 20 ms control steps, as the env advances the docking machine: every recorded time is float32 (26.239998 for 26.24),
        # and summing raw or 6-decimal differences left exactly-1 s holds at 0.999999 s (stage 2, 1500 trial 1 and 3000 trial 1).
        now = float(s["time_s"]); dt = round((now-previous_time)/STEP_S)*STEP_S; previous_time = now
        tilt = max(abs(s["roll_deg"]), abs(s["pitch_deg"])); max_tilt = max(max_tilt, tilt)
        stable = s["speed"] < t["stable_speed"] and tilt <= t["tilt_deg"]
        inside = s["distance"] < RADIUS
        if phase in ("approach", "brake"):
            phase = "brake" if s["distance"] < t["brake_radius"] else "approach"
            other = tuple(c for c in GATING_STOP_CLAUSES if c not in WIDENED_STOP_CLAUSES)
            stopped = stopped+dt if phase == "brake" and stable and s["feet_supported"] >= 3 and stop_trigger(stop_view(s), other) else 0.
            if stopped >= STOP_S-EPS:
                phase, approach_time = "lower", now
        contact = s["belly_force_n"] > 1.
        folded = s["min_hfe_abs"] >= t["hfe_min"] and s["min_kfe_abs"] >= t["kfe_min"]
        clearance = s.get("belly_clearance_m")
        clearance = math.inf if clearance is None else float(clearance)
        bottom = s.get("belly_bottom_position")
        bottom_inside = (bottom is not None and all(v is not None and math.isfinite(v) for v in bottom)
            and math.dist(bottom[:2], s["goal"][:2]) < RADIUS)
        near = math.isfinite(clearance) and -.005 <= clearance <= t["clearance_max"]
        ready = phase in ("lower", "hold", "done") and inside and stable and folded and near and bottom_inside
        point = s.get("contact_point_goal_distance_m")
        allowed = bool(s.get("dock_allowed")) or (ready and point is not None and point < RADIUS)
        if contact and phase == "lower" and previous_linear is not None:
            touchdown = max(touchdown, previous_linear)
            if touchdown > t["touchdown_speed"] and failure is None:
                failure = {"kind": "touchdown_speed", "time_s": now, "value": touchdown}
        if failure is None:
            if tilt > FALL_TILT_DEG:failure = {"kind": "fall", "time_s": now, "value": tilt}
            elif s.get("cargo_lost"):failure = {"kind": "cargo_lost", "time_s": now, "value": None}
            elif s["belly_force_n"] > CONTACT_FORCE_MAX:failure = {"kind": "contact_force", "time_s": now, "value": s["belly_force_n"]}
            elif s.get("body_contact") and not allowed:failure = {"kind": "unsafe_body_contact", "time_s": now, "value": None}
        if phase in ("lower", "hold", "done"):
            holding = (ready and s["feet_supported"] >= 3 and s["linear_speed"] < t["hold_linear_speed"]
                and s["angular_speed"] < t["hold_angular_speed"] and failure is None)
            if holding and held == 0.:hold_start = now
            held = held+dt if holding else 0.
            best_hold = max(best_hold, held)
            phase = "done" if held >= HOLD_S-EPS else ("hold" if holding else "lower")
            if phase == "done" and done_at is None:done_at = now
        previous_linear = float(s["linear_speed"])
    limit = deadline*tolerance
    on_time = approach_time is not None and approach_time <= limit+EPS
    reasons = []
    if failure:reasons.append(f"{failure['kind']} at {failure['time_s']:.2f}s")
    if approach_time is None:reasons.append("no supported stop")
    elif not on_time:reasons.append(f"supported stop {approach_time:.2f}s > {limit:.2f}s")
    if done_at is None:reasons.append(f"no {HOLD_S:.0f}s near-ground hold (longest {best_hold:.2f}s)")
    last = series[-1] if series else {}
    return {"tolerance": tolerance, "passed": not reasons, "reasons": reasons, "approach_time_s": approach_time,
        "approach_limit_s": limit, "hold_start_s": hold_start, "done_at_s": done_at, "longest_hold_s": best_hold,
        "touchdown_speed": touchdown, "max_tilt_deg": max_tilt, "failure": failure, "final_phase": phase,
        "final_distance": last.get("distance"), "final_clearance_m": last.get("belly_clearance_m"),
        "final_tilt_deg": max(abs(last.get("roll_deg", 0.)), abs(last.get("pitch_deg", 0.))) if last else None}


def reproduces(record, strict):
    """The tolerance-1 replay must reproduce the native record, else the widened replay is not trusted."""
    recorded = record.get("approach_time_s")
    if (recorded is None) != (strict["approach_time_s"] is None):return False
    if recorded is not None and abs(recorded-strict["approach_time_s"]) > STEP_S+EPS:return False
    return bool(record.get("docking_verified")) == (strict["done_at_s"] is not None)


def lenient_gate(report, review, base, strict, tolerance=TOLERANCE):
    """Promotion gate for one reviewed 500n full sweep under the user's leniency; `strict` is review_gate's own result."""
    from loadshift_q.mission_speed import approach_deadline
    from loadshift_q.training_gate import FULL_SWEEP, SCHEMA, SWEEP_INTERVAL, _resolve, digest, exam_schedule, locate_checkpoint
    base = Path(base); problems = []
    if not strict.get("evidence_verified"):problems.append(f"evidence not verified: {strict.get('evidence_reason')}")
    if not strict.get("checkpoint_intact"):problems.append("frozen checkpoint missing or changed")
    content = {k: v for k, v in report.items() if k != "evaluation_sha256"}
    if hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest() != report.get("evaluation_sha256"):problems.append("evaluation hash mismatch")
    if review.get("checkpoint_sha256") != report.get("checkpoint_sha256") or review.get("evaluation_sha256") != report.get("evaluation_sha256"):
        problems.append("review names other evidence")
    if review.get("verdict") != "pass" or not review.get("reviewer") or not review.get("evidence"):problems.append("review verdict is not pass")
    leniency = review.get("leniency") or {}
    if leniency.get("authorized_by") != "user" or leniency.get("tolerance") != tolerance:problems.append("review records no user leniency authorization")
    if report.get("schema") != SCHEMA or report.get("baseline") or report.get("smoke") or report.get("manual_promotion_exam"):problems.append("not a production sweep")
    if report.get("evidence_scope") != FULL_SWEEP or report.get("gate_scope") != FULL_SWEEP or not report.get("freeze_sha256"):problems.append("not a 500n full sweep")
    count, level = report.get("completed_updates"), report.get("level")
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0 or count % SWEEP_INTERVAL:problems.append("count is not a 500 boundary")
    if not isinstance(level, int) or isinstance(level, bool) or level < 0:
        problems.append("invalid level"); level = -1
    trials = report.get("trials") or []
    if not trials or [(t.get("round"), t.get("scenario", {}).get("level")) for t in trials] != exam_schedule(level):problems.append("not stages 1..current twice")
    if len({t.get("seed") for t in trials}) != len(trials) or any(t.get("scenario", {}).get("seed") != t.get("seed") for t in trials):
        problems.append("seeds are not fresh per mission")
    results = []
    for index, t in enumerate(trials):
        entry = {"trial": index, "seed": t.get("seed"), "stage": (t.get("scenario", {}).get("level") or 0)+1, "round": t.get("round"),
            "strict_success": bool(t.get("success")), "problems": []}
        try:
            video, series_path = _resolve(base, t.get("video")), _resolve(base, t.get("timeseries"))
            if not video or not video.is_file() or t.get("video_sha256") != digest(video):entry["problems"].append("video missing or changed")
            if not series_path or not series_path.is_file() or t.get("timeseries_sha256") != digest(series_path):entry["problems"].append("timeseries missing or changed")
            if (t.get("recording") or {}).get("complete") is not True:entry["problems"].append("recording incomplete")
            if not t.get("docking_required") or t.get("docking_contract") != DOCKING_CONTRACT:entry["problems"].append("not the docking contract")
            corner = report.get("mission_contract") == MISSION_CONTRACT
            mission = float(t.get("mission_distance") if corner else report.get("mission_distance"))
            if not ((MISSION_DISTANCE_RANGE[0] <= mission <= MISSION_DISTANCE_RANGE[1]
                    and t["scenario"].get("mission_contract") == MISSION_CONTRACT) if corner else mission == 2.):
                entry["problems"].append("not a full contract mission")
            # The stage deadline scales with this mission's distance; records store it in float32.
            deadline = approach_deadline(t["scenario"]["level"], mission)
            recorded = t.get("approach_deadline_s")
            if recorded is None or not math.isclose(recorded, deadline, rel_tol=1e-6, abs_tol=1e-5):
                entry["problems"].append("recorded deadline differs from the stage deadline")
            series = json.loads(series_path.read_text(encoding="utf-8")) if not entry["problems"] else []
            if series and (any(not math.isclose(s.get("mission_distance") or 0., mission, rel_tol=1e-6, abs_tol=1e-5) for s in series)
                    or abs(series[0]["distance"]-mission) > .05):
                entry["problems"].append("not the full mission")
            if series:
                strict_replay, widened = replay(series, deadline, 1.), replay(series, deadline, tolerance)
                entry.update(strict_replay=strict_replay, lenient=widened)
                if not reproduces(t, strict_replay):entry["problems"].append("tolerance-1 replay does not reproduce the native record")
        except (OSError, TypeError, ValueError, KeyError) as exc:
            entry["problems"].append(f"unreadable trial: {type(exc).__name__}: {exc}")
        entry["passed"] = not entry["problems"] and bool(entry.get("lenient", {}).get("passed"))
        results.append(entry)
    passed = not problems and bool(results) and all(r["passed"] for r in results)
    if passed:
        import torch
        infos = torch.load(locate_checkpoint(report, base), map_location="cpu", weights_only=True).get("infos") or {}
        if not (infos.get("schema") == SCHEMA and infos.get("completed_updates") == report["completed_updates"] and infos.get("level") == report["level"]):
            problems.append("checkpoint infos do not match the report"); passed = False
    return {**strict, "passed": passed, "gate_mode": "user-lenient", "strict_passed": strict.get("passed"), "tolerance": tolerance,
        "thresholds": thresholds(tolerance), "never_widened": ["full mission distance", ".25 m arrival circle", ">=3 supported feet", ".5 s stop", "1 s hold",
            "fall >45 deg", "cargo loss", "contact force", "unsafe body contact", "evidence integrity"],
        "authorization": {"by": "user", "date": "2026-10-02", "instruction": INSTRUCTION}, "problems": problems, "trials": results}
