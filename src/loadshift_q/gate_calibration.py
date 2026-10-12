"""Numeric/video calibration of the success criteria (user rule, 2026-10-05, restated 2026-10-06).

The numeric gate and the video review check each other:
- numeric pass + wrong motion on video  -> the numeric criterion is too loose: add or promote a clause;
- video pass + numeric fail              -> the numeric criterion is too strict: demote or relax the clause that blocked it.
A disagreement is a criterion problem first, never a training problem. Training changes are allowed only when both fail.

Every 500n review runs `calibrate` with one visual verdict per trial (no "pending"). It names the blocking clause, the
required action and whether a training change is allowed. `rejudge` re-scores every earlier sweep of a stage under the
current criteria, so a sweep that already did the task is found again after a criterion change. `training_health` detects
a criterion change that stopped the motion in training (the 8826 case: training success .92 -> 0).
"""
import datetime
import hashlib
import itertools
import json
import math
from pathlib import Path

from loadshift_q.docking import CRITERIA_PATH, GATING_STOP_CLAUSES, STOP_CLAUSES, load_criteria, stop_view
from loadshift_q.lenient_gate import TOLERANCE, replay

STOP_S = .5
STEP_S = .02
EPS = 1e-9
SAFETY_FAILURES = ("fall", "cargo_lost", "contact_force", "unsafe_body_contact")
# A clause the user set may be relaxed by the user's 2026-10-02 leniency (25 %); beyond that the user decides.
USER_RELAX_LIMIT = TOLERANCE


class VisualVerdictRequired(ValueError):
    """Calibration needs one pass/fail verdict with an observation for every trial."""


def stop_analysis(rows, gating=None):
    """Longest continuous supported stop until the first lower entry: as gated now, with each gating clause removed and
    with each diagnostic clause added. Removing a clause that makes the stop qualify names it as the blocker."""
    gating = list(GATING_STOP_CLAUSES if gating is None else gating)
    diagnostic = [n for n in STOP_CLAUSES if n not in gating]
    variants = {"current": gating}
    variants.update({f"without:{n}": [c for c in gating if c != n] for n in gating if n != "distance_in_brake_radius"})
    variants.update({f"with:{n}": gating+[n] for n in diagnostic})
    table = []; misses = dict.fromkeys(STOP_CLAUSES, 0)
    for row in rows:
        values = {n: bool(f(stop_view(row))) for n, f in STOP_CLAUSES.items()}
        table.append(values)
        if values["distance_in_brake_radius"]:
            for n, ok in values.items():misses[n] += not ok
        if row.get("dock_phase") in ("lower", "hold", "done"):break
    def longest(clauses):
        run = best = 0.
        for values in table:
            run = run+STEP_S if all(values[c] for c in clauses) else 0.; best = max(best, run)
        return best
    best = {k: longest(c) for k, c in variants.items()}
    qualified = best["current"] >= STOP_S-EPS
    blocking = []
    if not qualified:
        # The smallest set of gating clauses whose removal lets the recorded stop qualify. Clauses can block jointly.
        removable = [n for n in gating if n != "distance_in_brake_radius"]
        for size in range(1, len(removable)+1):
            blocking = [list(c) for c in itertools.combinations(removable, size)
                        if longest([g for g in gating if g not in c]) >= STOP_S-EPS]
            if blocking:break
    rows_in_radius = sum(v["distance_in_brake_radius"] for v in table)
    return {"qualified": qualified, "longest_s": round(best["current"], 3), "blocking_sets": blocking,
        "blocking": sorted({c for group in blocking for c in group}),
        "would_block": [k[5:] for k in variants if k.startswith("with:") and qualified and best[k] < STOP_S-EPS],
        "longest_by_variant_s": {k: round(v, 3) for k, v in best.items()}, "rows_in_brake_radius": rows_in_radius,
        "misses_in_brake_radius": {k: v for k, v in misses.items() if v}}


def trial_numeric(trial, rows):
    """Re-score one recorded mission under the current criteria (strict) and under the user's 25 % leniency."""
    from loadshift_q.goal_reach import CONTRACTS as GOAL_CONTRACTS
    if trial.get('docking_contract') in GOAL_CONTRACTS:
        from loadshift_q.goal_reach import numeric_success,transport_safety_failure
        passed=numeric_success(trial,rows);safety=transport_safety_failure(trial,rows)
        reasons=[] if passed else ['fall or cargo loss' if safety else 'no arrival within the goal-reaching deadline']
        return dict(passed=passed,lenient_passed=passed,safety_failure=safety,strict={'passed':passed,'reasons':reasons},lenient={'passed':passed,'reasons':reasons},
                    stop={'qualified':True,'blocking':[],'blocking_sets':[],'would_block':[]})
    from loadshift_q.mission_speed import approach_deadline
    deadline = approach_deadline(trial["scenario"]["level"], float(trial.get("mission_distance") or 2.))
    strict, lenient = replay(rows, deadline, 1.), replay(rows, deadline, TOLERANCE)
    safety = (strict.get("failure") or {}).get("kind") in SAFETY_FAILURES or trial.get("fall") or trial.get("cargo_loss")
    return {"passed": bool(strict["passed"]) and not safety, "lenient_passed": bool(lenient["passed"]) and not safety,
        "safety_failure": bool(safety), "strict": strict, "lenient": lenient, "stop": stop_analysis(rows)}


def read_visual(path_or_dict, count):
    visual = path_or_dict if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text(encoding="utf-8"))
    by_trial = {v.get("trial"): v for v in visual.get("trials", [])}
    problems = []
    for i in range(count):
        v = by_trial.get(i)
        if not v or v.get("verdict") not in ("pass", "fail") or not str(v.get("observation", "")).strip():
            problems.append(f"trial {i}: needs verdict pass/fail and an observation")
        elif v["verdict"] == "fail" and not str(v.get("defect", "")).strip():
            problems.append(f"trial {i}: a failed video names the defect it saw")
    if not visual.get("reviewer"):problems.append("no reviewer")
    if problems:raise VisualVerdictRequired("; ".join(problems))
    return visual, by_trial


def calibrate(report, visual, base, criteria=None):
    """One sweep: compare video and numeric per trial and return the required action. Never returns 'pending'."""
    from loadshift_q.training_gate import _resolve
    criteria = criteria or load_criteria()
    if report.get('schema')=='delivery701-goal-v1':
        from loadshift_q.goal_reach import CONTRACT as GOAL_CONTRACT
        criteria={**criteria,'contract':GOAL_CONTRACT}
    owners = {n: c["owner"] for n, c in criteria["stop_clauses"].items()}
    trials = report["trials"]
    visual, by_trial = read_visual(visual, len(trials))
    results = []
    for i, t in enumerate(trials):
        rows = json.loads(_resolve(base, t["timeseries"]).read_text(encoding="utf-8"))
        numeric = trial_numeric(t, rows)
        video = by_trial[i]["verdict"]
        entry = {"trial": i, "stage": t["scenario"]["level"]+1, "round": t.get("round"), "video": video,
            "observation": by_trial[i]["observation"], "numeric_recorded": bool(t.get("success")), "numeric_now": numeric["passed"],
            "numeric_lenient": numeric["lenient_passed"], "numeric_reasons": numeric["strict"]["reasons"], "stop": numeric["stop"]}
        if video == "pass" and numeric["passed"]:
            entry.update(case="agree_pass", action="none")
        elif video == "fail" and not numeric["passed"]:
            entry.update(case="agree_fail", action="train", defect=by_trial[i]["defect"])
        elif video == "pass":
            entry["case"] = "video_pass_numeric_fail"
            stop = numeric["stop"]
            if numeric["safety_failure"]:
                entry.update(action="recheck_video", why="the numeric record shows a safety failure the video verdict did not report")
            elif not stop["qualified"] and stop["blocking"]:
                agent_sets = [g for g in stop["blocking_sets"] if all(owners[c] == "agent" for c in g)]
                if agent_sets:entry.update(action="demote", clauses=agent_sets[0], why="agent-made clauses blocked a stop the video accepts")
                elif numeric["lenient_passed"]:entry.update(action="lenient_pass", why="user clause within the user's 25 % leniency")
                else:entry.update(action="user_decision", clauses=stop["blocking"], why="a user clause blocks a stop the video accepts")
            elif numeric["lenient_passed"]:
                entry.update(action="lenient_pass", why="within the user's 25 % leniency: "+"; ".join(numeric["strict"]["reasons"]))
            else:
                entry.update(action="user_decision", why="beyond the 25 % leniency: "+"; ".join(numeric["strict"]["reasons"]))
        else:
            entry.update(case="numeric_pass_video_fail", defect=by_trial[i]["defect"])
            entry["candidates"] = [c for c in numeric["stop"]["would_block"]]
            entry.update(action="tighten", why="the numeric gate accepted a motion the video rejects")
        results.append(entry)
    # A tightening candidate must not fail any trial the video accepted.
    accepted = [r for r in results if r["video"] == "pass"]
    for r in results:
        if r["action"] == "tighten":
            r["candidates"] = [c for c in r["candidates"] if all(c not in a["stop"]["would_block"] for a in accepted)]
            if not r["candidates"]:r["new_clause_needed"] = r["defect"]
    actions = {r["action"] for r in results}
    if "recheck_video" in actions:required = "recheck_video"
    elif actions & {"demote", "tighten"}:required = "criterion_change"
    elif "user_decision" in actions:required = "user_decision"
    elif actions <= {"none", "lenient_pass"}:required = "promote"
    else:required = "train"
    return {"schema": "gate-calibration-v1", "criteria_contract": criteria["contract"], "evaluation_sha256": report.get("evaluation_sha256"),
        "checkpoint_sha256": report.get("checkpoint_sha256"), "completed_updates": report.get("completed_updates"),
        "required_action": required, "training_change_allowed": required == "train",
        "lenient": required == "promote" and "lenient_pass" in actions,
        "visual_reviewer": visual.get("reviewer"), "visual_method": visual.get("method"), "trials": results}


def rejudge(stage_dir):
    """Re-score every completed sweep of one stage under the current criteria; list sweeps that now pass."""
    stage_dir = Path(stage_dir); found = []
    for evaluation in sorted(stage_dir.glob("model_*/full-sweep/evaluation.json"), key=lambda p: int(p.parts[-3].split("_")[1])):
        base = evaluation.parent
        if not (base/"READY.json").is_file():continue
        report = json.loads(evaluation.read_text(encoding="utf-8"))
        numeric = []
        for t in report["trials"]:
            rows = json.loads((base/t["timeseries"]).read_text(encoding="utf-8"))
            numeric.append(trial_numeric(t, rows)["passed"])
        visual_path = base.parent/"operator-review"/"visual-trials.json"
        visual = None
        if visual_path.is_file():
            data = json.loads(visual_path.read_text(encoding="utf-8"))
            visual = [{v["trial"]: v["verdict"] for v in data.get("trials", [])}.get(i) for i in range(len(numeric))]
        state = ("promotion_candidate" if all(numeric) and visual and all(v == "pass" for v in visual)
            else "needs_visual" if all(numeric) else "numeric_fail")
        found.append({"model": base.parent.name, "completed_updates": report.get("completed_updates"), "numeric_now": numeric,
            "video": visual, "state": state})
    return found


def training_health(log_dirs, change_update, window=250, minimum=100):
    """Training success and lowering exposure around a criterion change. A collapse means the change blocked the motion."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    series = {"Delivery/mission_success": {}, "Episode_Reward/docking_progress": {}}
    for d in log_dirs:
        for f in Path(d).glob("events.out.tfevents.*"):
            acc = EventAccumulator(str(f), size_guidance={"scalars": 0}); acc.Reload()
            for tag, out in series.items():
                if tag in acc.Tags()["scalars"]:out.update({e.step: e.value for e in acc.Scalars(tag)})
    def mean(tag, lo, hi):
        values = [v for s, v in series[tag].items() if lo <= s < hi and math.isfinite(v)]
        return (sum(values)/len(values) if values else None), len(values)
    before, n_before = mean("Delivery/mission_success", change_update-window, change_update)
    after, n_after = mean("Delivery/mission_success", change_update+1, change_update+1+window)
    dock_after, _ = mean("Episode_Reward/docking_progress", change_update+1, change_update+1+window)
    collapsed = (n_after >= minimum and before is not None and before > .2 and after is not None and after < .5*before)
    # Near-zero success for a whole window means training sees no success signal at all, whatever it was before.
    stalled = n_after >= minimum and after is not None and after < .05
    return {"change_update": change_update, "success_before": before, "success_after": after, "updates_before": n_before,
        "updates_after": n_after, "docking_reward_after": dock_after, "collapsed": collapsed, "stalled": stalled,
        "action": ("revert_last_criterion_change" if collapsed else "check_gating_clauses_in_training" if stalled
                   else "wait" if n_after < minimum else "none")}


def gating_signature(criteria):
    gating = sorted(n for n, c in criteria["stop_clauses"].items() if c["status"] == "gating")
    return hashlib.sha256(",".join(gating).encode()).hexdigest()[:8]


def ground_clause(clause, meaning, by, evidence, video_trials, contract, notes=(), path=CRITERIA_PATH, today=None):
    """Re-base a gating clause's value on the user's definition and measurements, keeping its status. A new contract name marks
    that earlier success rates are not comparable; the change records why and which video trials it rests on."""
    path = Path(path); data = json.loads(path.read_text(encoding="utf-8"))
    entry = data["stop_clauses"][clause]
    if by != "user" and not video_trials:raise ValueError("A grounded change needs the video trials it rests on")
    if contract == data["contract"]:raise ValueError("A changed value needs a new contract name")
    today = today or datetime.date.today().isoformat()
    entry["meaning"] = meaning; entry["owner"] = "agent" if by != "user" else "user"
    entry["history"].append({"date": today, "to": entry["status"], "by": by, "evidence": evidence, "meaning": meaning, "video_trials": list(video_trials)})
    data["contract"] = contract
    data["changes"].append({"date": today, "contract": contract, "clause": clause, "meaning": meaning, "by": by, "evidence": evidence,
        "notes": list(notes), "applied_update": None})
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    load_criteria(path)
    return data


def apply_change(clause, status, by, evidence, video_trials=None, path=CRITERIA_PATH, today=None):
    """The only writer of criteria.json. Promoting an agent clause to gating needs the video trials that justified it."""
    path = Path(path); data = json.loads(path.read_text(encoding="utf-8"))
    entry = data["stop_clauses"][clause]
    if status not in ("gating", "diagnostic") or status == entry["status"]:raise ValueError("No status change")
    if status == "gating" and by != "user" and not video_trials:raise ValueError("Gating needs video trials where the numeric gate passed a wrong motion")
    today = today or datetime.date.today().isoformat()
    entry["status"] = status
    entry["history"].append({"date": today, "to": status, "by": by, "evidence": evidence, **({"video_trials": video_trials} if video_trials else {})})
    data["contract"] = f"belly-near-ground-v5-calibrated-{gating_signature(data)}"
    data["changes"].append({"date": today, "contract": data["contract"], "clause": clause, "to": status, "by": by, "evidence": evidence,
        "applied_update": None})
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    load_criteria(path)
    return data
