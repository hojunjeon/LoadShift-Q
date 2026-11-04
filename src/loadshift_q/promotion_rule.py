"""Stage promotion by measured success rates (stage-gate-v2, manager design 2026-10-06, user-approved direction).

The old rule promoted only when every formal mission passed (stages 1..current twice). With per-mission success p the
chance is p**(2*stage): stage 2 had p ~ .75 and passed 3 of 9 sweeps, and stage 9 would pass < 1 % even at p = .75.
Two missions per stage are also too few to prove a policy. This rule measures capability on a large sample and keeps the
formal sweep as the deterministic, filmed check:

1. Training: full 5..8 m missions of the current stage in the last TRAIN_TAIL_UPDATES updates of the frozen policy's own
   lineage: the rollouts of policies N-250..N-1, selected by each episode's policy count since 2026-10-11 (tail_rows). Success >= TRAIN_SUCCESS_MIN over >= TRAIN_MIN_EPISODES, safety failures (fall, cargo loss) <= TRAIN_SAFETY_MAX.
   Earlier stages are checked the same way when the training batch contains their terrain.
2. Formal sweep (calibrated per-trial results, video included): no fall or cargo loss, >= 1 of the 2 current-stage
   missions, and >= FORMAL_POOLED_MIN of all missions.
Practice episodes (0 m, near) never count. Integrity and calibration are checked before this rule.
Safety (user 2026-10-20, applied to the training and validation rows 2026-10-21, devlog 226): a safety failure is a fall (tilt past
FALL_TILT_DEG) or a cargo loss. An unsafe body contact ends a training or validation episode before the robot can show whether it
recovers, so it is not counted as a fall; the episode is not a success either, and the contacts are reported apart ("contact").
Since the stage-8 400 review (2026-11-05, trainlog 131) goal-reach training and validation recover a bump before the stop as a formal
mission does; "contact" is then only a hard impact or a bump after the stop, and the recovered bumps are in the row's approach_contact.
Training rows count only under an accepted docking contract and the current terrain contract (mixed_terrain.CONTRACT): the
v4 terrain (2026-10-08) made every stage steeper and put obstacles on the route, so v3 successes do not prove v4 capability.
They also count only in the observation layout of the policy under test (2026-10-09): a perceptive 300-input policy (the report's schema
is training_gate.SCHEMA) is judged by perceptive rows alone, a legacy 49-input policy by legacy rows, and a row without an
observation_layout field is a legacy row. Neither layout's episodes prove the other's capability.
Goal-reach rows count only without the command scaffold (alpha 0, 2026-10-11): the stage-1 500 policy arrived in 93 % of its
alpha .95-.70 missions but crouched and stood still in both alpha-0 formal missions, so scaffolded rows do not prove the exam policy.
Deadline rule (user decision 2026-11-02, stage 7 at 4800: finish the 9 stages within one week). The user chose the formal sweep
as the main evidence: no formal fall or cargo loss, >= 1 of 2 current-stage missions, >= 75 % of all missions (unchanged), and the
large-sample check relaxed to supported stop >= 0.60 and safety failures <= 0.10 (stage-gate-v2: 0.85 / 0.03; stage-7 4400 validation
was 0.592 / 0.086). The measured rates are still reported in full at every review.
"""
import json
import math
import re
from pathlib import Path

from loadshift_q.training_gate import LEGACY_LAYOUT, body_tilt_deg, layout_of

TRAIN_TAIL_UPDATES = 250
TRAIN_MIN_EPISODES = 1000
TRAIN_SUCCESS_MIN = .60  # stage-gate-v2: .85
TRAIN_SAFETY_MAX = .10  # stage-gate-v2: .03
EARLIER_STAGE_MIN_EPISODES = 300
EARLIER_STAGE_SUCCESS_MIN = .60  # stage-gate-v2: .80
FORMAL_POOLED_MIN = .75
CURRENT_STAGE_FORMAL_MIN = 1
FALL_TILT_DEG = 45.
RULE = 'stage-gate-deadline-v1'
CACHE = Path(__file__).resolve().parents[2]/"logs"/"operator"/"window-summaries"


def _window_rows(path):
    """Compact rows [stage, full, arrived, safety, docking contract, terrain contract, observation layout, alpha, policy count] of one
    training window, cached by name, size and mtime. The policy count is the completed PPO updates of the policy that ran the episode's
    rollout (None before 2026-10-11 P0-B)."""
    path = Path(path); stat = path.stat()
    cache = CACHE/f"b-{path.parent.parent.name}-{path.stem}-{stat.st_size}-{int(stat.st_mtime)}.json"  # "b-": body tilt falls (older caches: "u-", "a-", "l-", "t-")
    if cache.is_file():return json.loads(cache.read_text(encoding="utf-8"))
    rows = []
    for x in json.loads(path.read_text(encoding="utf-8")):
        stage = (x.get("terrain_parameters") or {}).get("stage", (x.get("level") or 0)+1)
        safety = bool(x.get("cargo_lost")) or body_tilt_deg(x) > FALL_TILT_DEG
        goal=x.get('docking_contract') in ('goal-reach-v1','goal-reach-v2','goal-reach-v3','goal-reach-v4','goal-reach-v5','goal-reach-v6','goal-reach-v7','goal-reach-v8','goal-reach-v9','goal-reach-v10','goal-reach-v12')
        contact=goal and bool(x.get('unsafe_body_contact'))  # not a fall (user 2026-10-20), never a success
        from loadshift_q.goal_reach import STAGE_GATE_DOCKING
        delivered = bool(x.get("docked")) if x.get('docking_contract') == 'goal-reach-v12' and STAGE_GATE_DOCKING else True  # v12: belly hold (4000); 2026-10-15: stop-based stage gate
        rows.append([stage, x.get("training_sample_kind") == "full-mission", bool(x.get("arrived")) and delivered and (not goal or (not safety and not contact and x.get('speed_verified') is True)), safety, x.get("docking_contract"),
                     x.get("terrain_contract"), x.get("observation_layout") or LEGACY_LAYOUT, float(x.get("alpha") or 0.), x.get("policy_completed_updates")])
    CACHE.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def formal_safety_failure(trial):
    """A fall or a cargo loss in one formal mission, defined as in training (tilt > FALL_TILT_DEG, cargo lost), plus unsafe body contact.

    A belly touchdown faster than docking.TOUCHDOWN_SPEED while lowering is a failed mission, not a fall (4-1000 trial 5: 0.178 m/s,
    tilt 10 deg, cargo kept); the calibrated mission result already counts it as a failure."""
    from loadshift_q.docking import TOUCHDOWN_SPEED
    # Goal-reach records hold these fields up to the arrival; the scripted docking's own events sit in docking_diagnostic.post_arrival.
    # goal-reach-v3: the scripted docking is a diagnostic; a fall in it is a script defect, recorded as docking_fall, not the model's.
    if trial.get('docking_contract') in ('goal-reach-v1','goal-reach-v3','goal-reach-v4','goal-reach-v5','goal-reach-v6','goal-reach-v7','goal-reach-v8','goal-reach-v9','goal-reach-v10','goal-reach-v12'):return bool(trial.get('fall') or trial.get('cargo_loss') or (trial.get('max_tilt_deg') or 0.)>FALL_TILT_DEG)
    # goal-reach-v2: a fall during the scripted belly lowering is a real fall now that a legal belly touch is no longer counted as one.
    if trial.get('docking_contract')=='goal-reach-v2':return bool(trial.get('fall') or trial.get('cargo_loss') or trial.get('docking_fall') or (trial.get('max_tilt_deg') or 0.)>FALL_TILT_DEG)
    if trial.get("cargo_loss") or (trial.get("max_tilt_deg") or 0.) > FALL_TILT_DEG:return True
    return bool(trial.get("fall")) and not (trial.get("touchdown_speed") or 0.) > TOUCHDOWN_SPEED


def rollback_floor(rollback):
    """Stage count of the checkpoint a rollback restarted from; the older runs' policies above it, up to the actual count, were discarded.

    2026-10-29 (7th-stage 4000 review): restored_policy_count also subtracts an earlier rollback's lost updates, so the correct from the
    latest policy at 3947 (after the 3601 rollback to model_2200) recorded (1978, 3947) and dropped 3601..3946 of its own lineage."""
    count = rollback.get("checkpoint_stage_updates")
    if isinstance(count, int):return count
    m = re.search(r"_(\d+)\.pt$", str(rollback.get("checkpoint") or ""))
    return int(m[1]) if m else rollback["restored_policy_count"]


def lineage_windows(execution, upto, tail=TRAIN_TAIL_UPDATES):
    """Training windows of the frozen policy's own lineage that overlap (upto-tail, upto], newest first, as (path, share, superseded).

    A window episodes-A-B holds the episodes of the rollouts that policies A..B-1 ran. `share` is the old row-count approximation of
    the part inside the tail, used only for rows without a policy count. `superseded` is the lowest start count of a newer execution in
    the lineage: rows of policies at or above it were discarded by a restart from an earlier checkpoint (None: nothing newer).
    2026-10-14 (3rd-stage 3600 review): a `correct --checkpoint` rollback keeps the completed count, so the discarded policies sit below the
    newer start. A manifest's `rollback` (restored_policy_count R, actual_count A) discards the older runs' rows of policies R < c < A;
    `superseded` is then {'below': start, 'discarded': [(R, A), ...]}."""
    from loadshift_q.run_paths import resolve_path
    found, run, seen, level, superseded, discarded = [], Path(resolve_path(execution)), set(), None, None, []
    while run and run.is_dir() and run not in seen:
        seen.add(run)
        manifest = run/"manifest.json"
        # A run whose startup failed has no manifest; its run-link.json still names the source (2026-10-29: 108 -> 107 -> 106 broke here).
        link = run/"run-link.json"
        meta = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else (json.loads(link.read_text(encoding="utf-8")) if link.is_file() else {})
        # Counts are stage-local: an earlier stage's windows reuse the same numbers, so the lineage stops at the stage entry.
        if level is None:level = meta.get("level")
        elif meta.get("level") is not None and meta.get("level") != level:break
        for w in (run/"training-windows").glob("episodes-*-*.json"):
            start, end = (int(v) for v in w.stem.split("-")[1:3])
            if end <= upto and end > upto-tail and end > start:
                found.append((w, (end-max(start, upto-tail))/(end-start), {'below': superseded, 'discarded': list(discarded)} if discarded else superseded))
        start = meta.get("start_completed")
        if isinstance(start, int):superseded = start if superseded is None else min(superseded, start)
        rollback = meta.get("rollback")
        if isinstance(rollback, dict) and isinstance(rollback.get("restored_policy_count"), int) and isinstance(rollback.get("actual_count"), int):
            discarded.append((rollback_floor(rollback), rollback["actual_count"]))
        source = meta.get("source_run")
        run = Path(resolve_path(source)) if source else None
    return found


def tail_rows(rows, share, superseded, upto, tail=TRAIN_TAIL_UPDATES):
    """The rows of policies upto-tail..upto-1 (2026-10-11 P0-B), and whether they were selected exactly.

    A window without policy counts (written before P0-B) falls back to the last `share` of its rows: records are in time order, but
    the number of episodes per update varies with performance, so that cut is only an approximation."""
    below, discarded = (superseded.get('below'), superseded.get('discarded', ())) if isinstance(superseded, dict) else (superseded, ())
    if rows and all(r[8] is not None for r in rows):
        return [r for r in rows if upto-tail <= r[8] < upto and (below is None or r[8] < below) and not any(lo < r[8] < hi for lo, hi in discarded)], True
    return rows[int(len(rows)*(1-share)):], False


def training_rates(execution, upto, stage, contracts, terrains=None, layouts=None):
    """Full-mission rates per stage; `terrains` and `layouts` (None: any) limit the rows to those terrain contracts and observation layouts.
    `approximate_rows` counts full missions selected by the old row-share cut instead of their policy count."""
    rates = {}
    for path, share, superseded in lineage_windows(execution, upto):
        rows, exact = tail_rows(_window_rows(path), share, superseded, upto)
        for row in rows:
            s, full, arrived, safety, contract, terrain, layout, alpha, _ = row
            if full and not exact:rates["approximate_rows"] = rates.get("approximate_rows", 0)+1
            if not full:continue
            if alpha > 0.:
                rates["excluded_scaffold"] = rates.get("excluded_scaffold", 0)+1; continue
            if contract not in contracts:
                rates.setdefault("excluded_contracts", {}).setdefault(contract, 0); rates["excluded_contracts"][contract] += 1; continue
            if terrains is not None and terrain not in terrains:
                rates.setdefault("excluded_terrains", {}).setdefault(terrain, 0); rates["excluded_terrains"][terrain] += 1; continue
            if layouts is not None and layout not in layouts:
                rates.setdefault("excluded_layouts", {}).setdefault(layout, 0); rates["excluded_layouts"][layout] += 1; continue
            r = rates.setdefault(s, {"episodes": 0, "success": 0, "safety": 0})
            r["episodes"] += 1; r["success"] += arrived; r["safety"] += safety
    for key, r in rates.items():
        if key in ("excluded_contracts", "excluded_terrains", "excluded_layouts", "excluded_scaffold", "approximate_rows"):continue
        r["success_rate"] = r["success"]/r["episodes"]; r["safety_rate"] = r["safety"]/r["episodes"]
    return rates


def validation_rates(execution, completed, report=None):
    """Dock skill (2026-10-15): the full-mission rates of the boundary validation batch of checkpoint `completed`
    (validation-windows/validation-<N>.json; frozen approach policy plus this docking policy, deterministic, one mission per world). A world
    that had not finished counts as an episode without success. None when the file does not exist (training rows are used)."""
    from loadshift_q.run_paths import resolve_path
    path = Path(resolve_path(execution))/"validation-windows"/f"validation-{completed}.json"
    if report is not None:
        # A re-measurement of the same policy pair in a later runtime of this session (6200: counting fix). A docking checkpoint matches a file
        # whose frozen docking partner is that checkpoint; an approach checkpoint a file whose learner started from it. The newest one wins.
        sha = report.get("checkpoint_sha256"); matches = []
        for other in Path(resolve_path(execution)).parent.glob(f"*/validation-windows/validation-{completed}.json"):
            meta = json.loads(other.read_text(encoding="utf-8"))
            if sha and ((meta.get("learner_role") == "approach" and meta.get("partner_sha256") == sha) or meta.get("learner_checkpoint_sha256") == sha):
                matches.append((other.stat().st_mtime, other))
        if matches:path = max(matches)[1]
    if not path.is_file():return None
    data = json.loads(path.read_text(encoding="utf-8")); rates = {}
    for x in data["rows"]:
        stage = (x.get("terrain_parameters") or {}).get("stage", (x.get("level") or 0)+1)
        safety = bool(x.get("cargo_lost")) or body_tilt_deg(x) > FALL_TILT_DEG
        contact =bool(x.get("unsafe_body_contact"))  # ends the episode; not a fall (user 2026-10-20), never a success
        from loadshift_q.goal_reach import STAGE_GATE_DOCKING
        docked = bool(x.get("arrived")) and bool(x.get("docked")) and not safety and not contact
        success = docked if STAGE_GATE_DOCKING else (bool(x.get("arrived")) and not safety and not contact)
        r = rates.setdefault(stage, {"episodes": 0, "success": 0, "safety": 0, "docked": 0, "contact": 0}); r["episodes"] += 1; r["success"] += success; r["safety"] += safety; r["docked"] += docked; r["contact"] += contact and not safety
    missing = data["missing"] if "missing" in data else data.get("unfinished", 0)  # older files: every running world was left out
    if missing and rates:
        main = max(rates, key=lambda s: rates[s]["episodes"]); rates[main]["episodes"] += missing
    for r in rates.values():r["success_rate"] = r["success"]/r["episodes"]; r["safety_rate"] = r["safety"]/r["episodes"]; r["docked_rate"] = r["docked"]/r["episodes"]; r["contact_rate"] = r["contact"]/r["episodes"]
    rates["source"] = str(path)
    return rates


def accepted_contracts(criteria=None):
    """The current contract and earlier ones the registry declares equivalent for the same gating clauses."""
    from loadshift_q.docking import CRITERIA
    from loadshift_q.gate_calibration import gating_signature
    criteria = criteria or CRITERIA
    signature = gating_signature(criteria)
    return {criteria["contract"]}|{c for c, e in criteria.get("equivalent_contracts", {}).items() if e.get("gating_signature") == signature}


def accepted_terrains():
    from loadshift_q.mixed_terrain import CONTRACT
    return {CONTRACT}


def accepted_layouts(report):
    """The observation layout of the policy this sweep tested: its training rows are the only ones that count. A report names it
    (observation_layout, also for a legacy policy that the current code evaluated); an older one is known by its schema."""
    return {report.get("observation_layout") or layout_of(report.get("schema"))}


def evaluate(report, calibration, base, contracts=None, terrains=None, layouts=None):
    """Stage-gate result (RULE) for one frozen 200n full sweep. `calibration` is gate_calibration.calibrate's output."""
    stage = report["level"]+1; problems = []
    if report.get('schema')=='delivery701-goal-v1':
        from loadshift_q.goal_reach import CONTRACT as GOAL_CONTRACT
        # v6 rows only: v2 and v3 training stopped inside 0.12 m, v4 inside the 0.25 m circle but ended at the stop; v5 adds the settle phase
        # (the policy tidies its stance after the stop) inside that circle; v6 trains the stop inside 0.15 m and counts that stop (arrived) as it is,
        # which is stricter than the 0.25 m formal rule; a v1 arrival was a 0.3 m/s pass.
        from loadshift_q.goal_reach import TERRAIN as GOAL_TERRAIN
        contracts={GOAL_CONTRACT};terrains={GOAL_TERRAIN};layouts={report.get('observation_layout') or layout_of(report.get('schema'))}
    else:contracts = contracts or accepted_contracts(); terrains = terrains or accepted_terrains()
    layouts = layouts or accepted_layouts(report)
    freeze = json.loads((Path(base).parent/"freeze.json").read_text(encoding="utf-8"))
    training = validation_rates(freeze["run"], report["completed_updates"], report) or training_rates(freeze["run"], report["completed_updates"], stage, contracts, terrains, layouts)
    current = training.get(stage, {"episodes": 0})
    if current["episodes"] < TRAIN_MIN_EPISODES:
        excluded = {**training.get("excluded_contracts", {}), **training.get("excluded_terrains", {}), **training.get("excluded_layouts", {}),
                    **({"command scaffold (alpha > 0)": training["excluded_scaffold"]} if training.get("excluded_scaffold") else {})}
        problems.append(f"training: {current['episodes']} current-stage full missions under an accepted contract, terrain and observation layout < {TRAIN_MIN_EPISODES}"
                        +(f" (excluded: {excluded})" if excluded else ""))
    else:
        if current["success_rate"] < TRAIN_SUCCESS_MIN:problems.append(f"training success {current['success_rate']:.3f} < {TRAIN_SUCCESS_MIN}")
        if current["safety_rate"] > TRAIN_SAFETY_MAX:problems.append(f"training safety failures {current['safety_rate']:.3f} > {TRAIN_SAFETY_MAX}")
    for s, r in training.items():
        if isinstance(s, int) and s < stage and r["episodes"] >= EARLIER_STAGE_MIN_EPISODES and r["success_rate"] < EARLIER_STAGE_SUCCESS_MIN:
            problems.append(f"training stage {s} success {r['success_rate']:.3f} < {EARLIER_STAGE_SUCCESS_MIN}")
    trials = calibration["trials"]
    passed = [t["case"] == "agree_pass" or t.get("action") == "lenient_pass" for t in trials]
    if report.get('schema')=='delivery701-goal-v1':
        from loadshift_q import goal_reach as _task
        # user 2026-10-15: stop-based stage gate. A v12 mission whose calibrated verdict failed only for the belly hold passes on its stop.
        if not _task.STAGE_GATE_DOCKING:passed = [p or (r.get('docking_contract')=='goal-reach-v12' and _task.stop_success(r)) for p, r in zip(passed, report["trials"])]
    safety = [formal_safety_failure(r) for r in report["trials"]]
    if any(safety):problems.append(f"formal safety failures in trials {[i for i, s in enumerate(safety) if s]}")
    # Goal-reach: a fall or cargo loss in the scripted docking after an arrival is not the policy's transport result. It is reported here
    # for the operator, never dropped (2026-10-11 P0-A).
    post = [((t.get("docking_diagnostic") or {}).get("post_arrival") or {}) for t in report["trials"]]
    docking_safety = [i for i, p in enumerate(post) if p.get("fall") or p.get("cargo_loss")]
    # goal-reach-v5: the settle phase is the policy's own control after the stop. A fall or cargo loss in it is not part of the v4-style success rule
    # (the training rows count it as a safety failure), but it is reported here too, never dropped.
    settle = [((t.get("docking_diagnostic") or {}).get("settle") or {}) for t in report["trials"]]
    settle_safety = [i for i, p in enumerate(settle) if p.get("fall") or p.get("cargo_loss")]
    current_formal = sum(p for p, t in zip(passed, trials) if t["stage"] == stage)
    if current_formal < CURRENT_STAGE_FORMAL_MIN:problems.append(f"formal current stage {current_formal} < {CURRENT_STAGE_FORMAL_MIN} of 2")
    needed = math.ceil(FORMAL_POOLED_MIN*len(trials)-1e-9)
    if sum(passed) < needed:problems.append(f"formal {sum(passed)}/{len(trials)} < {needed}")
    return {"rule": RULE, "passed": not problems, "problems": problems, "training": training, "layouts": sorted(layouts),
        "docking_safety_events": docking_safety, "settle_safety_events": settle_safety,
        "formal": {"passed": sum(passed), "total": len(trials), "needed": needed, "current_stage_passed": current_formal},
        "thresholds": {"train_tail_updates": TRAIN_TAIL_UPDATES, "train_min_episodes": TRAIN_MIN_EPISODES, "train_success_min": TRAIN_SUCCESS_MIN,
            "train_safety_max": TRAIN_SAFETY_MAX, "earlier_stage_success_min": EARLIER_STAGE_SUCCESS_MIN,
            "formal_pooled_min": FORMAL_POOLED_MIN, "current_stage_formal_min": CURRENT_STAGE_FORMAL_MIN}}
