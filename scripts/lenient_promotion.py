"""Promote one reviewed 500n full sweep under the user's 2026-10-02 leniency instruction (loadshift_q.lenient_gate).

The same promotion flow as `delivery_workflow.py promote`; only the gate differs. When the strict gate fails, the replay of every
recorded mission with widened magnitudes decides, and gate.json, the promotion request and the curriculum record name that mode.
--check prints the strict and lenient decisions and writes nothing. Like promote it never starts a GPU job: the live learner applies
the request at its next update (awaiting_stage_change), then `delivery_workflow.py resume --run <resume_run> --gui` starts the stage.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
import delivery_workflow as dw
from loadshift_q.lenient_gate import lenient_gate
from loadshift_q.run_paths import resolve_path
from loadshift_q.training_gate import (STAGE_COUNT, curriculum_with_pending, handoff_consumer, newest_same_stage_run, promotion_request,
    read_json, write_control, write_json)


def summary(gate):
    return {"passed": gate["passed"], "gate_mode": gate.get("gate_mode", "strict"), "strict_passed": gate.get("strict_passed", gate["passed"]),
        "problems": gate.get("problems", []), "trials": [{"trial": t["trial"], "stage": t["stage"], "passed": t["passed"], "problems": t["problems"],
            "strict_reasons": t.get("strict_replay", {}).get("reasons"), "lenient_reasons": t.get("lenient", {}).get("reasons"),
            "approach_time_s": t.get("lenient", {}).get("approach_time_s"), "approach_limit_s": t.get("lenient", {}).get("approach_limit_s")}
            for t in gate.get("trials", [])]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="the model_N/full-sweep evidence directory, or its model_N folder")
    p.add_argument("--check", action="store_true", help="print the decisions only; write nothing")
    args = p.parse_args()
    try:base = dw.find_evidence(resolve_path(args.run))
    except ValueError as exc:p.error(str(exc))
    report = json.loads((base/"evaluation.json").read_text(encoding="utf-8"))
    review = json.loads((base/"visual-review.json").read_text(encoding="utf-8"))
    strict = dw.review_gate(report, review, base)
    gate = strict if strict["passed"] is True else lenient_gate(report, review, base, strict)
    if args.check:
        print(json.dumps(summary(gate), ensure_ascii=False));return
    write_json(base/"gate.json", gate)
    if gate["passed"] is not True:
        print(json.dumps(summary(gate), ensure_ascii=False));raise SystemExit(1)
    # From here on exactly delivery_workflow.py promote.
    if report.get("manual_promotion_exam"):p.error("Manual exams are promoted only through delivery_workflow.py promote --manual-promotion-exam")
    if report["level"] >= STAGE_COUNT-1:p.error("Final implemented terrain stage; further tasks remain locked")
    curriculum = ROOT/"runs/delivery/curriculum-state.json"
    if report["level"] > dw.unlocked_level():p.error("Cannot skip a locked stage")
    freeze = read_json(base.parent/"freeze.json") or {}
    run = resolve_path(freeze.get("run", base.parent.parent))
    newest, continues = newest_same_stage_run(run)
    if not continues:p.error(f"The newest run of this stage ({newest}) is a rollback that does not continue the certified policy")
    promoted = handoff_consumer(newest, None) or handoff_consumer(run, None)
    if promoted is not None:p.error(f"This stage was already promoted into {promoted}")
    request = promotion_request(report, base, review);request["run"] = str(run)
    if gate.get("gate_mode") == "user-lenient":
        request["gate_mode"] = "user-lenient"
        request["leniency"] = {"tolerance": gate["tolerance"], "authorization": gate["authorization"], "strict_passed": gate["strict_passed"],
            "gate_sha256": dw.digest(base/"gate.json")}
    for target in dict.fromkeys((run, newest)):write_json(target/"promotion-request.json", request)
    write_json(curriculum, curriculum_with_pending(read_json(curriculum, {}), request, newest/"promotion-request.json"))
    control = write_control(newest, "promote", request=request)
    print(json.dumps({"passed": True, "gate_mode": gate.get("gate_mode", "strict"), "promotion_request": str(newest/"promotion-request.json"),
        "target_run": str(newest), "resume_run": str(newest), "live_process": dw.gpu_job_live(), "control_action": control["action"],
        "human_stop": control["action"] == "stop", "unlock": "pending: committed only when resume starts the next stage from a valid handoff"}))


if __name__ == "__main__":
    main()
