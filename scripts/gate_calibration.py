"""Every-500n criterion calibration (user rule, 2026-10-06). CPU only; never touches training, the GPU or promotion files.

  sheets    --evidence <stage_S/model_N/full-sweep>   frame sheets per trial for the visual verdict
  calibrate --evidence <stage_S/model_N/full-sweep>   compare operator-review/visual-trials.json with the numeric gate,
                                                      re-score the stage, check training health; writes calibration.json
  apply     --clause <name> --status gating|diagnostic --by <who> --evidence <calibration.json> [--video-trials ...]

The result is the manager's evidence, not an order: required_action (promote, criterion_change, recheck_video,
user_decision, train) and, when no criterion work is open, stage_gate (stage-gate-v2 promotion rule).
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from loadshift_q.docking import DOCKING_CONTRACT, load_criteria
from loadshift_q.gate_calibration import apply_change, calibrate, ground_clause, rejudge, training_health
from loadshift_q.training_gate import read_json, verify_frozen_evidence, write_json


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    return exe


def duration(video):
    probe = subprocess.run([ffmpeg(), "-i", str(video)], capture_output=True, text=True).stderr
    h, m, s = probe.split("Duration: ")[1].split(",")[0].split(":")
    return int(h)*3600+int(m)*60+float(s)


def sheets(evidence):
    """Whole clip (12 frames), the lowering start (8 frames) and the last 3.2 s (8 frames) of every trial."""
    evidence = Path(evidence); report = read_json(evidence/"evaluation.json")
    out = evidence.parent/"operator-review"/"visual-sheets"; out.mkdir(parents=True, exist_ok=True)
    made = []
    for i, t in enumerate(report["trials"]):
        video = evidence/t["video"]; length = duration(video)
        rows = read_json(evidence/t["timeseries"])
        lower = next((r["time_s"] for r in rows if r.get("dock_phase") in ("lower", "hold", "done")), None)
        plans = [("all", 0., length, 12, "4x3"), ("end", max(0., length-3.2), 3.2, 8, "4x2")]
        if lower is not None:plans.append(("lower", max(0., lower-.8), 3.2, 8, "4x2"))
        for name, start, span, count, tile in plans:
            target = out/f"trial-{i}-{name}.jpg"
            subprocess.run([ffmpeg(), "-v", "error", "-y", "-ss", f"{start:.2f}", "-i", str(video), "-vf",
                f"fps={count/span:.4f},scale=640:360,tile={tile}", "-frames:v", "1", str(target)], check=True)
            made.append(str(target.relative_to(evidence.parent)))
    template = evidence.parent/"operator-review"/"visual-trials.template.json"
    write_json(template, {"reviewer": "", "method": "frame sheets in visual-sheets/ (whole clip, lowering start, last 3.2 s)",
        "trials": [{"trial": i, "verdict": "pass|fail", "observation": "", "defect": "required when verdict is fail"}
                   for i in range(len(report["trials"]))]})
    print(json.dumps({"sheets": made, "fill_and_save_as": str(template.with_name("visual-trials.json"))}, ensure_ascii=False, indent=1))


def stage_logs(model_dir):
    """PPO log folders of this stage in logs/learning/<session_id>/."""
    stage = int(model_dir.parent.name.split("_")[1]); session = model_dir.parents[1]
    logs = ROOT/"logs"/"learning"/session.name
    return [d for d in logs.glob("*") if d.is_dir() and (f"-s{stage}-u" in d.name or d.name.startswith(f"stage-{stage}-"))]  # 03-continue-s1-u1312 and older continue-s1-u1312-<ns>


def contract_start(model_dir,contract=DOCKING_CONTRACT):
    """First stage-local update trained under the current criteria contract, from the runtime manifests."""
    stage = int(model_dir.parent.name.split("_")[1]); starts = []
    for manifest in (model_dir.parents[1]/"runtime").glob("*/manifest.json"):
        data = read_json(manifest)
        # A fresh train manifest stores start_completed None: it started at update 0 (goal-reach 1-500, 2026-10-11).
        if data.get("stage") == stage and data.get("docking_contract") == contract:starts.append(data.get("start_completed") or 0)
    return min(starts) if starts else None


def run_calibration(evidence):
    evidence = Path(evidence); model_dir = evidence.parent
    report = read_json(evidence/"evaluation.json")
    ok, reason = verify_frozen_evidence(evidence, report)
    if not ok:raise SystemExit(f"Evidence not verified: {reason}")
    visual = model_dir/"operator-review"/"visual-trials.json"
    if not visual.is_file():raise SystemExit(f"Write {visual} first (run sheets). A visual verdict per trial is required; pending is not allowed.")
    result = calibrate(report, read_json(visual), evidence)
    result["stage_rejudge"] = rejudge(model_dir.parent)
    result["promotion_candidates"] = [r["model"] for r in result["stage_rejudge"] if r["state"] == "promotion_candidate"]
    result["needs_visual"] = [r["model"] for r in result["stage_rejudge"] if r["state"] == "needs_visual"]
    start = contract_start(model_dir,report.get('docking_contract',DOCKING_CONTRACT))
    if start is not None:
        result["training_health"] = training_health(stage_logs(model_dir), start)
        health = result["training_health"]["action"]
        if health in ("revert_last_criterion_change", "check_gating_clauses_in_training") and result["required_action"] == "train":
            result["required_action"] = "criterion_change"; result["training_change_allowed"] = False
            result["health_reason"] = ("training success collapsed after the current criteria contract started" if health.startswith("revert")
                else "training success stayed near zero: check whether a gating clause blocks the motion before any reward change")
    else:
        result["training_health"] = {"action": "unknown", "why": "no runtime manifest names the current criteria contract yet"}
    if result["required_action"] in ("promote", "train"):
        from loadshift_q.promotion_rule import evaluate
        result["stage_gate"] = evaluate(report, result, evidence)
    write_json(model_dir/"operator-review"/"calibration.json", result)
    summary = {k: result[k] for k in ("required_action", "training_change_allowed", "lenient", "promotion_candidates", "needs_visual")}
    if "stage_gate" in result:summary["stage_gate"] = {k: result["stage_gate"][k] for k in ("passed", "problems", "formal")}
    summary["trials"] = [{k: r.get(k) for k in ("trial", "case", "action", "clauses", "candidates", "why")} for r in result["trials"]]
    summary["training_health"] = result["training_health"].get("action")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("sheets", "calibrate"):sub.add_parser(name).add_argument("--evidence", required=True)
    a = sub.add_parser("apply")
    a.add_argument("--clause", required=True); a.add_argument("--status", required=True, choices=("gating", "diagnostic"))
    a.add_argument("--by", required=True); a.add_argument("--evidence", required=True); a.add_argument("--video-trials", nargs="*")
    g = sub.add_parser("ground")
    g.add_argument("--clause", required=True); g.add_argument("--meaning", required=True); g.add_argument("--by", required=True)
    g.add_argument("--evidence", required=True); g.add_argument("--video-trials", nargs="+", required=True); g.add_argument("--contract", required=True)
    g.add_argument("--note", action="append", default=[])
    args = parser.parse_args()
    if args.command == "sheets":sheets(args.evidence)
    elif args.command == "calibrate":run_calibration(args.evidence)
    elif args.command == "ground":
        data = ground_clause(args.clause, args.meaning, args.by, args.evidence, args.video_trials, args.contract, args.note)
        print(json.dumps({"contract": data["contract"], "clause": data["stop_clauses"][args.clause]}, ensure_ascii=False, indent=1))
    else:
        data = apply_change(args.clause, args.status, args.by, args.evidence, args.video_trials)
        print(json.dumps({"contract": data["contract"], "gating": [n for n, c in data["stop_clauses"].items() if c["status"] == "gating"],
            "next": "restart training from the latest policy; the next calibrate re-scores the stage and checks training health"}, indent=1))
    load_criteria()


if __name__ == "__main__":
    main()
