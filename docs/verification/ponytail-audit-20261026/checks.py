"""Read-only CPU reproductions for the 2026-10-26 audit; no simulator is started."""
import ast
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from loadshift_q import goal_reach as task, promotion_rule as rule

ROOT = Path(__file__).resolve().parents[3]


def main():
    results = {}
    source = ROOT / "src/loadshift_q/isaac/goal_reach.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    term = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "goal_relative_observed")
    # Identity orientation isolates the elevation input; this is not an Isaac/GPU test.
    scope = {"torch": torch, "observed_goal": lambda env: env.goal,
             "sample_heights": lambda grid, xy: grid.expand(len(xy)),
             "math_utils": NS(yaw_quat=lambda q: q, quat_apply_inverse=lambda q, v: v)}
    exec(compile(ast.Module(body=[term], type_ignores=[]), str(source), "exec"), scope)
    env = NS(goal=torch.tensor([[6., 0., 0.]]), goal_ground=torch.tensor([0.]),
             height_grid=torch.tensor([0.]),
             scene={"robot": NS(data=NS(root_link_pos_w=NS(torch=torch.tensor([[0., 0., .55]])),
                                       root_link_quat_w=NS(torch=torch.tensor([[0., 0., 0., 1.]]))))})
    before = scope["goal_relative_observed"](env)
    env.height_grid = torch.tensor([-.2])
    after = scope["goal_relative_observed"](env)
    assert torch.equal(before[:, :3], after[:, :3])
    assert torch.allclose(after[:, 3] - before[:, 3], torch.tensor([.1]))
    results["actor_goal_height_truth_dependency"] = {"before": before.tolist(), "after": after.tolist()}

    with tempfile.TemporaryDirectory(prefix="loadshift-audit-") as tmp:
        root = Path(tmp)
        run = root / "run"
        (run / "validation-windows").mkdir(parents=True)
        base = root / "model_2000/full-sweep"
        base.mkdir(parents=True)
        (base.parent / "freeze.json").write_text(json.dumps({"run": str(run)}), encoding="utf-8")
        row = dict(level=6, arrived=True, docked=False, cargo_lost=False,
                   unsafe_body_contact=False, roll_deg=0., pitch_deg=0.,
                   terrain_contract="mixed-natural-obstacles-v5", observation_layout="goal-reach-706-v3",
                   docking_contract="goal-reach-v12", alpha=1.)
        data = dict(learner_role="approach", learner_checkpoint_sha256="audit-only", missing=0, rows=[row] * 1200)
        validation = run / "validation-windows/validation-2000.json"
        validation.write_text(json.dumps(data), encoding="utf-8")
        trial = dict(docking_contract="goal-reach-v12", arrived=True, arrival_time_s=6., time_limit_s=30.,
                     speed_verified=True, fall=False, cargo_loss=False, max_tilt_deg=3.)
        report = dict(schema=task.SCHEMA, observation_layout=task.LAYOUT, terrain_contract=task.TERRAIN,
                      level=6, completed_updates=2000, checkpoint_sha256="audit-only", trials=[trial] * 14)
        calibration = {"trials": [dict(case="agree_pass", action="none", stage=s) for s in list(range(1, 8)) * 2]}
        with patch.object(task, "STAGE_GATE_DOCKING", False):
            result = rule.evaluate(report, calibration, base)
            assert result["passed"] and result["training"][7]["success"] == 1200
            results["validation_wrong_layout_terrain_scaffold_accepted"] = {
                "passed": result["passed"], "count": result["training"][7]["episodes"],
                "row_layout": row["observation_layout"], "report_layout": task.LAYOUT, "row_alpha": row["alpha"]}
            row.update(level=8, terrain_contract=task.TERRAIN, observation_layout=task.LAYOUT, alpha=0.)
            validation.write_text(json.dumps(data), encoding="utf-8")
            report.update(level=8, trials=[trial] * 18)
            calibration["trials"] = [dict(case="agree_pass", action="none", stage=s) for s in list(range(1, 10)) * 2]
            result = rule.evaluate(report, calibration, base)
            assert result["passed"] and result["training"][9]["docked_rate"] == 0.
            results["stage9_transport_gate_accepts_zero_docking"] = {"passed": True, "docked_rate": 0.}

    workflow = ast.parse((ROOT / "scripts/delivery_workflow.py").read_text(encoding="utf-8"))
    recorded = set()
    for node in workflow.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("CODE_FILES", "GOAL_CODE_FILES") for t in node.targets):
            recorded.update(ast.literal_eval(node.value))
    missing = [f"src/loadshift_q/{name}.py" for name in ("onboard_map", "crossings", "dock_skill")
               if f"src/loadshift_q/{name}.py" not in recorded]
    assert len(missing) == 3
    results["modules_missing_from_code_hashes"] = missing
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
