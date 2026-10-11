# Wrapper worker result: legacy entrypoint integration

Written 2026-10-01 on branch `codex/belly-docking-curriculum` (unchanged). Edited only `scripts/checkpoint_workflow.py`, `tests/test_checkpoint_workflow.py`, `docs/CHECKPOINT_WORKFLOW.md`, `docs/DESIGN.md`. No Git mutation, GPU, API call, automation, production state or delegation; no core file touched. devlog, final checks, commit and push are root's.

## Problem (before)

`checkpoint_workflow.py train` without `--legacy` refused `--num-envs` other than 1 and any non-default `--iterations`/`--save-interval` with "Delivery uses absolute 500 boundaries and one env ...", and `--dry-run` printed `"first_boundary":500,"num_envs":1`. The 1500/50 argparse defaults also made an explicit `--iterations 1500` indistinguishable from "not given", so it was silently accepted.

## Change: `scripts/checkpoint_workflow.py`

- `--task`, `--num-envs`, `--iterations`, `--save-interval` now default to `None`. The rail defaults (task, 1500 updates, save every 50, 8 or 32 envs) are applied inside `backend_args`, so `--legacy`, `replay`, `video` and `status` behave exactly as before.
- Without `--legacy`, `train` rejects any of those four (exit 2). The message says they are rail options, the pipeline has no iteration limit, `num_envs` comes from the frozen `configs/gui_learning.json`, and `model_<N>.pt` is frozen at stage-local 500/10000 updates. Nothing is read as a stop limit or as an env/profile override.
- Forwarded arguments are only `--gui`, `--seed`, `--checkpoint`. The wrapper never passes `--num-envs` or `--learning-rate`, so the frozen profile cannot be bypassed through it (the delivery CLI's smoke-only `--num-envs` override stays reachable only by calling `delivery_workflow.py` directly, as `resource_probe.py` does).
- A plan is printed before launch and by `--dry-run`: `entrypoint`, forwarded `argv`, `pipeline` (`continuous-stage-v1`), `num_envs` read from the profile (8192 now) with its source, `counter: stage-local`, `current_stage_evidence_every` 500, `full_sweep_every` 10000. The constants come from `loadshift_q.training_gate`, so nothing is duplicated. That import is lazy, and `src` is appended to `sys.path` if missing so a dry run also works outside the venv.
- Help texts updated (the old `--gui` "default 8 envs" and `--legacy` "500 boundaries" wording is gone; `--task`/`--num-envs` stay valid for `replay`/`video`).

## Change: docs (banners and pointers only, body text untouched)

- `docs/CHECKPOINT_WORKFLOW.md`: top banner now points to `BELLY_DOCKING_WORKFLOW.md` (persistent pipeline, forwarding, frozen profile, stage-local 500/10000, evidence only, 30 min heartbeat judges, rejected rail flags, `--seed` default, `--dry-run`, `--run`/`--stage` via `delivery_workflow.py`). It marks the body, its "현재" wording and the old 30 min heartbeat section as 2026-09-30 rail records, and relabels `DELIVERY_WORKFLOW.md` as the past contract.
- `docs/DESIGN.md`: banner now points to `BELLY_DOCKING_WORKFLOW.md`, keeps the 2026-09-30 curriculum target as an initial design, and marks section 6's 8→16→32 env plan as initial (env count comes from the frozen profile).

## Check (one focused CPU check)

`tests/test_checkpoint_workflow.py::test_default_train_forwards_continuous_delivery_and_keeps_historical_flags_legacy_only`: runs the real `main()` in-process with `delivery_workflow` replaced by a fake capped at one call (a wrong forward fails fast, no simulator can start). It asserts:

- `train --gui --seed 7` reaches delivery as `["delivery_workflow.py","train","--gui","--seed","7"]`.
- The printed plan has `num_envs` equal to the profile value and not 1, `stage-local`, 500/10000, and no `first_boundary`.
- `--dry-run` forwards nothing.
- `--iterations`, `--save-interval`, `--num-envs` (1 and the profile value) and `--task` each exit 2 without forwarding.
- `--legacy` keeps `--iterations 2 --save-interval 1 --num-envs 4`, and its defaults (1500, 50, rail task, 32 envs).

Result: `tests/test_checkpoint_workflow.py` 3 passed (new + the 2 existing, unchanged), 0.05 s, via `vendor/IsaacLab/.venv` python under `timeout 180`. I also ran the real CLI three times under `timeout 60`: `train --gui --dry-run` (plan above), `train --gui --iterations 10 --num-envs 1` (rejected, exit 2), `train --legacy --iterations 2 --dry-run` (unchanged rail argv). No mutation harness, no other test files. `git diff --check` clean; line endings preserved per file (`docs/DESIGN.md` CRLF, the rest LF).

## Observations for root and the core worker (nothing changed for these)

1. `delivery_workflow.py train --checkpoint X`, which this wrapper forwards unchanged as before, skips `recovery_metadata`: no user-stop check and no stage/count lineage check (the level comes from `--stage`, default 1). Only `continue`/`correct` enforce them (`delivery_workflow.py` lines 1054-1061). A guard in core, or steering users to `continue`/`correct`, would close it. I kept forwarding semantics as they were.
2. A relative `--checkpoint` is forwarded as typed; `delivery_workflow.setup()` does `os.chdir(ROOT)` before use, so it resolves against the repo root (same as the rail path), not the caller's cwd.
3. The wrapper now prints the plan JSON before delivery's own final JSON. The controller and `resource_probe.py` call `delivery_workflow.py` directly, so nothing known parses the wrapper's stdout.
4. `--run` and `--stage` are not exposed by the wrapper (unchanged); `README.md` already says to use `delivery_workflow.py` for them.
5. The devlog entry for this change is root's (files above).
