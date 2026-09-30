---
name: loadshift-gui-learning
description: Start LoadShift-Q training in the native GUI and manage each absolute 500-update boundary with frozen checkpoint videos, metrics, two full difficulty sweeps, and bounded learning corrections.
---

# LoadShift-Q GUI learning

Use the user's LoadShift-Q checkout, currently `C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q`. Read its `AGENTS.md` and **`docs/BELLY_DOCKING_WORKFLOW.md`** for the current contract. `docs/DELIVERY_WORKFLOW.md` preserves older evidence, not current success/promotion rules. The tracked skill is `.agents/skills/loadshift-gui-learning`; `scripts/gui_learning.ps1 -Mode Install` installs the same skill in Codex's user skill directory.

## Controller model

Run substantive Start/Heartbeat work through `powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Start` or `-Mode Heartbeat`. That launcher uses **gpt-6.1-sol, high, service_tier=default**. A desktop heartbeat inherits its chat settings and cannot select these fields; it dispatches this launcher. If already running inside this launcher, execute the work below directly, never invoke the launcher recursively. Record CLI model/settings evidence, not merely prompt text.

The launcher already owns `controller.lock`; do not treat your own lock as another job. The native train entry also records `active-run.json`, so directly started GUI runs can be monitored. GPU locks remain independent.

## Start

- Check live Python delivery/training processes and the actual `runs/delivery/gpu.lock` acquisition before starting a GPU job. Keep one job and one controller per project. A stale lock file alone is not an active job.
- Use only `vendor/IsaacLab/.venv/Scripts/python.exe`. A reviewed official unloaded gait can initialize the new 49-input policy; old 48-input delivery checkpoints cannot resume the new belly-docking contract.
- If a current-schema run is active, show its path/update count and return. If it is waiting at a boundary, perform Heartbeat below. Otherwise start a fresh GUI run from the reviewed teacher at stage 1. An explicit requested run takes precedence. Preserve all prior runs, including failures.
- A stopped intermediate run is an exception: do not silently reset its cumulative count or undo a user stop. Report/diagnose it; an explicitly authorized rollback can use `correct` with the saved count. Start a fresh run only when no current run exists or the user explicitly requests a new run.
- Launch `scripts/delivery_workflow.py train --gui --run <fresh-run>` in a background Python process using `Start-Process -WindowStyle Hidden -PassThru`, redirect stdout/stderr to separate files in the run, and save the PID/path in `runs/delivery/active-run.json`. Hidden refers to the console; Newton's native GUI stays visible. Verify the process survives startup and state appears. Poll briefly for startup only; do not block for 500 updates. Surface startup errors.
- Configure or update the existing `loadshift-q` heartbeat with the automation tool, keeping its interval/notification preferences, and make its prompt dispatch `scripts/gui_learning.ps1 -Mode Heartbeat`. Do not create a duplicate automation or write its TOML manually. The heartbeat should notify only actionable changes, failures, completion or needed user input.

## Heartbeat: one bounded decision

Resolve the requested run, or `active-run.json` when no run was supplied. If neither exists, return without starting learning. An explicit diagnostic checkpoint (not a positive multiple of 500) can be inspected but cannot enter promotion/remedial learning. Ignore old-schema historical runs for automatic continuation.

1. While a GPU job is active, read state/logs and let it reach the next absolute boundary. Request `stop --run` for sustained bad behavior; never edit loaded code/assets. Native automatic failure/no-progress detection and GUI save-stop also remain active.
2. At **500, 1000, 1500… completed PPO updates**, evaluate the exact frozen pt if evaluation is missing. Use `evaluate --checkpoint <pt> --run <fresh-evaluation> --stage <current-stage>` with its saved mass/distance. Keep long evaluation jobs in the background too. Store the evaluation pointer in active-run.json. No random initialization or increment-by-500 restart.
3. The exam is **1→2→…→current→1→2→…→current**, a fresh evaluation seed/map/cargo state for every mission. All missions must pass. Stage 1 is internal level 0. The same policy is frozen throughout both sweeps; no learning between trials. Never use diagnostic/interrupted checkpoints to certify promotion.
4. Read each complete timeseries and inspect each video's full time span, including approach, stop, leg folding, first belly contact, final hold and failures. Use native local video/frame evidence. Additional extracted contact-adjacent frames are allowed. Explicitly distinguish sampled-frame inspection from continuous playback. If the view is insufficient, verdict **uncertain**. Metrics or an attractive successful clip cannot override a failure.
5. Success: purposeful walking into the yellow circle, supported stop for .5s, deliberate leg folding, gentle **actual belly-pad ground contact inside the circle**, and stable 1s hold with cargo retained. Failure includes belly crawling/flopping, off-circle/unsafe contact, impact, cargo loss, timeout. Read exact thresholds in docking.py. Do not relax them to force progress.
6. Write `visual-review.json` with exact checkpoint/evaluation hashes, reviewer, pass/fail/uncertain and per-trial/time evidence. Run `review` on the evaluation folder. The gate checks both sweeps, docking metrics and evidence integrity.
7. If passed, `promote` once (except the final implemented stage), then `resume --gui --run <evaluation-run>` to the next absolute boundary at the newly unlocked stage. If evaluation was produced in a separate folder, copy the original saved state.json there with its checkpoint/count; do not change its completed count. Track the new child run in active-run.json.
8. If failed, identify control/observation/physics/reward issues before correction. A model with unlearned docking may need continued learning rather than rollback: `continue --gui --run <evaluation-run>` retains the failed boundary's weights/optimizer and records a bounded remedial block at the same difficulty. Promotion stays blocked. Prefer this for a healthy gait that has not learned docking. Use `correct` only for degradation requiring rollback to a reviewed teacher or passed boundary; reduce LR within .0001–.0003. At most **two remedial blocks (continue or rollback) per failed lineage**; if still failing, stop and report evidence. All cumulative counts persist; no made-up 500 checkpoints. Repairs require a stopped GPU and affected checks. Do not change Git, message other chats, or delegate further.

The runtime has nine stages of static terrain, one robot/environment, and privileged simulator velocity. Higher static tiers increase route severity; a level landing patch makes belly docking feasible. Proposed sensor-history estimation, dynamic disasters and statistical final certification are outside this implemented controller. Do not unlock them or claim them from a short exam.
