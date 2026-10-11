# Core worker result: continuous stage-local pipeline

Written 2026-10-01 on branch `codex/belly-docking-curriculum` by the core implementation worker (claude-sonnet-5-5). This file is also the coordination note for the workflow/gate files.

No Git operation, no commit/push, no worktree, no delegation, no GPU job, no production run state touched (the stage-1 human stop in `runs/delivery/.../continue-1500-.../state.json` is intact and is respected by the new code), `imgui.ini` untouched, heartbeat untouched. Files owned by other workers (`delivery.py`, `build_asset.py`, `docking.py`, `gui_learning.ps1`, docs, skills) were read, not edited. **Nothing here claims docking is solved**: these are pipeline edits, and no learning result was produced or evaluated.

Evidence levels used below: **CPU-tested** (pytest on fakes), **observed** (read-only look at root's native smoke output, not run by me), **UNVERIFIED** (no native run covers it).

## 1. Files

| File | Change |
|---|---|
| `scripts/delivery_workflow.py` | rewritten around a persistent `Trainer` loop, evidence generation, canonical recording, stage handoff (1088 lines) |
| `src/loadshift_q/training_gate.py` | dependency-free contract: schedule, scopes, counters/migration, control priority, evidence store (freeze/READY/verify/scan), retry queue, promotion/handoff, gates (418 lines) |
| `tests/test_training_gate.py` | old 500-boundary promotion assertions replaced by the 10000 full-sweep contract; new gate tests (19 tests) |
| `tests/test_continuous_pipeline.py` | the one allowed new file: real `Trainer` loop with only GPU-bound methods faked, real `evaluate()` with the mission stubbed, CLI flows, canonical frames (23 tests) |

`setup()` now calls the physics worker's `build_asset.ensure_box(source, target)` when it exists (rebuilds a stale generated asset, prints one line), with the old belly-pad check as fallback. Not exercised natively by me.

## 2. Behavior

### 2.1 Loop (CPU-tested, native smoke observed for the first boundaries)

- `train/continue/correct/resume` run one persistent process: PPO update, safe-state snapshot, counter +1, state/log, control poll, then boundary work. **Only** a human stop (control `stop`, GUI save-stop, closed window, Ctrl+C), an applied `repair`, an applied promotion, or an error ends it. 500 and 10000 never end it or close the GUI. Smoke (`--smoke-updates`) ends it too.
- Boundaries are stage-local: `Schedule(interval=500, sweep=10000)`. At every 500n: freeze `model_N.pt`, then evidence **current-stage** (2 missions of this stage). At every 10000n additionally **full-sweep** (stages 1..current twice, ordered, same frozen file). Then learning continues whatever the outcome. The pipeline writes no verdict (`visual-review.json` is `pending`) and never calls a gate, promotes or retunes.
- Evidence runs serially on the same GPU in the same process: the training world is suspended (`EpisodeEnv.suspend`), the 1-world evidence envs reuse the one shared GL window, the training world is rebuilt (`resume`, fresh episodes, fresh observations). Episode counter, teacher, camera, a pending GUI stop and the runner/optimizer/storage survive. A human stop during evidence propagates at once and skips the pointless rebuild.
- Evidence failures (any exception, including recorder or rename failures) are recorded in `evidence-failures.jsonl`, the attempt stays as `*.partial-N/FAILED.json`, and the job is rescheduled by update count: 10, 25, 50, 100, 250, then 500 updates (cap) after the nth consecutive failure. Learning never stops for them. A failed `resume` (training world cannot be rebuilt) is the one evidence-side failure that saves and ends the run as `awaiting_correction`.
- Startup: if the source checkpoint is a frozen `model_N.pt` (hash matches its `freeze.json`) whose scope evidence is missing (human stop or crash at a boundary), that evidence is generated first, in the checkpoint's own directory, never overwriting anything. Until learning starts the state is `starting` and carries the source checkpoint, so a crash there stays recoverable.
- Episode history is no longer per-step or unbounded: windows are written at boundaries and at the stop (`training-windows/episodes-<from>-<to>.json`, compact, NaN-safe), the in-memory list is trimmed to the last 10 episodes (still feeding `correction_needed`). Hashes of each window are in `freeze.json`.
- Final save: a boundary this run actually trained to is the frozen `model_N.pt` (never rewritten); otherwise `interrupt_N.pt`, written atomically. A run that fails before any update never forges a boundary file.

### 2.2 Evidence layout and readiness (CPU-tested; real files observed in root's smoke)

```
<run>/model_<N>.pt                 exact frozen checkpoint, atomic write, then read-only; never rewritten
<run>/model_<N>/freeze.json        sha256, size, stage-local count, scopes_due, lineage (seed/episode/mass/distance/source hash),
                                   profile/asset/code hashes, migration, stage_entry, training window, run path
<run>/model_<N>/current-stage/     evaluation.json, visual-review.json, trial-*/ (raw + labeled mp4, timeseries, frames, episodes.jsonl), READY.json
<run>/model_<N>/full-sweep/        same, only at multiples of the sweep interval
<run>/model_<N>/<scope>.partial-K/ attempt in progress (WRITING.json) or kept failure (FAILED.json / INTERRUPTED.json); never consumable
<run>/evidence-index.json          derived from disk after every freeze/evidence/stop (also summarized in active-run.json: evidence_index, latest_complete, evaluation)
<run>/evidence-failures.jsonl, training-windows/, state.json, manifest.json, lineage.json, control.json (+ control-rejected.jsonl)
```

- **Complete** = `READY.json` present (written last) whose hashed file manifest matches every file, and `freeze.json`/checkpoint agree with the report (`verify_frozen_evidence`). Directories are filled as `*.partial-K` and renamed into place (Windows rename retried for transient locks). Complete evidence is never overwritten (`FileExistsError`), partial directories are never deleted. `visual-review.json` and `gate.json` are outside the manifest because the reviewer rewrites them.
- Report paths are **relative** to the evidence directory, so a published copy verifies itself. The pt is found by recorded path, or by name and hash in the evidence dir, its parent or grandparent, so `artifacts/.../model_<N>/{model_<N>.pt, freeze.json, <scope>/}` verifies too (tested).
- `gate_scope` labels: `current-stage-evidence`, `full-sweep`, `baseline-gait`, `diagnostic` (not frozen/not a boundary), `smoke-diagnostic`.
- Seeds: `evidence_seeds(checkpoint sha, master seed, count, scope, index)`, distinct per mission, per scope and per checkpoint, deterministic so a retry reproduces the same missions, independent of the training episode counter. Each mission is its own env with its own random cargo placement; routes are the full 2 m (`evaluation=True` disables the training-only near-goal sampling).

### 2.3 Control, stop, repair, stage change (CPU-tested)

- `control.json` priority: `stop` > `repair` > `promote`. A lower request never replaces a higher one, so a standing human stop is never overwritten by `repair` or `promote`.
- `repair`: after the current update the run saves (`interrupt_N.pt`, or frozen `model_N.pt` at a trained boundary), status `awaiting_correction`. Errors (any `Exception`) restore the last completed update, save it, status `awaiting_correction`, traceback in `state.json`. Human stop: status `stopped`, `user_stopped: true`.
- **Promotion** (explicit, human-agent): `review --run <evidence>` writes `gate.json`. `passed` is `true` only for a reviewed, intact, 10000n **full-sweep** with complete 1280x720 recordings, docking verified in all missions, exact schedule, distinct seeds, non-smoke, frozen. For current-stage evidence `passed` is `null` and `promotion_eligible_scope` false; `promote` refuses it. `promote --run <evidence>` then: writes `promotion-request.json` into the certified run **and into the live descendant run** (found through `active-run.json` when it continues the certified run), unlocks the next level in `curriculum-state.json` (old state kept under `previous`; it records the tested snapshot, it is not a counter), and sets control `promote` on the live run. It prints `resume_run`.
- The live process accepts the request only if the stage matches, the certified checkpoint still has its hash, its count is not ahead of the run, and the live policy **descends** from the certified run (same run, or nested `continue` runs; a `correct` rollback or an unrecorded run in between breaks it). Otherwise it logs `control-rejected.jsonl` once per certificate and keeps learning. If valid it finishes the update, saves its newest checkpoint, writes `stage-handoff.json` (certified vs start, relation `same-as-certified` or `later-than-certified`, `updates_after_certified`, lineage, counter reset), status `awaiting_stage_change`, and the process ends.
- **Which policy starts the next stage:** the newest saved checkpoint of the promoted stage (`start`), never the older tested snapshot unless it is also the newest. The tested snapshot only certifies itself (`certified`). Both hashes plus the evaluation hash travel in `stage_entry` into the new stage's manifest, every checkpoint's `infos`, every `freeze.json` and `lineage.json`.
- `resume --run <resume_run>` starts stage L+1 in `<resume_run>/stage-<n>-<ms>/`: stage counter 0, same-stage `recovery_attempts` 0, lineage (master seed, next episode, cargo mass, distance) carried, optimizer state carried. It works with the live pipeline's `stage-handoff.json`, or, if the process died first, derives the same record from the run's latest saved checkpoint. It refuses: while the GPU lock is held, a human-stopped run without `--resume-user-stop`, a certified ancestor that was continued afterwards (names the descendant to resume), and `continue/correct` on a handed-off run (use `resume`).

### 2.4 Counters, lineage, migration (CPU-tested, plus a dress rehearsal on copies of the real stage-1 data)

- `completed_updates` everywhere is **stage-local**; new checkpoints carry `counter_scope: "stage"`, `stage`, `pipeline: "continuous-stage-v1"`. No cumulative counter exists. The counter resets only in `resume` after an explicit promotion.
- Legacy stage-1 checkpoints (no `counter_scope`, level 0) migrate as saved, recorded as `migration: {kind: "legacy-stage1", ...}`. Legacy later-stage counts may include earlier stages (old `resume` carried them), so they are refused unless `--legacy-stage-updates N` asserts the stage-local count (recorded as `legacy-asserted`, `0 <= N <= saved`). Nothing historical is rewritten.
- Rehearsal on copies of the production `model_1500.pt` + its user-stopped `state.json` (`train` stubbed): `continue` without `--resume-user-stop` is refused; with it: `start_completed 1500`, `recovery_attempts 4`, `episode_start 215955`, `seed 20260930`, mass 8, distance 2, migration `legacy-stage1`, child `continue-2000-<ns>`. Production files were not modified.

### 2.5 Recording (CPU-tested; native clip audit observed)

- Root cause of the failed production clip, from the old log: `Moviepy: ImageSequenceClip requires all images to be the same size`; the recorder keeps whatever size the GL framebuffer has per frame (Newton re-sizes it on window resize).
- Fix: same native GL capture path (`visualizer:newton`), but each frame goes through `canonical_frame`: exact 1280x720 RGB, other sizes letterboxed (never stretched), unusable frames counted. A frame the recorder cannot deliver is replaced by the previous frame (black at the start) **and counted**: `recording = {frames_captured, frames_resized, frames_missing, source_sizes, frames_expected, frames_in_video, video_size_ok, complete}`. `complete` is false for any substitution, a clip shorter than `min(steps, 1200)//2`, or a non-1280x720 file. READY records `recording_complete`; `promotion_gate` requires it for every mission. Clip, labeled clip and timeseries hashes are in each record.
- The window itself is never resized or touched.

### 2.6 CLI

| Mode | Notes |
|---|---|
| `train [--stage N] [--gui]` | fresh run; unchanged flags |
| `continue / correct --run R [--checkpoint C] [--resume-user-stop] [--legacy-stage-updates N]` | same stage, count/seed/episode/mass preserved; child folder `<mode>-<next boundary>-<ns>` |
| `repair / stop --run R` | sticky priority control, prints the effective action |
| `review --run E`, `promote --run E` | `E` is the evidence dir, or a `model_<N>` dir with exactly one evidence child |
| `verify --run X` (new, read-only) | evidence dir: prints `{complete, reason}`, exit 0/1; run dir: prints the scanned index with hashes verified |
| `resume --run R [--resume-user-stop]` | explicit stage change, see 2.3 |
| `evaluate --checkpoint P --run NEW [--scope auto/current-stage/full-sweep/both]` | standalone, writes `<NEW>/<scope>/`, refuses while the GPU lock is held; a pt without a matching `freeze.json` is only `diagnostic` |
| `baseline` | unchanged purpose, now through the same evidence writer |
| `--smoke-updates N [--smoke-boundary K]` | verification only: ends after N updates (`state.status = smoke_complete`, `interrupt_N.pt`); `--smoke-boundary` gives evidence every K updates and a sweep every 2K; always `smoke: true`, `gate_scope smoke-diagnostic`, never promotable. `--num-envs` override stays smoke-only |

Behavior change worth knowing: modes other than `train/evaluate/baseline` no longer create a missing `--run` folder (a mistyped `stop --run` used to create an empty run and write a stop file there). Console JSON line per update keeps its keys (`completed_updates, boundary, loss, collect_s, learn_s, transitions_per_s, vram_peak_mib`) plus `next_sweep`; evidence start/complete lines start with `{"evidence"`.

## 3. Checks run

```
vendor/IsaacLab/.venv/Scripts/python.exe -m pytest tests -q          -> 62 passed (baseline before edits: 29)
vendor/IsaacLab/.venv/Scripts/python.exe -m pytest tests/test_training_gate.py tests/test_continuous_pipeline.py -q -> 42 passed
python -m ruff check --no-cache --select F,E9 <my 4 files>           -> All checks passed
```

- Mutation checks on **throwaway copies** of the repo (never the real files): 21 deliberate bugs (boundary never drains, promotion never applied, pt not read-only, evidence errors raised, stop not sticky, no sweep scope, current-stage can promote, later-stage legacy count guessed, window duplicates, no-progress stop renamed to a boundary, missing-frame not substituted, window rewritten at same count, freeze not idempotent, descent ignores rollbacks, resume keeps the old counter, promotion not delivered to the live run, seeds shared across scopes, READY ignores content hash, recovery skips the count check, resume from a stale ancestor, continue on a promoted run) were all caught; five mutants survived the first passes (no-progress stop naming, same-count window rewrite, non-idempotent freeze, READY content hash, stale-ancestor resume), which led to tighter tests. A no-op control and the baseline pass.
- Disclosure: my first mutation run had no per-case timeout and the "promotion never applied" mutant made my fake loop spin until root killed it (`mutation-interruption.txt`). I then added a runaway guard to the fake (`log.updates < 80`), so that case fails in about 7 s; the later runs finished in seconds per case, and root has since patched the scratch harness with a 25 s per-case timeout. My scratch directories were removed.
- Old contracts preserved: the CLI routing test for `continue/correct` from update 320, recovery without retry limits, docking state tests and gate tests are unchanged and pass. Only the old 500-promotion assertions changed (now 10000, plus 500/9999/10001/10500 rejections and current-stage rejection).

## 4. Observed in root's native smoke (read-only, run `runs/probes/continuous-native-20261001`, 16 envs, GUI, `--smoke-updates 5 --smoke-boundary 2`)

I did not run this; I read its output after it finished (about 09:56) and ran my read-only `verify` mode on it. Production state and the production `active-run.json` pointer were not touched.

- Updates 1 to 5 completed. Boundary 2: `model_2.pt` frozen (read-only, 988223 bytes) with `freeze.json`, current-stage evidence generated, learning continued. Boundary 4: `model_4.pt` frozen, current-stage and then full-sweep evidence generated, learning continued to update 5, where the smoke limit ended the run: `state.status = smoke_complete`, `stop_reason = Smoke verification limit reached`, `interrupt_5.pt` (writable, not a boundary), `lineage.json`, `evidence_pending = []`. So the native suspend, evidence missions, rebuild, continue cycle ran at boundaries 2 and 4 (three evidence jobs, one of them the sweep) with the GUI at 16 envs, and update 5 ran on the rebuilt world. No Traceback or "Evidence failed" line.
- `verify` on the real files: `model_2/current-stage`, `model_4/current-stage` and `model_4/full-sweep` are all complete (READY manifest matches every file, freeze record and checkpoint agree); the run-level scan reports `latest_complete` 4 for both scopes; `model_2.pt` and `model_4.pt` are read-only.
- Real clip audit: boundary-2 missions `source_sizes {"1280x720": 521 / 508}`, `frames_resized 0`, `frames_missing 0`, `frames_expected == frames_in_video` (521 and 508, equal to 1043 and 1017 steps // 2), `video_size_ok`, `complete true`. The boundary-4 sweep missions are `complete true` with 250 and 579 frames. This confirms the expected-frame formula and the audit on the native path; no window resize happened in this run, so the letterbox branch was not exercised natively.
- Evidence took roughly 2 minutes per mission including encode, labeling and frame sampling (boundary 4, four missions, about 8 minutes by file timestamps; other GPU processes were running at the time).
- Training windows exist (`episodes-0-2`, `2-4`, `4-5`); they are empty lists because 16 worlds produced no finished episode in 5 short updates.
- All missions failed docking: an untrained policy after a few updates. That says nothing about the contract.

## 5. Edge cases handled

- Human stop exactly at a boundary: `model_N.pt` is frozen, evidence is skipped, state `stopped`; the next `continue --resume-user-stop` generates exactly the missing scopes.
- Stop/close window during evidence: `INTERRUPTED.json`, run saves `model_N.pt` (already frozen, not rewritten) and ends without rebuilding the world.
- Human stop outranks repair, promotion, smoke limit; repair outranks promotion.
- Promotion with a stale/wrong/foreign certificate (other stage, other run lineage, rollback in between, changed hash, count ahead): rejected once, learning continues. Promotion arriving while stopped is kept in `promotion-request.json` and can be resumed explicitly with `--resume-user-stop`.
- Promotion evidence from before a repair restart still reaches the live continuation and still starts the newer policy, not the older snapshot.
- Count/state consistency: the safe state is snapshotted before the counter advances; interrupt saves are atomic; `state.json`/`control.json` writes retry transient Windows sharing violations.
- Diverged rollouts: non-finite floats are stored as null in evidence JSON and windows (the report hash is computed after sanitizing), and `numerical_gate` fails closed instead of raising.
- `evaluate` standalone refuses to overwrite, uses its own fresh partial directory per attempt, and verifies the freeze record describes the exact file and count.

## 6. UNVERIFIED native behavior and limits

- 8192-world behavior: the smoke used 16 envs. Rebuild time of the 8192-world training env after each evidence set, VRAM release and re-allocation across many cycles (Warp pools, GL buffers), and evidence wall time at 10000n are unmeasured. At rough stages every rebuild is the existing whole-batch rebuild, a throughput ceiling that is **UNVERIFIED and unmeasured**, noted in `manifest.json`.
- Native paths nobody has run yet: evidence failure and retry on a real simulator, human stop or window close during evidence, `abort_startup`, startup evidence on a real continuation, the full-sweep at level > 0 (the smoke sweep was stage 1 only, so two missions), rough-stage evidence, and `resume` into a new stage on a real GPU. The 16-env smoke does not show the 8192-world rebuild cost.
- Real window resize or minimize during a GUI clip: the code resamples/letterboxes and flags, but I have not seen a resized capture. A minimized window (zero-size framebuffer) would produce substituted frames and an incomplete flag rather than a hidden failure.
- Directory rename on Windows under antivirus/indexer locks relies on 8 retries (about 6 s); a persistent lock makes that attempt fail, be recorded and retried later.
- Read-only attribute on frozen `.pt` files: Git/LFS/copy tools read fine, but anything that tries to overwrite or delete them needs the attribute cleared.
- `descends()` relies on `lineage.json` of finished intermediate runs; a run killed before writing it makes a later promotion from an ancestor unprovable, so it is rejected (conservative, fixable by re-reviewing at the next boundary or by `resume --run` after a stop).
- Evidence videos hold about 600 frames of 1280x720 in memory per clip (recorder behavior, unchanged).
- No kill, retune or restart of anything; no automation touched.

## 7. Integration notes for root and the doc/skill owners

1. The skill and heartbeat prompt (operations worker) describe `READY.json`, `freeze.json`, scopes, `evidence-index.json`, `state.json` fields, and `review/promote --run <evidence>`; those names match this code. Missing in their text: after `promote`, the live pipeline hands off by itself, so the next heartbeat should see `state.status == awaiting_stage_change` (not an error to `continue`), then run `resume --gui --run <resume_run>` (printed by `promote`, also in `promotion-request.json`'s folder), through the launcher's Detach mode. `continue/correct` refuse such a run.
2. New state/status vocabulary: `training`, `starting`, `stopped` (human), `awaiting_correction` (repair or error), `awaiting_stage_change`, `smoke_complete`; `state.json` also has `activity` (`evidence:<scope>@<N>` during evidence), `evidence_pending`, `next_boundary`, `next_sweep`, `stage_change`.
3. `verify --run <evidence dir>` is the cheap read-only completeness check for the heartbeat before it reads or publishes anything; `latest_complete` in `active-run.json`/`evidence-index.json` is advisory.
4. Publication: copy `model_<N>.pt` into `model_<N>/` together with `freeze.json`, `current-stage/`, `full-sweep/`; the copy then verifies itself. The operations docs use `artifacts/training/<run-name>/stage_<S>/model_<N>/`, which fits.
5. `training-episodes.json` (one 137 to 140 MB file per 500 updates before) no longer exists; use `training-windows/` (referenced from `freeze.json`).
6. For root's native smoke: `--smoke-updates 5 --smoke-boundary 2` exercises freeze, current-stage, sweep and a stop in a few minutes. Worth adding after it: a stop at a boundary, then `continue --resume-user-stop` from the frozen file (startup evidence), and a forced evidence failure (for example a read-only evidence directory) to see the retry path.
7. Stale text outside my ownership: the `docs/DELIVERY_WORKFLOW.md` banner and `docs/IMPLEMENTATION_STATUS.md` still describe the old 500-boundary exam.
