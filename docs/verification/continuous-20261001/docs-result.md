# Docs worker result: current-contract documentation integration

Written 2026-10-01 on branch `codex/belly-docking-curriculum` (unchanged). Edited only `README.md`, `docs/IMPLEMENTATION_STATUS.md`, `docs/CURRICULUM_DESIGN.md`, `docs/DELIVERY_WORKFLOW.md`. No Git mutation, GPU, API call, worktree, delegation, automation or active-run change. No tests were run. devlog, tests, commit and push are root's.

Read first: `AGENTS.md`, `docs/BELLY_DOCKING_WORKFLOW.md`, `.agents/skills/loadshift-gui-learning/SKILL.md`, `scripts/delivery_workflow.py`, `src/loadshift_q/training_gate.py` (state at about 09:48), `operations-result.md`, plus read-only `runs/delivery/curriculum-state.json` and the last run's `state.json`.

## Contract points applied everywhere they matter

Persistent pipeline (no end or wait at 500/10000); stage-local completed PPO count (no global counter, promotion restarts at 0); every 500: exact frozen `model_<N>.pt` + 2 fresh-seed full-2m current-stage missions; every 10000 also stages 1..current twice; pipeline produces evidence only, no verdict or promotion; external 30 min heartbeat: 500 evidence = maintain/repair, 10000 evidence = maintain/repair/promote; no correction limit; only the user stops; human stop currently active (last run `state.json`: `user_stopped=true`, recorded 2026-10-01 08:15, reason "stop all training, controllers and heartbeat").

## Contradictions found and resolved

| File | Stale statement | Resolution |
|---|---|---|
| `README.md` | "누적 500·1000·1500 경계", "현재 기본은 단일 환경", latest promotion = 1..current twice (read as every boundary) | Rewrote "운송 학습" to the contract above; added the human-stop and no-belly-success status; "로컬 전략" marked initial plan (fixed 8192 profile, probe is flat stage 1 only, no result, no rough maximum); design-doc links relabeled (BELLY = latest contract, DELIVERY = past, CURRICULUM = initial design) |
| `docs/IMPLEMENTATION_STATUS.md` | "두 순회를 500 경계에 연결", "최대 2회 교정", "절대 업데이트 경계 ... 단일 환경", "L0–L8 ... runtime 연결 미검증" | Replaced with the contract bullets; implemented 9 static stages vs deferred items; only stage 1 unlocked (`unlocked_level=0`); one-point resource note; implementation/check results deferred to devlog; 1/8/16/32 env item marked initial-plan scale |
| `docs/CURRICULUM_DESIGN.md` | Banner "매 500 업데이트마다 1→현재 두 순회 ... 승급"; "후보 생성 = 누적 500·1000·1500"; "runtime terrain difficulty 0–4"; arrival-stop success; "이 경로는 아직 구현·검증되지 않았다"; "headless / 8·16·32 env / 30분 감시는 읽기만" | Banner and status rewritten; flow diagram, gate heading, "후보 생성" row and success definition marked initial design or superseded; section 6 "현재" column relabeled design-time; vector-reset path corrected (implemented, rough throughput/stability UNVERIFIED); section 7 replaced with the fixed profile and current heartbeat roles |
| `docs/DELIVERY_WORKFLOW.md` | Banner said every 500 does the 1..current two-lap promotion | Whole doc retitled and bannered as the past contract; added a 10-row old-vs-current table (progress, counter, 500, 10000, verdict owner, correction/stop, success, env/terrain, evidence format, CLI); every section heading marked past contract; "현재/최신/새 경로" declared as 2026-09-30 wording; evidence section marked not belly-success evidence with a note that old "500회·12,000 transition" differs from the current 8192x32 update. Body claims, numbers and paths are untouched |

## Not claimed

- Learned belly-contact success: none. The last review logged in devlog (old contract 1000 boundary, two laps) is 0/2 fail (`docs/devlog/261001.md` 036); no judged 1500 evidence is logged (the run's state before the user stop was `awaiting_evaluation`). No promotion under the new contract.
- Rough-terrain resource maximum: none. Only the flat stage-1 8192 point (about 4.45 GB total VRAM, about 40.9k transitions/s) is cited as a single observation; the 8192 vs 12288 probe has no real result.
- Code verification of the new pipeline: docs say implementation and check results belong to the devlog new numbers.

## Checks

- `git diff --check` on the four files: clean (only the existing LF/CRLF notices). Line endings preserved per file (README and IMPLEMENTATION_STATUS CRLF, the other two LF, as before).
- No em dash in the four files.
- Contradiction grep limited to the four touched docs (누적, 최대 2회, 단일 환경, 매 500, 두 순회, 3×100, 100개×3, 95%, 자동 중단, headless, 8/16/32, 1000/1500, model_500, difficulty 0..4, 승급, 하트비트): every remaining hit sits in a labeled past-contract/initial-design section or states the current contract.
- Names cross-checked against current code: modes `train/evaluate/baseline/review/verify/stop/repair/resume/continue/correct/promote`, `continuous-stage-v1`, 500/10000, `current-stage`/`full-sweep`, `READY.json`, `freeze.json`, `correction_needed`, frozen learning-rate error.
- No test reads these docs (grep over `tests/`).

## Open items for root (outside my four files, not edited)

1. `docs/CHECKPOINT_WORKFLOW.md:3` still calls `DELIVERY_WORKFLOW.md` "현재 운송 학습의 기본 경로"; it should point to `BELLY_DOCKING_WORKFLOW.md`. `docs/DESIGN.md:5` names `CURRICULUM_DESIGN.md` as the learning target; consider the same pointer.
2. `scripts/checkpoint_workflow.py:101-111`: the `train` forward still errors with "Delivery uses absolute 500 boundaries and one env ..." for non-default `--iterations`/`--save-interval` or `--num-envs` other than 1, and `--dry-run` prints `"first_boundary":500,"num_envs":1`. Stale against the 8192 profile and stage-local counters. The README only says this entry forwards to `delivery_workflow.py train --gui` (true; it passes no `--stage`, so stage 1).
3. Code nuance the docs do not state: when a promotion is applied the running process ends with `awaiting_stage_change` and writes `stage-handoff.json`; `resume` starts the next stage at count 0. The docs say only that the new stage starts at 0 (same wording as the contract).
4. The human-stop lines in README, IMPLEMENTATION_STATUS and the DELIVERY table are dated 2026-10-01 and cite the run `state.json`. Update them when the user resumes.
5. Add the devlog entry (AGENTS.md rule) for this docs integration, naming the four files.
