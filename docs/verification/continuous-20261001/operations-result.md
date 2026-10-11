# Operations worker result: launcher lifecycle, resource probe, contract docs

Written 2026-10-01 09:3x KST on branch `codex/belly-docking-curriculum`. No Git operation, no commit/push, no worktree. `automation.toml`, `configs/gui_learning.json`, `imgui.ini`, production run state, workflow/training_gate/delivery/build_asset/docking and every devlog/trainlog entry were not touched (devlog for this implementation is root's). No GPU job was started, no live Codex API turn was made, the heartbeat stays PAUSED.

## 1. Files

| File | Change |
|---|---|
| `scripts/gui_learning.ps1` | rewritten (501 lines): native launch, bounded turn end, `-Mode Detach`, `-Mode Check`, `controller-state.json` |
| `scripts/resource_probe.py` | new (532 lines): finite 8192 vs 12288 probe, report, advisory recommendation, `--plan`, `--self-test` |
| `AGENTS.md` | continuous pipeline contract, stage-local counters, 500/10000 scopes, heartbeat judges, publication rules |
| `docs/BELLY_DOCKING_WORKFLOW.md` | contract update, implemented 9 static stages vs deferred dynamic disasters, launcher lifecycle, evidence layout, heartbeat scopes, resource selection |
| `.agents/skills/loadshift-gui-learning/SKILL.md`, `agents/openai.yaml` | same contract for the controller, Detach usage, heartbeat steps, resource rules |
| `.agents/skills/trainlog/SKILL.md` | counter wording only (stage-local, 500/10000, heartbeat judges) |

Scratch evidence (gitignored) in `runs/maintenance/20261001-continuous/experiments/`: `fake-codex.ps1` + `old-launcher-repro.ps1` (old behaviour reproduction), `native-codex-smoke.ps1` and `real-codex-turn-smoke.ps1` (real codex.exe, help text only, no API), `detach-smoke.ps1` (venv python through Detach).

## 2. Launcher bug: what was found

Evidence level is marked per item.

- **observed** `controller-20261001-071005.jsonl`: `turn.completed` at 22:17:07Z (07:17 KST), the Codex rollout has `task_complete` at the same instant. The controller started the GPU job with `Start-Process python delivery_workflow.py continue --gui --run ... -RedirectStandardOutput/-RedirectStandardError -PassThru` from Codex's bundled pwsh 7 tool shell. `heartbeat-launch.json` says launcher PID 548, `active-run.json` says PID 22268: the venv `python.exe` redirector plus the real interpreter, a two-process chain. The job saved `model_1500.pt` at 08:07, evaluation ran to ~08:10, user stop 08:15. Root saw launcher/CLI processes 9220/26784 keep `controller.lock` until ~08:10.
- **observed** old launcher (Windows PowerShell 5.1): `$Instruction | & codex ... - 2> file | ForEach-Object {...}`. The lock is a `FileShare.None` stream released in `finally` after the pipeline ends, and the pipeline ends only at stdout-pipe EOF.
- **reproduced with fakes** (`old-launcher-repro.ps1`): a fake CLI prints `turn.completed` and exits at +0.2 s while a descendant created with `bInheritHandles=TRUE` sleeps 20 s. The old pipeline ended at **+20.4 s** and the lock was held that long. The descendant had inherited the launcher-to-CLI stdout pipe.
- **inferred, not observed** in the real chain: PowerShell 7 `Start-Process -Redirect*` and Rust `Command` both call `CreateProcess(bInheritHandles=TRUE)` with no handle list, so the Python job inherited the launcher pipe and the tool-call pipes. That also explains a lingering `codex.exe` (its pipe readers never reach EOF), but I did not observe handle ownership or why 26784 stayed alive.
- **observed** here: `IsProcessInJob` is true for Codex and its tool processes (a shared outer job). The Claude harness job denies `CREATE_BREAKAWAY_FROM_JOB`, so the detach helper fell back and reports `breakaway_from_job:false`. The Codex desktop job behaviour is **UNVERIFIED**.

## 3. What the launcher does now

- Codex starts through `CreateProcessW` with `PROC_THREAD_ATTRIBUTE_HANDLE_LIST`: stdin is a prompt file (`controller-<ts>.prompt.txt`), stdout/stderr are files (`controller-<ts>.jsonl`, `.jsonl.stderr`, now raw UTF-8), and only those three handles are inherited. No pipe exists, so no descendant can hold one. About 110 lines of C# P/Invoke compiled by `Add-Type` (structs and imports included), no service, no new dependency.
- Waiting uses the process handle, never pipe EOF. Events are tailed from the file and echoed unchanged (long and non-ASCII lines verified).
- At `turn.completed`/`turn.failed` the launcher gives the CLI `-TurnGraceSeconds` (default 30) to exit, then stops waiting, releases `controller.lock` and returns. A lingering CLI is **not killed** (I cannot verify without an API turn whether Codex ties descendants, i.e. learning, to the CLI through a job), its PID is recorded. Before the turn event nothing is reclaimed, however long a controller takes, and a second launcher prints `Another controller is active`. Only an interrupted launcher (Ctrl+C path) ends a controller that has not finished its turn, so no unfinished controller runs without its lock.
- Failure semantics kept: `turn.failed`, or a nonzero exit with no turn event, throws (lock still released). A nonzero exit after `turn.completed` is not a failure.
- `runs/delivery/controller-state.json` (+ `.prev`): launcher/CLI PID, exact command line (model/reasoning/tier evidence), file paths, `turn_event_at`, `exited_at`/`exit_code`, `lingering_after_turn`, `lock_released_at`, status `running|turn_event|exited|lingering_after_turn|failed`.
- `-Mode Detach -Program <exe> -ProgramArguments <string[]> -StdoutLog -StderrLog [-WorkingDirectory] [-StartupSeconds 10]`: starts a GPU job inheriting nothing from the caller, new process group, tries job breakaway, waits at most `StartupSeconds` for an immediate crash (exit 2, `stderr_tail`), prints JSON and returns. `pid` is the venv python redirector; the training PID stays in `active-run.json`. Call it in-process from the controller's pwsh (`& scripts/gui_learning.ps1 -Mode Detach ...`), which avoids nested quoting.
- The controller prompt now states: persistent pipeline, stage-local counters, 500/10000 evidence, heartbeat judges, complete evidence only, Detach for every GPU job, startup check then return, frozen profile, user-only stop, publication and Git rules.
- "Enforce startup verification then return" is enforced by the prompt plus Detach's bounded return. There is deliberately no wall-clock kill of a controller turn (that would reclaim an actively editing controller).

## 4. Checks run and results

| Check | Result |
|---|---|
| `powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Check` (Windows PowerShell 5.1, 3 runs) | 24/24 PASS each |
| same with Codex pwsh 7.6.5 (2 runs) | 24/24 PASS each |
| `-Mode DryRun` | prints model/reasoning/tier, arguments and the exact command line |
| real `codex.exe` through the native path with file stdio (`--version`, `exec --help`, no API) | exit 0, output captured |
| real `codex.exe exec --help` through `Invoke-ControllerTurn` (temp run root, `real-codex-turn-smoke.ps1`) | 112 lines echoed, exit 0, state `exited`, lock released, production dir untouched |
| `-Mode Detach` smoke with the venv python (print + sleep) | `status:running`, logs written, caller returned, child survived, stub + real interpreter seen |
| `python scripts/resource_probe.py --self-test` (venv python) | 17/17 PASS |
| `python scripts/resource_probe.py --plan` | preflight clean (gpu.lock free, no workflow process, GPU idle 0 MiB of 8188), prints both exact commands |

`-Mode Check` scenarios (fake controller and fake GPU stand-in, temp lock/run root, no project state):

1. S1 controller exits right after `turn.completed` while a descendant keeps inherited handles for 25 s: returns in **0.3 to 0.4 s** (old method: 20.4 s for a 20 s descendant), lock released, descendant alive, output complete.
2. S2 controller lingers 90 s after `turn.completed`: returns at 3.4 s with a 3 s grace, lock released, controller and descendant both still alive, recorded as `lingering_after_turn`.
3. S3 an active controller (8 s, no turn event yet) holds the lock; a second launcher is refused; the holder finishes normally.
4. S4 a 200 KB single line and non-ASCII UTF-8 survive the tail unchanged.
5. S5 `turn.failed` and exit 3 without a turn event throw and free the lock; `turn.completed` then exit 5 does not fail.
6. S6 an interrupted launcher ends a controller that never reached its turn event, and frees the lock.
7. S7 an ordinary start leaks an inheritable pipe end (control), `Start-Detached` does not (EOF at once), detached process alive.
8. S8 a detached start that dies at once is visible within the bounded wait with exit code and stderr.

Not checked: a real controller turn through the new path (no API use). The first real `-Mode Heartbeat` is the real test.

## 5. Resource probe

```powershell
. .\scripts\env.ps1
python scripts/resource_probe.py --plan         # preflight + exact commands, nothing launched
python scripts/resource_probe.py                # 8192 then 12288, 20 updates each, sequential; runs/probes/resource-<ts>/
python scripts/resource_probe.py --self-test    # fake children only
```

- Uses the existing `delivery_workflow.py train --gui --stage 1 --smoke-updates N --num-envs E`, so profile and code are identical for both (the override changes only `num_envs`). Profile and four code file hashes are recorded and the run aborts if they change. `configs/gui_learning.json` is never edited.
- Reports per probe: NVIDIA **total** VRAM peak (all processes, from `nvidia-smi`; per-process VRAM is `[N/A]` under WDDM here), delta over the pre-run baseline, Torch reserved peak from the training log, and `unattributed_delta_mib` (Warp + CUDA context + GL, not a Warp measurement); working-set RAM peak and minimum free RAM; GPU temperature, utilization, power; GUI window found, `WM_NULL` latency, Windows not-responding verdict, longest stall; completed updates, update seconds (median, p95, max), transitions/s with warmup skipped; clean/abort status; post-probe VRAM release.
- Safety: refuses if a delivery workflow process, a held `gpu.lock`/`controller.lock` or a live `active-run.json` pid exists; cooperative stop via the existing `control.json` when VRAM above 95 percent, GPU above 88 C, free RAM below 4 GiB or the timeout hits (kills only its own probe processes after a grace); restores `runs/delivery/active-run.json` byte for byte; never restarts production.
- Recommendation is advisory (`recommendation.advisory_only`): 12288 only if clean, total VRAM at most 85 percent of the GPU with at least 1024 MiB headroom, GPU peak at most 83 C, GUI not worse than 8192 and stalls under 4 s, and at least 5 percent more transitions/s; otherwise keep 8192. These defaults are my choice, not measured thresholds.
- Scope ceiling is written into `report.json` and `report.md`: flat stage 1 only, no rough claim, two env counts show no optimum.
- Context for root: 8192 flat stage 1 over updates 1001..1500 measured median 40,922 transitions/s with Torch reserved only 756 MiB, next to your ~4.45 GB total VRAM. A linear extrapolation puts 12288 near 6.4 to 6.9 GB on the 8188 MiB laptop GPU, which may fail the 85 percent rule; that is exactly what the probe decides (the extrapolation is a guess, not a measurement). **No GPU measurement has been run.**

## 6. Contract as documented

Persistent pipeline, no stop or wait at 500/10000; stage-local counters only; every 500: exact frozen pt + 2 fresh-seed full-2m current-stage missions (videos, timeseries, metrics); every 10000 also stages 1..current twice; pipeline never judges or promotes; the external 30 min heartbeat reviews the latest complete 500 evidence (maintain or repair) and only the latest complete 10000 evidence may promote; success criteria unchanged; failure/pending continues the stage; human stop persists until explicit resume; complete = `READY.json` hashed manifest verified, never touch still-writing recordings; publish every completed 500 (and 10000) set while learning runs, pt first as `pending` then videos, keep failures; Korean header/blank line/body, branch check before each Git change, unrelated files kept; Trainlog only for applied training changes; counters stage-local with same-stage count/seed/episode/mass/source hash preserved. Truthful status: 9 static terrain stages implemented; dynamic obstacles/disasters, high-difficulty perception, Proposed estimator and statistical certification deferred.

## 7. Heartbeat prompt for root to apply through the native automation API (keep `status = "PAUSED"`, `rrule` and target thread unchanged; do not edit `automation.toml` by hand)

Suggested name: `LoadShift-Q 500·10000 증거 판정·교정 재시작`

```text
C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q의 AGENTS.md, .agents/skills/loadshift-gui-learning/SKILL.md, docs/BELLY_DOCKING_WORKFLOW.md를 따르고 powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Heartbeat로 실질 작업을 전달한다. 실행기는 gpt-6.1-sol/high/service_tier=default를 사용한다. 이미 ControllerLauncher면 -Mode Start/Heartbeat를 다시 실행하지 않는다. 한 컨트롤러/한 GPU 작업만 사용하고 턴이 끝나지 않은 컨트롤러는 회수하거나 중복 실행하지 않는다. GPU 작업은 항상 런처의 -Mode Detach로 시작하고(파이프 상속 없음) 시작과 첫 업데이트/네이티브 frame을 제한 시간 안에 확인한 뒤 반환한다. 계속 지켜보거나 500/10000 경계까지 기다리지 않는다. 학습 파이프라인은 지속 실행되며 경계에서 끝나거나 하트비트를 기다리지 않는다. 완료 PPO 업데이트는 단계별(stage-local)로만 센다(전체 누적 카운터 없음). 파이프라인은 단계별 500의 배수마다 동결 pt와 현재 단계 새 시드 전체 2m 미션 2개의 완전한 영상/시계열/수치를, 10000의 배수마다 추가로 같은 pt의 단계 1..현재 두 번 평가 증거를 만들고 판정과 승급은 하지 않는다. 판정은 하트비트가 한다: 가장 최근 완료된 500 증거는 현재 단계의 유지 또는 교정에만, 가장 최근 완료된 10000 증거만 유지/교정/승급에 쓴다. READY.json의 파일 해시가 실제 파일과 일치하는 완전한 증거만 읽고 아직 쓰는 중인 영상/pt는 읽거나 복사하지 않는다. 더 새로운 경계가 쓰는 중이면 기다리지 말고 이전 완료본으로 판단한다. evidence-index.json과 active-run.json의 latest_complete를 참고하되 READY.json을 직접 확인한다. 승급은 10000 증거에서 단계 1..현재 두 순회 전 미션의 영상과 수치가 모두 통과할 때만 review 후 promote 한 번이며 승급 뒤 새 단계 카운터는 0이다. 실패/불확실/보류는 같은 단계에서 계속 학습한다. 성공 기준은 불변이다: 목표 원 안에서 발 3개 이상 지지로 .5초 정지, 다리 굽힘, 원 안의 실제 부드러운 배 패드 지면 접촉, 화물 보존 1초 안정 유지. 영상은 전체 시간대를 확인하고 표본검사와 연속 재생을 구분하며 수치나 대표 프레임만으로 성공을 만들지 않는다. 학습용 25% 목표 근거리 연습은 성공 증거가 아니다. configs/gui_learning.json은 고정이다: 8192 training environments, rollout32, epochs4, minibatches4, LR .0001 fixed, clip .1, entropy .001, CPU threads8, nconmax64/njmax256. 하트비트는 환경 수나 하이퍼파라미터를 바꾸지 않는다. 자원 측정(scripts/resource_probe.py)은 root가 하고 root가 선택하기 전에는 설정을 바꾸지 않는다. resource-probe-*는 교정/재시작 대상이 아니다. active-run.json의 최신 실제 학습 run만 따르고 consumed 요청이나 취소된 복구를 되살리지 않는다. 새 작업도 같은 단계의 실제 단계별 완료 수/seed/episode/질량/원본 해시 계보를 보존한다. 오직 사용자만 학습을 중단할 수 있다. 에이전트는 stop을 발행하지 않는다. 반복 낙상/정체/불확실/심사 실패/게시 오류/교정 횟수로 포기하거나 승인 대기하지 말고 문제 수정 후 같은 단계 GUI로 재시작한다. 코드/물리/자산 교체는 repair handoff로 저장한 뒤 GPU 종료 후에만 변경한다. 실제 user_stopped/GUI save-stop/사용자 stop/Ctrl+C는 명시적 재개 지시 전까지 존중한다. 정책이 퇴행하면 공식 보행 또는 검증된 정상 정책으로 correct하고, 도착 미학습이면 continue 또는 보상/제어 문제를 수정한다. 완료된 모든 500 경계(와 10000 경계)의 동결 pt와 성공/실패 증거의 mp4/시계열/수치/리뷰를 학습이 도는 중에도 artifacts/training/<run-name>/stage_<S>/model_<N>/에 원본 해시/크기/상대경로 publication.json과 함께 보관한다. pt가 완성됐으면 증거 pending을 명시해 먼저 게시하고 영상 완성 후 추가 게시하며 실패도 보존한다. 한글 헤더/빈줄/바디 커밋, 매 Git 변경 직전 현재 브랜치 확인, 관련 파일만 stage, 푸시 후 원격 SHA 일치를 확인한다. 게시 실패는 보존/재시도하고 학습 재시작도 수행한다. Trainlog는 실제 적용한 정책/설정/보상/관측/제어/물리/자산 수정(이전→이후/이유/적용 run과 단계별 count/검증)만 docs/trainlog에 기록하고 시작/진행/증거/심사/게시 항목은 만들지 않는다. 코드 구현 수정은 AGENTS.md의 devlog 규칙을 따른다. 중복 기록/게시, unrelated 변경, worktree, 다른 채팅 메시지, 추가 위임은 하지 않는다. 변경이나 조치가 없으면 조용히 대기하고 실제 교정/재시작/완료/복구 장애/필요한 사용자 결정만 알린다.
```

## 8. Root integration and smoke checklist

1. Re-read the names the docs rely on after the workflow worker finishes: `READY.json`, `freeze.json`, scopes `current-stage`/`full-sweep`, `evidence-index.json`, `state.json` fields, `review --run`/`promote --run <evidence dir>`. They match the in-progress code as of this writing.
2. Decide the artifact path: I documented `artifacts/training/<run-name>/stage_<S>/model_<N>/` because stage-local `N` repeats per stage and run names like `next-500` can repeat. Older published folders are untouched. Change AGENTS.md if you prefer another scheme.
3. `powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Check` (about 17 s) and `-Mode DryRun`.
4. After applying the heartbeat prompt and unpausing at the user's decision, the first real controller turn should show in `runs/delivery/controller-state.json`: `turn_event_at` and `lock_released_at` within about `grace` seconds of each other, `lingering_after_turn:false` when the controller used `-Mode Detach`. `lingering_after_turn:true` means it used something else; the lock is still released and nothing was killed.
5. Probes, sequentially and only with the pipeline stopped: `resource_probe.py --plan`, then the run, then read `report.md`/`report.json`. Select the env count yourself; edit `configs/gui_learning.json` only if the measurements justify it, then repair-handoff and restart the same stage because the profile hash changes.

## 9. Remaining limitations and UNVERIFIED

- Real Codex chain: handle ownership and the lingering `codex.exe` cause are inferred. The launcher fix is verified with fakes and with the real `codex.exe` binary only for launch and exit, not for a full turn.
- No kill after the turn: a controller that does not use Detach (Start-Process) can leave a lingering CLI until the learning job ends, up to about one per heartbeat. Harmless but visible in `controller-state.json` and the process list.
- Job breakaway for detached jobs depends on the surrounding job; in this harness it was denied (fallback used). Under the Codex desktop it is unknown. Whether a detached job survives the end of the heartbeat command is therefore unverified for the real automation (earlier manual runs started from tool calls did survive the call).
- Old launcher processes that still run keep the old lock behaviour; none were running.
- Probe: no real GPU result exists. Per-process VRAM is unavailable under WDDM, so Warp share is an unattributed remainder. GUI responsiveness measures message-pump health (`WM_NULL`, not-responding flag), not frame rate. Defaults for the safe-recommendation thresholds are unvalidated. Flat stage 1 only; a rough ceiling needs an unlocked rough stage.
- Docs outside my ownership still carry the old contract and should be updated by their owner: `README.md` line 28 (cumulative 500/1000/1500), `docs/IMPLEMENTATION_STATUS.md` lines 5 and 7 (two sweeps every 500, max 2 corrections), `docs/CURRICULUM_DESIGN.md` lines 3 and 112, and the banner of `docs/DELIVERY_WORKFLOW.md`. The workflow doc says historical results read as the old contract.
- Not done, possible follow-up: a cheap pre-check in `-Mode Heartbeat` that skips the controller turn (about 1.4M input tokens each, 30 min cadence) when the human stop persists, nothing new is complete and nothing is unpublished. It needs the workflow's evidence/state fields, so I left it out.
- The pipeline behaviours described in the contract (stage-local counters, evidence scheduling, no judging) are implemented by the workflow worker's code, not by this change; their execution evidence belongs in devlog after integration.
