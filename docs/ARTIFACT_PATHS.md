# 학습 산출물 경로

규칙의 기준은 [AGENTS.md](../AGENTS.md)의 "산출물 경로 규칙"이다. 이 문서는 그 규칙을 현재 예시로 풀어 쓴다. 원본은 `runs/`(Git 제외)에, 게시본은 같은 상대 구조로 `artifacts/`(Git 추적)에 있다. 로그는 `logs/`(Git 제외)에 있다.

## 사용자가 볼 게시 산출물

```text
artifacts/training/
  20261001-143859/                 현재 세션
    archive-migration.json         게시 경로 이동 기록
    stage_1/
      model_500/ … model_6500/     과거 current-stage 증거(당시 원본 형식 그대로)
      model_7000/                  full-sweep 실패 심사, operator-review/, diagnostics/<id>/
      model_7500/                  full-sweep, 사용자 완화 기준 승급(gate_mode=user-lenient)
        model_7500.pt  freeze.json  publication.json
        full-sweep/  evaluation.json  READY.json  visual-review.json  gate.json
                     trial-0/  mission_0000.mp4  mission-labeled.mp4  timeseries.json
                     trial-1/  …
        operator-review/           심사에 쓴 표본 프레임과 frame-review-manifest.json
      manual-exam_772/             사용자 요청 수동 심사
        diagnostics/warm-lowering/ 같은 정책(interrupt_772.pt)의 0m 낮추기 진단
      manual-exam_852/
    stage_2/ model_500/ …          (2단계 첫 500부터)
  stage-1-fresh-20260930-230040/   끝난 세션: stage_1/model_500, model_1000, model_1500
  stage-1-20260930-2136/           끝난 세션: stage_1/interrupt_320
artifacts/verification/<주제>-<yyyymmdd>/   코드·학습 변경과 재시작의 검증 기록
```

- N은 단계별 완료 PPO 수다. 단계가 바뀌면 다시 세므로 `stage_S`로 구분한다.
- 500마다 full-sweep 하나(단계 1~현재 두 순회)가 생기고, 현재 단계 미션도 그 안에 들어 있다. 과거 model_500~6500의 current-stage 증거는 당시 형식과 SHA 그대로 보관하며, 새 승급 증거로 다시 해석하지 않는다.
- publication.json에는 파일별 원본 경로·크기·SHA, READY SHA, 완료/pending 상태가 있다. 원본 동결 pt를 먼저 pending으로 게시하고, READY 영상과 심사는 나중에 추가한다.
- 진단과 심사 프레임은 시험한 정책의 폴더(`model_N/` 또는 `manual-exam_N/`) 아래 `diagnostics/<id>/`, `operator-review/`에 둔다.

## 원본과 실행 정보

```text
runs/
  delivery/                         운영 전용
    active-run.json                 run=실제 runtime, logical_run·session_id 별도
    controller-state.json  curriculum-state.json  recovery-request.json  gpu.lock  controller.lock
    path-redirects.json             이전 절대 경로 → 새 경로({from,to})
    migrations/20261002-layout-unification.json   경로 이동 일지
    20261001-143859/                현재 세션 = 논리 run 하나
      run.json                      active_execution
      stage_1/model_<N>/            model_N.pt, freeze.json, full-sweep/
      stage_1/manual-exam_772/      (diagnostics/warm-lowering/ 포함)
      stage_1/model_7000/diagnostics/   heading-7000-baseline-*, lower-pair-*
      stage_2/model_<N>/
      runtime/<execution-id>/       state.json, manifest.json, artifact-paths.json, run-link.json,
                                    viewer-status.json, gui-preview.png, interrupt_<N>.pt
  archive/<session_id>/             끝난 세션: stage-1-fresh-20260930-230040, stage-1-20260930-2136, 20261001-141827, first-500
  experiments/<주제>/               스모크·벤치마크·프로브(probes/, resource-probes/)·초기 실험(delivery/, balance/ …)
logs/
  learning/20261001-143859/<execution-id|진단 id>/   PPO tfevents(파이프라인)
  learning/20261001-143859/launches/<yyyymmdd-hhmmss>-<라벨>/   Detach stdout/stderr
  controllers/                      컨트롤러 prompt·stdout JSONL·stderr
  operator/                         controller-support/, 20261001-143859/ (커밋 초안, 점검 스크립트와 결과)
  rsl_rl/                           rsl_rl 기본 학습기(scripts/train.py) 출력, checkpoint_workflow·initial_mission이 읽는다
  setup/                            설치 로그
  archive/                          gui-mode-check/, maintenance/ (지난 일회성 로그)
```

- `active-run.json.run`은 호환용 실제 runtime 경로다. 논리 run의 `run.json.active_execution`으로 같은 실행을 찾는다. CLI `--run`은 논리 run과 runtime 실행을 모두 받는다. 상태·manifest·artifact-paths·GUI 정보는 해당 runtime에 한 번만 저장한다.
- 경로 계산은 `src/loadshift_q/run_paths.py`의 `execution_path`, `run_root`, `boundary_root`, `checkpoint_file`을 쓴다. 실행 폴더 문자열에 `model_N`을 덧붙여 새 경로를 만들지 않는다.
- runtime의 `artifact-paths.json`이 생성·게시 위치의 기준이다. READY는 full-sweep 증거가 완성된 뒤 마지막에 쓴다.
- Detach 로그는 실행 id가 생기기 전에 열리므로 `launches/<시각>-<라벨>/`에 둔다. 실행 id 폴더는 파이프라인의 PPO 로그 전용이다.

## 이전 경로와 무결성

옛 경로는 `runs/delivery/path-redirects.json`의 `redirects: [{from, to}]`로 연결한다. 공유 `resolve_path`는 리다이렉트를 끝까지 따라가므로, 두 번 옮긴 경로도 옛 절대 경로에서 바로 찾는다. 이동된 execution의 `run-link.json`에는 source_run/session_id/logical_run/stage_root를 남긴다. 옛 경로에 새 파일을 만들지 않는다.

증거 파일과 freeze/READY/evaluation/계보 JSON은 원본 바이트·크기·SHA를 보존한다. 경로 문자열을 고쳐 무결성 해시를 깨뜨리지 않는다. 게시본 이동은 세션의 archive-migration.json에, runs·logs 이동은 path-redirects.json과 migrations/ 일지에 남긴다.

2026-10-02 정리(일지 `runs/delivery/migrations/20261002-layout-unification.json`):

- 게시: 실행 id 이름의 옛 폴더 4개를 세션 경로로 옮겼다(continue-500·correct-1000·continue-1500 → stage-1-fresh-20260930-230040/stage_1/, stage-1-20260930-2136/interrupt_320 → stage_1/). correct-1000의 재시작 확인 기록은 artifacts/verification/correct-1000-startup-20261001/로, 772 정책의 warm-lowering 진단은 manual-exam_772/diagnostics/로 옮겼다.
- 원본: runs/experiments/delivery에 섞여 있던 운영 세션 4개를 runs/archive/로 옮겼다. 실험 스크립트(balance_experiment, initial_mission, resource_probe, terrain_cargo_reference_check)의 기본 출력도 runs/experiments/ 아래로 바꿨다. runs/diagnostics/를 없애 probes와 resource-probes는 runs/experiments/로, controller-support는 logs/operator/로 옮겼다. 현재 세션의 수동 심사와 7000 진단은 stage_1/ 아래 정책 폴더로, 진단 폴더의 운영자 파일은 logs/operator/20261001-143859/로 옮겼다.
- 로그: 임의 이름의 재시작 로그 폴더를 launches/로, gui-mode-check·maintenance를 logs/archive/로 옮겼다. rsl_rl은 현역 학습기 출력이라 제자리에 두었다. 실행 중이던 continue-s2-u3 실행의 로그 폴더(continue-stage2-u3-20261002-2259)는 열린 파일 때문에 그 실행이 끝난 뒤 launches/20261002-2259-continue-stage2-u3/로 옮긴다.

GUI 프레임·0m 진단·interrupt는 정식 500 미션을 대체하지 않는다. Trainlog는 실제 학습 변경, devlog는 구현, 실행·하트비트 상태는 runtime JSON에 남긴다.
