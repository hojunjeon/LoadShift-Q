# 학습 산출물 경로

한 run은 `runs/delivery/<session_id>/`다. **이 run 아래 단계별 500n 폴더에 pt·영상·시계열을 모은다.** 재시작해도 session_id는 바뀌지 않으며, 상태·진단·로그는 체크포인트와 분리한다.

## 사용자가 볼 게시 산출물

현재세션: **artifacts/training/20261001-143859/**

```text
20261001-143859/
  archive-migration.json
  stage_1/
    model_500/ ... model_6500/
    model_7000/
      model_7000.pt
      freeze.json
      publication.json
      full-sweep/
        evaluation.json / READY.json / visual-review.json / gate.json
        trial-0/ mission_0000.mp4 / mission-labeled.mp4 / timeseries.json
        trial-1/ mission_0000.mp4 / mission-labeled.mp4 / timeseries.json
  stage_2/ model_500/ ...
```

N은단계별완료PPO다. 각500마다전단계두순회이고현재단계영상도포함된다. 새실행은full-sweep하나만생성한다. 과거model500..6500의current-stage증거는그당시원본형식·SHA그대로같은세션에모은다. 파일별원본run/SHA/크기는publication.json,이전보관경로→새경로는archive-migration.json에있다. 과거증거를새500승급증거로재해석하지않는다.

## 원본과 실행 정보

```text
runs/delivery/
  active-run.json                  # run=실제 runtime, logical_run/session_id 별도
  controller-state.json           # 컨트롤러 상태·로그 경로
  path-redirects.json              # 이전 절대 경로 → 새 경로
  20261001-143859/                 # 하나의 logical run
    run.json                      # active_execution
    stage_1/
      model_500/ ... model_6500/
      model_7000/
        model_7000.pt
        freeze.json
        full-sweep/ READY.json / evaluation.json / trial-i/...
    stage_2/ model_500/ ...
    runtime/
      <execution-id>/
        state.json / manifest.json / artifact-paths.json / run-link.json
        viewer-status.json / gui-preview.png / interrupt_<N>.pt
      <next-execution-id>/ ...     # 형제 실행, 이전 실행 안에 넣지 않음
    diagnostics/                  # 0m·수동 진단, 정식 500 증거 아님
logs/
  learning/20261001-143859/<execution-id>/
  controllers/                    # prompt·stdout JSONL·stderr
```

- `active-run.json.run`은 호환용 실제 runtime 경로이고, `logical_run`과 `session_id`도 기록한다. logical run의 `run.json.active_execution`으로 같은 실행을 찾는다. CLI `--run`은 logical run 또는 runtime 실행을 받는다. 상태·manifest·artifact-paths·GUI 정보는 해당 runtime에 한 번만 저장한다.
- 경로 계산은 `src/loadshift_q/run_paths.py`의 `execution_path`, `run_root`, `boundary_root`, `checkpoint_file`을 사용한다. 실행 폴더 문자열에 `model_N`을 덧붙여 새 경로를 만들지 않는다.
- runtime의 `artifact-paths.json`은 생성·게시 위치의 기준이다. 500n pt는 해당 `stage_S/model_N/model_N.pt`에 저장한다. READY는 full-sweep 증거 완성 후 마지막에 작성한다.

## 이전 경로와 무결성

이동 전 경로는 `runs/delivery/path-redirects.json`의 `redirects: [{from, to}]`로 연결한다. 이전 기록의 절대 경로는 공유 `resolve_path`로 해석한다. 이동된 execution의 `run-link.json`에는 source_run/session_id/logical_run/stage_root를 남긴다. 옛 중첩 폴더에 새 파일을 만들지 않는다.

증거 파일과 freeze/READY/evaluation/계보 JSON은 원본 바이트·크기·SHA를 보존한다. 경로 문자열을 고쳐 무결성 해시를 깨뜨리지 않는다. publication.json은 원본 경로·크기·SHA·READY 해시·완료/pending 상태를, archive-migration.json은 이전 게시 경로를 기록한다. 원본 동결 pt를 먼저 pending으로 게시하고 READY 완료 영상은 나중에 추가 게시한다.

GUI 프레임·0m 진단·interrupt는 정식 500 미션을 대체하지 않는다. Trainlog는 실제 학습 변경, devlog는 구현, 실행·하트비트 상태는 runtime JSON에 남긴다.
