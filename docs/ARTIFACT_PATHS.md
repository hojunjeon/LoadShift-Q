# 학습 산출물 경로

재시작을부모폴더안에넣지않는다. active-run.json의run이현재실행이고,각run/artifact-paths.json이생성·게시경로기준이다. manifest/lineage의source_run으로과거실행을찾고session_id는재시작/승급에도같다.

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

## 실행 중 원본

```text
runs/delivery/
  active-run.json
  continue-s1-u6791-<id>/
    state.json / manifest.json / artifact-paths.json / viewer-status.json
    gui-preview.png
    model_7000.pt
    model_7000/ freeze.json / full-sweep/...
    interrupt_<N>.pt
  stage-2-<id>/ ...
```

실행들은형제폴더다. 현재정책을정정할때그폴더안에또다른continue폴더를만들지않는다. 과거nestedruns는원본해시·계보기록이며새출력은그안에쓰지않는다. 원본동결pt/READY완료영상만게시,ptpending먼저/영상완료추가,원본보존·해시대조. GUIframe/0m진단/interrupt는정식500미션을대체하지않는다. Trainlog=실제학습변경,devlog=구현,하트비트결과=runJSON이다.
