# 학습 산출물 경로

현재 실행의 실제 루트는 `runs/delivery/active-run.json`의 `run`이다. 새 실행은 자기 루트에 `artifact-paths.json`을 남긴다. 오래된 폴더나 resource/GUI 진단 실행을 실제 학습으로 선택하지 않는다.

| 산출물 | 실제 실행 루트 기준 경로 |
|---|---|
| 단계별 500n 동결 정책 | `model_<N>.pt` |
| 동결 정책의 생성 기록 | `model_<N>/freeze.json` |
| 해당 단계 2회 전체 영상 | `model_<N>/current-stage/trial-0/mission_0000.mp4`, `trial-1/mission_0000.mp4` |
| 수치가 표시된 영상 | 같은 trial의 `mission-labeled.mp4` |
| 시계열·수치 | 같은 trial의 `timeseries.json`, scope의 `evaluation.json` |
| 완료 표지·해시 | scope의 `READY.json` — 없으면 아직 완성된 증거가 아니다 |
| 10000n 이전 단계 두 순회 | `model_<N>/full-sweep/trial-<i>/` — 단계 1..현재, 다시 1..현재 |
| 실제 GPU GUI | `viewer-status.json`, `gui-preview.png` — 학습PID·선택env 상태·native frame |
| 폐기된 CPU 재생 파일 | 기존 `gui/live-policy.pt`는 과거 기록이며 현재 실행·심사·복구에 사용하지 않는다 |
| 교정·중단 저장 | `interrupt_<N>.pt` — 경계 파일로 이름을 바꾸지 않는다 |
| Git 보관 | `artifacts/training/<run-name>/stage_<S>/model_<N>/` + `publication.json` |

원본은 실행 폴더에 보존한다. 동결 pt는 먼저 pending으로 게시할 수 있고, 영상·시계열은 READY와 원본 SHA-256을 확인한 뒤 추가 게시한다. `.partial-*` 실패 기록도 원본에 보존하며 성공으로 포장하지 않는다. 현재 실제 학습은 사용자 중단 상태이므로 이번 수정으로 새 정식 500n 산출물이 생긴 것은 아니다.

0m낮추기진단은 `<run>/diagnostic-warm-lowering/current-stage`와 `artifacts/training/<run-name>/stage_1/diagnostic-warm-lowering`다. 경계pt/정식2m/승급증거가아니다. 현재학습은active-run.json의correct-3000 실행이며 위의과거중단문구는현재상태가아니다.
