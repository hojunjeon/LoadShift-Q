# QH 기록·검증 절차

## 모델 라우팅 검증

서브에이전트가 끝나면, 그 transcript에서 실제 모델을 확인한다.

```bash
grep -o '"model":"[^"]*"' ~/.claude/projects/C--Users-SSAFY-Desktop-Self-PJT-13-LoadShift-Q/<세션ID>/subagents/agent-<id>.jsonl | sort | uniq -c
```

- `qh-numeric`, `qh-video`는 `claude-opus-5-5`, `qh-fixer`는 `claude-sonnet-5-5`여야 한다. 에이전트의 자기 보고나 정의 파일은 증거가 아니다.
- 결과(지시 모델과 실측 모델)를 `manager-decision.json`의 `qh.routing`에 남긴다.

## 결정 기록

모든 경로는 `runs/delivery/<run>/stage_<S>/model_<N>/` 기준이다.

1. `operator-review/manager-decision.json`과 `final-receipt.json`을 쓴다. 같은 내용을 이벤트의 `result_path`에도 쓴다.
   - 필수 필드: `event_id`, `ready_sha256`, `decision`(`maintain`/`correct`/`promote`), `reason`, `qh`(두 평가 파일 경로·요약·권고·라우팅), `stage_gate`, `disagreements`, `watch`, `falsification`.
2. 이벤트 파일을 `status: processed`로 바꾸고 `result_sha256`을 넣는다.
3. 게시한다: `scripts/training_tree.py publish <model_N 경로> --window <해당 학습 창들>`. 결과는 `training/<run>/stage<S>/u<NNNN>-v<trainlog>/`이다.
4. 커밋한다(AGENTS.md "기록·Git"). 신원은 `hojunjeon <hoj0902@naver.com>`, 헤더는 한글, `git -c pack.useSparse=false push`. 커밋 뒤 로컬과 원격 SHA를 대조하고 `gh api`로 귀속을 확인한다.

## 학습 정지·재개 (수정·승급 공통)

- repair 정지: 실행 중 runtime의 `control.json`에 `{"action":"repair"}`를 쓴다. `state.json`이 `awaiting_correction`이 되고 learner PID가 끝날 때까지 기다린 뒤 코드를 고친다.
- 재개: `scripts/gui_learning.ps1 -Mode Detach`로 `delivery_workflow.py continue --run runs/delivery/<run> --power-mode quiet`를 실행한다. 로그는 `logs/learning/<run>/launches/<시각>-<라벨>/`에 남긴다.
- 확인: 새 runtime의 `manifest.json` `source_checkpoint_sha256`이 저장 정책과 같다. 첫 완료 업데이트가 났고, stderr에 Traceback이 없다.
- repair 정지로 생긴 `recovery-*` 이벤트는 `intentional-repair-stop` 결과로 닫는다.
