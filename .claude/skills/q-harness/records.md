# Q-Harness 기록

## 실제 실행 모델

평가 하위 실행의 transcript 또는 제공자 응답 메타데이터에서 실제 모델을 확인한다. Claude Code에서는 세션 `subagents/agent-<id>.jsonl`의 assistant `model` 값이 근거다. 평가자의 자기 보고와 설정값은 실제 모델과 구분한다. 요청 모델과 실측 모델, 근거 위치를 `manager-decision.json`의 `qh.routing`에 적는다.

## 결정과 게시

1. 모델 폴더의 `operator-review/manager-decision.json`과 `final-receipt.json`에 `event_id`, `ready_sha256`, `decision`(`maintain`, `correct`, `promote`), 이유, 두 평가와 라우팅, gate, 불일치, 감시 항목, 반증 조건을 쓴다.
2. 해당 이벤트의 `result_path`에 영수증을 기록하고 해시를 확인한 뒤 이벤트에 처리 상태와 `result_sha256`을 남긴다. 같은 READY·계약의 기존 완료 결과를 사용한다.
3. `scripts/training_tree.py publish <model_N>`과 `docs/ARTIFACT_PATHS.md`에 따라 게시한다. 수정 적용 여부와 정식 행동 검증 결과를 나눠 기록하고 `AGENTS.md`의 Git 절차를 따른다.
4. 수정 때문에 발생한 복구 이벤트는 원래 repair와 연결하고, 재개가 성공했는지 확인한 뒤 닫는다. 현재 지정된 운영 세션과 이벤트 전송 상태를 확인한다. 전송이 꺼져 있으면 대기열에 기록된 상태를 보고한다.
