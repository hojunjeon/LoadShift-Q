# 500n READY 완료 이벤트 심사

2026-10-03 사용자가 주기 하트비트 대신 산출물 완료 때만 Codex 판단을 요청했다.

`Trainer.generate`가 정확한 동결 checkpoint의 전체 full-sweep을 생성하고 READY/manifest/files SHA 검증을 마친 뒤 `review_events.enqueue`를 호출한다. `runs/delivery/review-events/s<S>-u<N>-<READY SHA prefix>.json`가 영속 큐다. 작성중·smoke·0·500배수가 아닌 증거는 이벤트가 아니다. 같은 READY의 이벤트는 재작성하지 않는다.

단발 worker는 `gui_learning.ps1 -Mode Detach`의 숨긴 native process/파일 stdio로 실행한다. worker는 큐가 비면 종료하며 학습 상태를 주기적으로 읽지 않는다. 중복 worker는 review-dispatch.lock으로 직렬화한다. 기존 controller.lock을 사용하여 한 운영 컨트롤러만 실행한다. 요청 결과가 실패했을 때만 해당 이벤트를 보존하고30초 후 다시 전달한다.

컨트롤러는 gpt-6.1-sol/high/service_tier=default, 기존 운영 권한/지침을 사용한다. 전체 동결 증거를 직접 검토해 유지·수정·승급하고 필요한 실제 조치/게시/Trainlog를 완료한다. 완료 영수증의 event_id/ready_sha256/decision을 검증한 후 이벤트를 processed로 바꾼다. 별도 리뷰어/위임/저장 채팅을 만들지 않는다.

현재 데스크톱 채팅의 `codex exec resume <thread ID>`와 `resume --ephemeral` 모두 `thread already has an active writer`로 실제 거부됐다. 잠금을 우회하거나 앱을 종료하지 않는다. `codex exec --ephemeral`의 단일 운영 컨트롤러로 전환했고 실제 nonce 응답/turn.completed를 검증했다. 데스크톱 채팅 자체가 직접 깨어난다는 의미는 아니다. 이벤트와 판정 영수증·운영 기록이 다음 실행의 문맥이다.

운영 설정은 runs/delivery/review-dispatch.json의 enabled/thread_id/session_id다. thread_id는 요청의 출처이며 ephemeral 실행은 다른 실제 실행ID를 가진다. 활성화 전 READY도 queued로 보존한다. 과거30분 자동화는 앱 도구로 삭제했고 Heartbeat 모드는 거부한다. 새 사용자 stop은 자동 리뷰/복구보다 우선한다.

시작 검증은 transport-probe의 실제 응답까지다. 새 계약의 첫500 full-sweep 판정은 그 산출물이 생성되기 전까지 미검증이다. 프레임만 확인했거나 영상 전체를 재생하지 못했다면 maintain/pending_visual로 남기며 승급하지 않는다.

예외 복구도 주기 감시를 사용하지 않는다. 학습 프로세스가 terminal awaiting_correction 상태/정책을 남기고 종료할 때만 main.finally에서 recovery-handoff 이벤트를 만든다. 이 이벤트는500심사/승급이 아니며 저장된 학습을 교정·재개한다. 새 실행이 이미 처리한 과거 복구 이벤트는 superseded로 끝내고 사용자 stop은 이벤트를 만들지 않는다. 운영 활성화 전에 쌓인 이벤트는 활성화 후 동일 큐에서 처리한다.

2026-10-03 GUI 장애 교정: native 종료는 Python finally를 실행하지 않을 수 있다. GPU Detach는 별도 CPU ExitWatch를 연결한다. 이 작업은 OS 프로세스 핸들의 종료만 기다리고 학습 파일/모델을 주기적으로 확인하지 않는다. 종료 순간에만 exit code와 마지막 상태를 읽어 예상하지 않은 종료의 복구 이벤트를 만든다. 사용자 stop·새 실행·GPU lock 보유 시 개입하지 않는다. GUI 증거에는 실제 HWND/Windows 표시·최소화·PID/위치를 함께 기록한다.


## 사용자 중단 전 지속 오푸스카운터

2026-10-03 인간이 모든 이후500n 승급심사의 지속 오푸스카운터를 승인했다. review-dispatch.json의 review_mode와 counter_authorization으로 유지한다. Artifact는 매 호출 직전에 유효한 모드를 읽고, Codex의 독립 초기 판단→읽기 전용 Opus5.5/high 하나→의견 대조→최종 판단/실제 조치→추가 검토 게시를 요구한다. 정확 모델/effort/READY/결과SHA/종합판정이 일치한 영수증이 있어야 queued 이벤트가 완료된다. 단독 영수증/다른 정책의 결과는 거부되며 Opus 미완료는 pending_opus다. 인간의 중단까지 재개·교정·승급을 지나 유지하고, 인간 학습 stop은 프로세스 종료 이벤트로 해제한다. OS 핸들 종료 대기만 사용하며 상태 파일이나 모델을 주기적으로 감시하지 않는다.
