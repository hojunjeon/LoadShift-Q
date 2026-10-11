---
name: opus-counter
description: "오푸스카운터. 인간이 승인한 LoadShift-Q 500n 심사에 Claude Opus 5.5의 읽기 전용 적대 검토를 추가하고 Codex가 종합한다. 이벤트에 고정한 high 또는 max를 사용하며 기본은 단독 운영이다."
---

# 오푸스카운터

`오푸스 카운터 실행`, `오푸스카운터 방식`, `$opus-counter`를 사람이 요청했을 때만 실행한다. 500n 도달·실패·정체만으로 자동 적용하지 않는다. 기본은 Codex 단독 운영이며 호출 하나는 지정한 완료500 증거 하나에 적용한다. 사용자가 이후500n에도 지속 적용을 명시하면 runs/delivery/review-dispatch.json의 review_mode=opus-counter와 counter_authorization(status=active)에 인간 요청·범위·중단 조건을 기록한다. 이 유효한 지속 호출 동안은 각500n READY가 별도 재승인 없이 Opus5.5/high 검토를 실행한다. 재시작/승급으로 해제하지 않으며 인간의 모드 중단·단독 전환·학습 중단 때만 종료한다. 기본 단독 모드는 활성 지속 호출이 없을 때 적용한다. 호출이 모델/증거 검증에 실패하면 Opus 의견을 지어내거나 다른 모델로 대체하지 않는다.

LoadShift-Q의 AGENTS.md와 loadshift-gui-learning 계약을 따른다. 완료500의 READY/freeze/pt/manifest/files SHA, 모든 이전단계 두 순회, 전체5~8m,25%0m연습 구분을 검증한다. 새 요청은 기존 완료리뷰를 덮어쓰지 않고 동일 정책 폴더의 `operator-review/opus-counter/<id>/`에 추가 검토로 남긴다. 새 경계를 기다리거나 학습을 중단하지 않는다.

1. Codex가 원본 지표/전체시계열을 읽고 자신의 초기 판단과 수정 가설을 먼저 기록한다. 이 의견은 첫 Opus 입력에 넣지 않는다.
2. [실행 스크립트](scripts/run_counter.py)에 `--project <repo> --evidence <완료 full-sweep>`를 전달한다. 기존 Claude Code 로그인으로 `claude-opus-5-5 --effort high`를 사용하는 **opus-counter 에이전트 하나**를 만든다. 읽기 도구만 허용한다. 추가위임/코드수정/GPU작업/다른채팅 메시지/승급 권한은 주지 않는다. 실제 modelUsage가 정확한 모델인지 확인한다. 다른 모델·API키·계정·결제 설정으로 우회하지 않는다.
3. Opus는 총괄의 결론에 동조하지 말고 누락·실패·반증·인과관계를 검토한다. 문제의 발생 원인, 취약 제어·관측·보상·지형 생성 결함을 적극 제거하는 작은 수정안을 제안한다. **실패 seed/영상 삭제, 험지 축소, 목표·성공 기준 완화, 불가능한 원본 변조는 실패 제거가 아니다.** 고정PPO/물리/49입력/8kg 및 검증된 굽힘을 보존한다. 실제 원인과 추론, 표본 프레임과 연속 재생을 구분하고 각 안에 근거 위치·적용 전후·검증·부작용을 붙인다.
4. Codex가 초기 판단과 Opus 의견을 비교해 채택/수정채택/기각 및 이유를 기록한다. 투표나 평균으로 판정하지 않는다. 유지/교정/승급의 최종 책임은 Codex다. 영상·수치·무결성 중 하나라도 미완료/실패이면 승급하지 않는다. 영상 부족은 보류 사유이지만 확인된 치명적·반복 수치 실패의 교정을 미루는 이유로 쓰지 않는다.
5. 교정이 필요하면 기존 repair 저장→GPU 해제→변경/관련검사→continue 또는 근거 있는 correct→첫 update/nativeframe 순서를 따른다. 정책/optimizer/카운터/seed/episode/계보를 보존한다. 실제 적용 후 Trainlog, 구현 후 devlog, 원본/게시 SHA와 관련 commit/push를 기록한다. Opus가 낸 제안과 실제 적용은 구분한다.

산출물: `codex-initial.json`, `evidence-packet.json`, `opus-review.json`, `execution.json`, `synthesis.json`(최종판정·의견대조·채택/기각·실제조치·검증/보류). 실행원문/프롬프트/일시작업은 `logs/operator/opus-counter/<id>/`에 둔다. 심사 프레임은 시험 정책의 counter 폴더 아래에 둔다. 인증 정보는 기록하지 않는다.


지속 모드의 실행 경로는 scripts/gui_learning.ps1 -Mode Artifact다. [모드/영수증 검증](scripts/review_mode.py)은 단독 결과·다른 모델·다른 READY의 Opus 결과를 거부한다. 영수증에는 review_mode, opus_execution_path, opus_review_path, synthesis_path가 필요하다. 검토 실패/누락은 pending_opus로 남기고 단독으로 우회하지 않는다. 인간의 학습 stop은 OS 프로세스 종료 이벤트에서 모드 종료를 기록한다. 하트비트/학습 감시 루프는 쓰지 않는다.

## 2026-10-04 인간의 max 및 하드웨어 최적화 승인

사용자가 RAM·VRAM·GPU 효율 조정과 학습 중 `claude -p` Opus5.5 max의 추가 활용을 승인했다. 새 READY 이벤트는 `required_counter_effort=max`를 고정하고, 실행기는 `--effort max`를 전달한다. 과거 생성된 이벤트와 이미 시작한 high 검토는 원래 조건을 유지한다. 모델은 정확히 `claude-opus-5-5`이며 하나의 읽기 전용 counter가 학습 전략 자문도 맡는다. 추가 에이전트나 주기적 실행은 만들지 않는다.

Opus는 joint design과 실제 적용 count/strategy, 완료 학습 진단, 전체거리 실패를 연결해 이전 교정의 효과를 검토한다. 수정안은 인과 가설·측정 가능한 예상·반증 조건·최소 평가 근거·부작용을 포함한다. Codex가 하나의 근거 있는 수정부터 적용한다. LLM이 임의 관절각을 교사 라벨로 만들거나 제안을 곧바로 학습에 주입하지 않는다. 하드웨어 설정은 같은 정책의 실제 처리량·NVIDIA 전체 VRAM·RAM과 맵 생성/영상 구간 비용으로 결정한다. 보상·LR·clip·entropy를 메모리를 채우기 위해 바꾸지 않는다.

max는 `stream-json`으로 실행하며 출력 한도64000을 둔다. 부분 출력/비공개 thinking은 의견이나 성공 영수증으로 사용하지 않는다. 최종 result의 정상 종료·정확한 modelUsage·JSON·READY SHA·결과 SHA와 이벤트 effort를 모두 검증한다. max 이벤트에 high 영수증을 넣을 수 없다. 원문 로그는 Git 제외 `logs/operator/`에만 둔다.

Latest human correction2026-10-05: numeric and visual assessments are independent, not fixed AND or automatic OR. If one passes and the other fails/pends, inspect the opposing measurement/criterion/interpretation and the passing assessment for missed task failures. Preserve raw verdicts; use evidence-bound two-sided adjudication (docs/GATE_ADJUDICATION.md) for the final outcome. Fix evaluator errors rather than training to satisfy an invalid proxy; fix the learner for actual task failure. A HUD cannot replace independent visual judgment. Actual evidence/identity/integrity and approved counter completion still apply. This supersedes older blanket both-pass and tool-receipt veto wording.


Latest direct human definition2026-10-05: body/belly inside the destination circle; at least3 individually contacting stationary feet may be outside. Use belly-near-ground-v4-body-stop-3d and docs/legacy/CONTRACT_BODY_STOP_20261005.md. This supersedes the v3 individual-foot circle requirement. Keep body7.5cm/3D motion/angular/tilt/before-fold/0.5s and near-ground1s hold. Individual foot-circle counts are diagnostics, not a stop prerequisite or reward. Preserve old failures and use both independent assessments/adjudication.9307 preserved-policy application/9308 startup are verified; success effect awaits fresh500.
