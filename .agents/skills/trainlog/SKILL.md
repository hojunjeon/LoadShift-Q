---
name: trainlog
description: "Record actual LoadShift-Q training modifications and their reasons, before/after values, application point and verification in docs/trainlog/yymmdd.md. Do not create entries for startup, stop, progress, exams or publication alone."
---

# Trainlog

Resolve the project root with `git rev-parse --show-toplevel`. Read its `AGENTS.md` and current training contract in `docs/BELLY_DOCKING_WORKFLOW.md`.

Record only an **applied training change**: policy/model rollback, learning settings, reward, observations, control, physics or assets. Include what changed, why, when/where it was applied, and verification. Startup, stop, heartbeat/status, exam, promotion and publication alone do not trigger an entry; keep those in run logs/JSON. A planned correction belongs in the pending repair request until actually applied. Implementation work still uses devlog.

## Location and numbering

- Append to `<project-root>/docs/trainlog/yymmdd.md` using local completion time.
- Scan `# <number> ` headings across all `docs/trainlog/*.md`. Use maximum + 1, padded to at least three digits, starting at `001`. This sequence is independent of devlog.
- Never rewrite, renumber or delete older entries. Corrections are new entries referring to the earlier number. Do not duplicate an incident already recorded.

## Entry

Use the same STARR structure as devlog, one entry per related applied training modification:

```md
# NNN HH:mm 학습 수정 제목

- 상태: 완료 / 부분 완료 / 차단
- S(상황): 수정이 필요했던 학습 현상과 근거.
- T(과제·책임): 사용자 결정과 Codex의 수정·적용·검증 책임.
- A(행동): 실제 정책·설정·코드·물리 수정과 이전→이후 값, 적용 위치/시점.
- R1(결과): (observed/static/planned/UNVERIFIED/blocked) 조건별 결과와 아직 확인하지 않은 효과.
- R2(회고): 다음 경계에서 확인할 구체적 동작 또는 없음.
- 학습: run 경로, 사용자 단계, 작업 종류, 단계별(stage-local) 완료 업데이트 시작→끝/다음 500·10000 경계, 실제 PPO LR·seed·화물 질량·거리·병렬 환경 수, 원본 정책/체크포인트와 SHA-256, 복구 횟수.
- 심사: 500(현재 단계 미션)·10000(단계 1..현재 두 순회) 증거의 trial/seed별 성공·실패·보류와 낙상·이탈·거리·정지·굽힘·배 접촉·유지 지표. 파이프라인은 판정하지 않으며 판정은 하트비트의 visual-review/gate다. 미실행 항목은 UNVERIFIED.
- 영상: 전체 영상/시계열 경로·해시, 관찰한 trial/시각/동작, 연속 재생 또는 표본 프레임 검사 여부와 시점 한계.
- 수정: 정책·설정·보상·관측·제어·물리·자산의 실제 변경 경로와 이전→이후 값, 이유·근거, 적용 시점/코드 커밋. 실제 수정이 없으면 항목 자체를 만들지 않는다.
- 근거: state/manifest/lineage/evaluation/visual-review/gate, 명령·PID·실제 로그, artifacts 경로와 publication.json. 게시 전후 상태를 구분한다.
```

Use only fields actually measured; mark unavailable values `UNVERIFIED`. Configured LR and observed adaptive LR differ. Startup success is not a completed block; scripted docking is not learned-policy success. Record failures and interrupted updates without fabricating a 500 boundary. Do not infer improvement from a code edit or average reward.

Write after the actual change is applied; new verification evidence for that modification may be appended as a linked follow-up, never as an unrelated status entry. Preserve stage-local update counts (there is no overall cumulative counter), parent checkpoint and remediation lineage. Reference the original modification instead of rewriting it.

For a correction/restart, log the applied policy/settings/code changes. The restart alone is not a modification. Missing video or unchanged metrics remain run evidence; do not invent a training change to fill the log.

Commit/push the corresponding training entries and frozen boundary outputs following `AGENTS.md`. Record commit SHA in a later incident if needed; do not rewrite published logs to insert a self-referential SHA. No secrets, authentication logs or large raw console dumps.
