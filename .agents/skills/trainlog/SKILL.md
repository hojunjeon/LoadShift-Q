---
name: trainlog
description: "Record LoadShift-Q training starts, stops, 500-update exams, promotions and learning corrections as evidence-bounded STARR entries in docs/trainlog/yymmdd.md. Use when invoked or required by this project's AGENTS.md; keep implementation work in devlog too."
---

# Trainlog

Resolve the project root with `git rev-parse --show-toplevel`. Read its `AGENTS.md` and current training contract in `docs/BELLY_DOCKING_WORKFLOW.md`.

## Location and numbering

- Append to `<project-root>/docs/trainlog/yymmdd.md` using local completion time.
- Scan `# <number> ` headings across all `docs/trainlog/*.md`. Use maximum + 1, padded to at least three digits, starting at `001`. This sequence is independent of devlog.
- Never rewrite, renumber or delete older entries. Corrections are new entries referring to the earlier number. Do not duplicate an incident already recorded.

## Entry

Use the same STARR structure as devlog, one entry per related training incident:

```md
# NNN HH:mm 학습 작업 제목

- 상태: 완료 / 부분 완료 / 차단
- S(상황): 관찰한 학습 상태와 변경이 필요했던 이유.
- T(과제·책임): 사용자 결정과 Codex의 실행·평가·교정 책임.
- A(행동): 실제 시작·중단·심사·수정·승급·보완·롤백과 이전→이후 값.
- R1(결과): (observed/static/planned/UNVERIFIED/blocked) 조건별 결과와 아직 확인하지 않은 효과.
- R2(회고): 다음 경계에서 확인할 구체적 동작 또는 없음.
- 학습: run 경로, 사용자 단계, 작업 종류, 누적 완료 업데이트 시작→끝/다음 절대 500 경계, 실제 PPO LR·seed·화물 질량·거리·병렬 환경 수, 원본 정책/체크포인트와 SHA-256, 복구 횟수.
- 심사: 두 순회의 trial/seed별 성공·실패·보류와 낙상·이탈·거리·정지·굽힘·배 접촉·유지 지표. 미실행 항목은 UNVERIFIED.
- 영상: 전체 영상/시계열 경로·해시, 관찰한 trial/시각/동작, 연속 재생 또는 표본 프레임 검사 여부와 시점 한계.
- 수정: 설정·보상·관측·제어·물리·자산의 실제 변경 경로와 이전→이후 값, 근거, 적용 시점/코드 커밋. 없으면 없음.
- 근거: state/manifest/lineage/evaluation/visual-review/gate, 명령·PID·실제 로그, artifacts 경로와 publication.json. 게시 전후 상태를 구분한다.
```

Use only fields actually measured; mark unavailable values `UNVERIFIED`. Configured LR and observed adaptive LR differ. Startup success is not a completed block; scripted docking is not learned-policy success. Record failures and interrupted updates without fabricating a 500 boundary. Do not infer improvement from a code edit or average reward.

Record before launching each new block (planned count, actual configuration), then append observed startup/outcome/correction evidence when available. Reference the prior entry rather than rewriting it. Preserve cumulative counts, parent checkpoint and remediation lineage.

Commit/push the corresponding training entries and frozen boundary outputs following `AGENTS.md`. Record commit SHA in a later incident if needed; do not rewrite published logs to insert a self-referential SHA. No secrets, authentication logs or large raw console dumps.
