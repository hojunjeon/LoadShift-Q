---
name: q-harness
description: Q-Harness(QH) — LoadShift-Q 200n 심사 오케스트레이션. 대기 장치가 READY를 알리거나 사용자가 QH·Q-Harness·심사를 말하면 사용한다. 지휘자는 기준을 정해 맡기고, 판정·결정만 책임진다.
---

# Q-Harness (QH)

지휘자(이 세션)는 학습의 결정권자다. 평가·수정은 서브에이전트가 한다. 지휘자는 기준을 정해 전달하고, 두 평가를 종합해 **유지 / 수정 / 승급**을 결정하고 책임진다. 지휘자는 영상·수치를 직접 판정하지 않는다.

```
READY(200n) ─▶ 1 확인 ─▶ 2 기준서 ─▶ 3 ┬ qh-numeric (Opus, high) ┐ 병렬
                                        └ qh-video   (Opus, high) ┘
                     ─▶ 4 종합·결정 ─┬ 유지 ─▶ 대기 장치 재가동
                                     ├ 수정 ─▶ 5 지휘자가 직접 수정 ─▶ 학습 재개 ─▶ 대기
                                     └ 승급 ─▶ 6 promote ─▶ 새 단계 재개 ─▶ 대기
```

## 1. READY 확인

동결 증거가 맞는지 확인한다.

- `runs/delivery/<run>/stage_<S>/model_<N>/full-sweep/READY.json`의 SHA-256과 `runs/delivery/review-events/s<S>-u<N>-<sha16>.json`(status `queued`)의 `ready_sha256`이 같다.
- 완료 기준: 이벤트 ID, READY SHA, 증거 경로가 확정됐다. 같은 READY SHA를 처리한 기록이 있으면 여기서 멈춘다.

## 2. 기준서 작성

[brief.md](brief.md)를 바탕으로 이번 심사의 기준서를 쓴다. 저장 위치는 `operator-review/qh-brief.md`다.

- 대목적·세부 목표·판정 기준은 brief.md 그대로 쓴다. 여기에 이번 심사의 확인 항목을 더한다. 확인 항목은 직전 `manager-decision.json`의 감시 항목과 반증 조건, 그리고 최근 교정이다.
- 완료 기준: 직전 결정의 감시 항목이 빠짐없이 기준서의 "이번 확인 항목"에 들어 있다.

## 3. 병렬 평가

**한 메시지에서** Agent 두 개를 동시에 띄운다. 각 에이전트에 증거 경로와 기준서 경로를 준다.

- `qh-numeric`: 수치만 평가한다 → `operator-review/qh-numeric.json`
- `qh-video`: 영상만 평가한다 → `operator-review/visual-trials.json`, `operator-review/qh-video.json`
- 완료 기준: 결과 파일 세 개가 있다. 두 에이전트 모두 실제 모델이 `claude-opus-5-5`로 실행됐다. 확인 방법은 [records.md](records.md)의 "모델 라우팅 검증"이다. 불일치하면 그 평가를 버리고 다시 띄운다.

## 4. 종합과 결정

두 보고서를 함께 읽고 결정한다.

1. `gate_calibration.py calibrate`를 실행한다. 이 도구는 두 판정을 기계적으로 합칠 뿐이다. 이어서 stage-gate-v2 결과를 얻는다.
2. 두 평가가 엇갈리는 미션은 기준·측정·해석 오류부터 따진다(AGENTS.md "매 200n 기준 보정"). 실제 실패인지, 기준 오류인지 결론을 쓴다.
3. 결정한다.
   - **승급**: stage-gate-v2 통과, 정식 넘어짐·화물 손실 0, 영상 게이트도 목적 달성을 확인했다.
   - **수정**: 원인이 확인된 결함이 있고, 그 교정이 대목적에 맞다. 수정을 고르기 전에 경쟁 가설을 3개 이상 쓰고, 가설마다 반증할 가장 작은 확인을 정한다. 그 확인으로 다른 가설이 기각된 뒤에만 수정한다(사고 매몰 방지, 사용자 지시 2026-10-13). 확인이 안 되면 유지하고 확인 항목을 감시 항목에 넣는다.
   - **유지**: 그 밖의 경우. 학습이 정상 개선 중이면 유지한다.
4. 대목적과 세부 목표에 비추어 결정을 다시 검토한다. 한 지표만 고치는 결정이면 다른 목표(험지 극복, 안전, 안정적 정지, 효율)에 주는 영향을 적는다.
- 완료 기준: `manager-decision.json`(결정, 근거, 두 평가의 요약, 엇갈림 해소, 감시 항목, 반증 조건)이 있다. 기록·게시·커밋은 [records.md](records.md)의 "결정 기록"대로 끝났다.

## 5. 수정 분기

지휘자가 직접 수정하고 학습을 재개한다(사용자 지시 2026-10-13: 수정 에이전트 폐지). 평가만 서브에이전트가 한다.

1. repair 정지([records.md](records.md) "학습 정지·재개").
2. `manager-decision.json`에 원인과 증거, 바꿀 것(이전→이후), 근거, 영향 범위, 확인 시점, 반증·롤백 조건, 바꾸지 말 것을 쓴다.
3. 구현한다. 바꾼 규칙이 닿는 모든 경로(종료, 보상, 판정, 기록, 평가)를 함께 고친다. 예: 반경을 바꾸면 체류 타이머·보상 게이트·판정이 같은 반경을 쓰는지 확인한다.
4. 깨끗한 사본에서 HEAD 대비 테스트한다(새 실패 0건). trainlog·devlog를 쓰고 커밋·푸시한다.
- 특정 체크포인트에서 재개하려면 `correct --checkpoint <pt>`를 쓴다. `continue`는 `--checkpoint`를 무시하고 마지막 실패 체크포인트에서 시작한다(`scripts/delivery_workflow.py`).
- 재개 뒤 확인한다: 첫 완료 업데이트, 정확한 체크포인트 SHA, 커밋 귀속(hojunjeon), 그리고 처음 30~50 업데이트의 핵심 지표(성공률, 종료 종류, 안전 실패). 지표가 무너지면 바로 원인을 찾는다.
- 완료 기준: 학습이 새 실행에서 돌고 있고, 위 다섯 항목을 지휘자가 확인했다.

## 6. 승급 분기

`visual-review.json`을 쓰고 `delivery_workflow.py promote --run <full-sweep>`을 실행한다. 학습은 `awaiting_stage_change`에서 멈춘다. 그 뒤 반환된 실행을 `resume`으로 Detach 재개한다.

- 완료 기준: 새 단계의 첫 업데이트(stage count 1)를 확인했다.

## 7. 마무리

- 대기 장치를 다시 켠다: `python scripts/conductor_wait.py 75 8000`(Bash `run_in_background`). 로그의 `armed`를 확인한다.
- 사용자에게 한국어로 보고한다. 보고 내용은 결정, 두 평가의 핵심, 이유, 다음 확인 항목이다.
- 완료 기준: 대기 장치가 새 학습 PID로 armed 상태다.
