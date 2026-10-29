# 02-goal-reach / stage1 / u1500-v058

- 과제·계약: goal-reach-v1 / goal-reach-v1 / 지형 mixed-natural-obstacles-v5
- 업데이트: 1500 | 학습 버전: v058 (docs/trainlog #058 이후의 학습 방법)
- 정책 SHA-256: 73bff5e5137f324e… | 동결: 2026-10-11T13:32:20+09:00
- 심사 결정: **superseded**

> Not reviewed separately: the session was away when this READY arrived and the newer 2500 sweep of the same lineage was reviewed and promoted. Formal result recorded by the pipeline: 2/2 arrived.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.59 m | 성공 | 5.4 s / 24.4 s | 없음 | 없음 | - | mission-1.mp4 |
| 2 | 1 | 5.47 m | 성공 | 13.2 s / 23.9 s | 없음 | 없음 | - | mission-2.mp4 |

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
