# 01-delivery-bellydock / stage2 / u11000-v042

- 과제·계약: delivery49-bellydock-v2 / belly-near-ground-v4-body-stop-3d / 지형 -
- 업데이트: 11000 | 학습 버전: v042 (docs/trainlog #042 이후의 학습 방법)
- 정책 SHA-256: 0a5f03a79a6a39f0… | 동결: 2026-10-06T03:34:54+09:00
- 심사 결정: **correct**

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 7.53 m | 실패 | - / 30.1 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 2 | 6.34 m | 실패 | 6.0 s / 30.1 s | 없음 | 없음 | fail | mission-2.mp4 |
| 3 | 1 | 7.78 m | 실패 | 7.9 s / 31.1 s | 없음 | 없음 | fail | mission-3.mp4 |
| 4 | 2 | 5.46 m | 실패 | 5.5 s / 25.9 s | 없음 | 없음 | fail | mission-4.mp4 |

## 영상 관찰

- 미션 1: Does not move from the start corner for 39 s. Roll -10 deg.
- 미션 2: Walks to goal, stops, bends partly, stays at a crouch with a gap under the belly for 31 s (cmp right).
- 미션 3: Walks to goal, stops, bends partly, stays high on bent legs for 32 s.
- 미션 4: Walks to goal, stops, crouches with a clear gap under the belly for 27 s (cmp2 right).

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
