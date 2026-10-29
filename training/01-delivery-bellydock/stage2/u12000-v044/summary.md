# 01-delivery-bellydock / stage2 / u12000-v044

- 과제·계약: delivery49-bellydock-v2 / belly-near-ground-v5-video-calibrated-stop / 지형 -
- 업데이트: 12000 | 학습 버전: v044 (docs/trainlog #044 이후의 학습 방법)
- 정책 SHA-256: 6b7fdb5c9e0c7592… | 동결: 2026-10-06T23:25:16+09:00
- 심사 결정: **promote**

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.54 m | 실패 | - / 22.1 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 2 | 7.21 m | 성공 | 7.3 s / 34.3 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 1 | 7.37 m | 성공 | 6.2 s / 29.5 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 2 | 6.02 m | 성공 | 7.7 s / 28.6 s | 없음 | 없음 | pass | mission-4.mp4 |

## 영상 관찰

- 미션 1: Stage 1. Walks 5.5 m to the circle in ~9 s, then stands still inside the circle for ~20 s on 4 feet and never lowers.
- 미션 2: Stage 2. Walks 7.2 m, stops in the circle, lowers the belly onto the pad, holds; cargo kept.
- 미션 3: Stage 1. Walks 7.4 m, stops, lowers onto the pad (tilt briefly 10-12 deg while folding, 6 deg in hold), holds; cargo kept.
- 미션 4: Stage 2. Walks 6.0 m, stops, lowers onto the pad, holds; cargo kept.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
