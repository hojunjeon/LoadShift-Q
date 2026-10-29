# 01-delivery-bellydock / stage3 / u0500-v044

- 과제·계약: delivery49-bellydock-v2 / belly-near-ground-v5-video-calibrated-stop / 지형 -
- 업데이트: 500 | 학습 버전: v044 (docs/trainlog #044 이후의 학습 방법)
- 정책 SHA-256: d6cf8197a32627b6… | 동결: 2026-10-07T09:17:17+09:00
- 심사 결정: **maintain**

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.60 m | 성공 | 5.5 s / 22.4 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 5.67 m | 성공 | 5.8 s / 26.9 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 5.39 m | 성공 | 5.1 s / 29.7 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 1 | 5.04 m | 성공 | 8.0 s / 20.1 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 2 | 6.91 m | 성공 | 6.4 s / 32.8 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 3 | 7.71 m | 성공 | 8.2 s / 42.4 s | 없음 | 없음 | pass | mission-6.mp4 |

## 영상 관찰

- 미션 1: Stage 1. Walks 5.6 m, stops in the circle, folds and lowers the belly onto the pad, holds 1 s; cargo kept, no fall.
- 미션 2: Stage 2. Walks 5.7 m, stops in the circle, folds and lowers the belly onto the pad, holds 1 s; cargo kept, no fall.
- 미션 3: Stage 3. Walks 5.4 m, stops in the circle, folds and lowers the belly onto the pad, holds 1 s; cargo kept, no fall.
- 미션 4: Stage 1. Walks 5.0 m, stops in the circle, folds and lowers the belly onto the pad, holds 1 s; cargo kept, no fall.
- 미션 5: Stage 2. Walks 6.9 m, stops in the circle, folds and lowers the belly onto the pad, holds 1 s; cargo kept, no fall.
- 미션 6: Stage 3. Walks 7.7 m, stops in the circle, folds and lowers the belly onto the pad, holds 1 s; cargo kept, no fall.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
