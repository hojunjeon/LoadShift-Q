# 01-delivery-bellydock / stage2 / u11500-v043

- 과제·계약: delivery49-bellydock-v2 / belly-near-ground-v5-video-calibrated-stop / 지형 -
- 업데이트: 11500 | 학습 버전: v043 (docs/trainlog #043 이후의 학습 방법)
- 정책 SHA-256: 7599e65ce51bcdbf… | 동결: 2026-10-06T06:31:09+09:00
- 심사 결정: **maintain**

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | - | 5.62 m | 실패 | 8.6 s / 22.5 s | 없음 | 없음 | - | mission-1.mp4 |
| 2 | - | 6.19 m | 실패 | - / 29.4 s | 없음 | 없음 | - | mission-2.mp4 |
| 3 | - | 5.39 m | 실패 | - / 21.5 s | 없음 | 없음 | - | mission-3.mp4 |
| 4 | - | 5.63 m | 실패 | - / 26.7 s | 없음 | 없음 | - | mission-4.mp4 |

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
