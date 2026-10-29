# 01-delivery-bellydock / stage2 / u8500-v036

- 과제·계약: delivery49-bellydock-v2 / - / 지형 -
- 업데이트: 8500 | 학습 버전: v036 (docs/trainlog #036 이후의 학습 방법)
- 정책 SHA-256: 3687aa823053aeaa… | 동결: 2026-10-05T11:54:11+09:00
- 심사 결정: **correct**

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 6.04 m | 성공 | 6.7 s / 24.1 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 6.07 m | 성공 | 5.8 s / 28.8 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 1 | 6.36 m | 성공 | 5.9 s / 25.4 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 2 | 5.80 m | 성공 | 5.8 s / 27.6 s | 없음 | 없음 | pass | mission-4.mp4 |

## 영상 관찰

- 미션 1: Walks 6.0 m, stops in the circle, lowers the belly onto the pad, holds. Cargo stays. Roll 8 deg.
- 미션 2: Walks 5.9 m, stops, lowers belly onto the pad, holds. Body drifts .06->.17 m during lowering, still inside .25 m.
- 미션 3: Walks 6.2 m, stops, lowers belly onto the pad, holds. Cargo stays.
- 미션 4: Walks 5.7 m, stops, lowers belly onto the pad, holds. Belly touches pad (cmp2 left).

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
