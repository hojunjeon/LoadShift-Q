# 02-goal-reach / stage3 / u1600-v065

- 과제·계약: goal-reach-v1 / goal-reach-v3 / 지형 mixed-natural-obstacles-v5
- 업데이트: 1600 | 학습 버전: v065 (docs/trainlog #065 이후의 학습 방법)
- 정책 SHA-256: e451a0fa028ca0cd… | 동결: 2026-10-13T00:14:48+09:00
- 심사 결정: **maintain**

> goal-reach-v3 sweep at stage-3 1600. Formal 1/6, video and numeric agree, no fall or cargo loss. Trial 5 stopped at 0.01 m. Trials 0-4 overcame the terrain and stood still inside the yellow circle at 0.13-0.18 m, outside the 0.12 m stop zone (8 of 12 missions at 1400 and 1600 did this). stage-gate-v2: training 1350-1600 success .291 (1400: .224), safety .043, formal 1/6.

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 7.40 m | 19.5 kg | 실패 | - / 31.6 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 2 | 7.90 m | 15.0 kg | 실패 | - / 39.5 s | 없음 | 없음 | fail | mission-2.mp4 |
| 3 | 3 | 7.14 m | 10.4 kg | 실패 | - / 41.3 s | 없음 | 없음 | fail | mission-3.mp4 |
| 4 | 1 | 5.91 m | 5.4 kg | 실패 | - / 25.6 s | 없음 | 없음 | fail | mission-4.mp4 |
| 5 | 2 | 7.49 m | 17.6 kg | 실패 | - / 37.6 s | 없음 | 없음 | fail | mission-5.mp4 |
| 6 | 3 | 6.51 m | 14.2 kg | 성공 | 5.6 s / 37.8 s | 없음 | 없음 | pass | mission-6.mp4 |

## 영상 관찰

- 미션 1: 1단계, 화물 19.5 kg. 장애물을 지나 원 근처에서 제동해 중심 0.18 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 2: 2단계, 화물 15.0 kg. 장애물을 지나 원 근처에서 제동해 중심 0.17 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 3: 3단계, 화물 10.4 kg. 장애물을 지나 원 근처에서 제동해 중심 0.14 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 4: 1단계, 화물 5.4 kg. 장애물을 지나 원 근처에서 제동해 중심 0.18 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 5: 2단계, 화물 17.6 kg. 장애물을 지나 원 근처에서 제동해 중심 0.13 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 6: 3단계, 화물 14.2 kg. 5.56초에 원 중심 0.01 m에서 지지 정지했다. 정지 자세의 평균 발 거리 0.30 m. 하드코딩 하강은 진단상 실패했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
