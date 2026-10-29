# 02-goal-reach / stage3 / u2000-v065

- 과제·계약: goal-reach-v1 / goal-reach-v3 / 지형 mixed-natural-obstacles-v5
- 업데이트: 2000 | 학습 버전: v065 (docs/trainlog #065 이후의 학습 방법)
- 정책 SHA-256: b181079150d2e6e4… | 동결: 2026-10-13T03:45:11+09:00
- 심사 결정: **maintain**

> goal-reach-v3 at stage-3 2000. Formal 2/6, video and numeric agree, no fall or cargo loss. Both stage-3 missions stopped (0.07, 0.05 m); the four stage-1/2 missions stood still at 0.15-0.26 m. Across the 1400-2000 sweeps: stage-3 missions 6/8 stopped, stage-1/2 missions 0/16 (all short stops). Training batches hold stage-3 terrain only (1800-2000: 116942 of 116942 episodes). stage-gate-v2 tail 1750-2000: success .475 (1800: .361), safety .028 (now under .03), formal 2/6.

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 6.12 m | 22.2 kg | 실패 | - / 26.5 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 2 | 6.55 m | 24.3 kg | 실패 | - / 33.1 s | 없음 | 없음 | fail | mission-2.mp4 |
| 3 | 3 | 5.87 m | 13.4 kg | 성공 | 4.6 s / 34.3 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 1 | 5.58 m | 5.4 kg | 실패 | - / 24.3 s | 없음 | 없음 | fail | mission-4.mp4 |
| 5 | 2 | 6.72 m | 10.7 kg | 실패 | - / 33.9 s | 없음 | 없음 | fail | mission-5.mp4 |
| 6 | 3 | 7.17 m | 8.3 kg | 성공 | 6.0 s / 41.4 s | 없음 | 없음 | pass | mission-6.mp4 |

## 영상 관찰

- 미션 1: 1단계, 화물 22.2 kg. 원 근처에서 제동해 중심 0.15 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 2: 2단계, 화물 24.3 kg. 원 근처에서 제동해 중심 0.26 m(노란 원 밖)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 3: 3단계, 화물 13.4 kg. 4.56초에 중심 0.07 m에서 지지 정지했다. 하드코딩 하강은 몸이 0.20 m 밀리고 기울기 42도까지 기울어 진단상 실패했다.
- 미션 4: 1단계, 화물 5.4 kg. 원 근처에서 제동해 중심 0.22 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 5: 2단계, 화물 10.7 kg. 원 근처에서 제동해 중심 0.25 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 6: 3단계, 화물 8.3 kg. 6.02초에 중심 0.05 m에서 지지 정지했다. 하드코딩 하강은 진단상 실패했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
