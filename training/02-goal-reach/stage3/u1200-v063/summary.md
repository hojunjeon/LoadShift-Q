# 02-goal-reach / stage3 / u1200-v063

- 과제·계약: goal-reach-v1 / goal-reach-v2 / 지형 mixed-natural-obstacles-v5
- 업데이트: 1200 | 학습 버전: v063 (docs/trainlog #063 이후의 학습 방법)
- 정책 SHA-256: c8ce99ef1427ebc8… | 동결: 2026-10-12T20:20:36+09:00
- 심사 결정: **maintain-and-correct**

> First 200n sweep (user 2026-10-12). Formal 0/6, video and numeric agree, no fall or cargo loss in the approach. Five missions braked from about 1.5 m/s and stood still (4 feet, 0 m/s) at 0.15-0.42 m from the centre, outside the 0.12 m stop zone. One mission qualified the stop with an irregular stance; the foot-fixed IK lowering failed (drift 0.19 m, tilt 23 deg). Diagnosis of dock-ik-check trial 3: at the stop the policy pushed one leg 0.3-0.5 rad beyond its measured angles (a gravity offset is about 0.04 rad); the lowering kept that push and the per-leg error integration made the legs fight through the ground, so a foot lifted. Training: mission success rises 0.05 (1015-1054) to 0.21 (1163-1200) after the 0.2 s speed average (trainlog #063).

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 7.16 m | 11.8 kg | 실패 | - / 30.6 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 2 | 7.92 m | 16.7 kg | 실패 | - / 39.6 s | 없음 | 없음 | fail | mission-2.mp4 |
| 3 | 3 | 5.09 m | 11.2 kg | 실패 | - / 30.0 s | 없음 | 없음 | fail | mission-3.mp4 |
| 4 | 1 | 5.15 m | 12.8 kg | 실패 | - / 22.6 s | 없음 | 없음 | fail | mission-4.mp4 |
| 5 | 2 | 7.44 m | 17.3 kg | 실패 | 6.3 s / 37.3 s | 없음 | 없음 | fail | mission-5.mp4 |
| 6 | 3 | 5.55 m | 11.4 kg | 실패 | - / 32.5 s | 없음 | 없음 | fail | mission-6.mp4 |

## 영상 관찰

- 미션 1: 1단계, 화물 11.8 kg. 원 근처까지 약 1.5 m/s로 와서 5.4초 무렵 급제동해 중심 0.15 m에서 발 4개, 0 m/s로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 2: 2단계, 화물 16.7 kg. 원 근처까지 약 1.5 m/s로 와서 5.7초 무렵 급제동해 중심 0.26 m에서 발 4개, 0 m/s로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 3: 3단계, 화물 11.2 kg. 원 근처까지 약 1.5 m/s로 와서 5.2초 무렵 급제동해 중심 0.42 m에서 발 4개, 0 m/s로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 4: 1단계, 화물 12.8 kg. 원 근처까지 약 1.5 m/s로 와서 4.6초 무렵 급제동해 중심 0.33 m에서 발 4개, 0 m/s로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 5: 2단계, 화물 17.3 kg. 6.3초에 중심 0.07 m에서 지지 정지가 확정됐다. 정지 자세가 불규칙했다(왼앞발이 옆 0.5 m, 오른앞발이 몸 중심선 아래). 발 고정 IK 하강 중 몸이 0.19 m 밀리고 기울기가 23도까지 커진 뒤 접지가 끊겼다. 화물 보존.
- 미션 6: 3단계, 화물 11.4 kg. 원 근처까지 약 1.5 m/s로 와서 5.4초 무렵 급제동해 중심 0.29 m에서 발 4개, 0 m/s로 끝까지 섰다. 넘어짐 없음, 화물 보존.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
