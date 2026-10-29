# 02-goal-reach / stage3 / u0500-v060

- 과제·계약: goal-reach-v1 / goal-reach-v1 / 지형 mixed-natural-obstacles-v5
- 업데이트: 500 | 학습 버전: v060 (docs/trainlog #060 이후의 학습 방법)
- 정책 SHA-256: 11fe998c0e9c13b1… | 동결: 2026-10-12T13:42:11+09:00
- 심사 결정: **maintain**

> Goal-reach stage-3 500, first sweep with seeded 5..25 kg cargo: formal 6/6 (cargo 6.4-19.5 kg, 2.9-4.7 s), video and numeric agree; boxes were detoured or passed beside. stage-gate-v2 failed on training safety: tail 250-499 .123 > .03 (success .875). Failures are falls; by mass .096 (5-11 kg), .134 (11-18 kg), .256 (18-25 kg); over time .288 (130-179) to .074 (480-499). The policy is adapting to the heavier range; the change is only 370 updates old; no correction.

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.76 m | 14.3 kg | 성공 | 3.5 s / 25.0 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 7.81 m | 6.7 kg | 성공 | 4.7 s / 39.1 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 7.07 m | 19.5 kg | 성공 | 4.4 s / 40.9 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 1 | 6.14 m | 6.9 kg | 성공 | 4.7 s / 26.6 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 2 | 5.30 m | 19.1 kg | 성공 | 3.2 s / 27.2 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 3 | 5.80 m | 6.4 kg | 성공 | 2.9 s / 33.9 s | 없음 | 없음 | pass | mission-6.mp4 |

## 영상 관찰

- 미션 1: 1단계 5.76m, 화물 14.3 kg. 목표 쪽으로 곧게 달려 3.52초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽으로 미끄러졌다. 화물은 보존했다.
- 미션 2: 2단계 7.81m, 화물 6.7 kg. 경로 위 상자를 왼쪽으로 돌아가(경로 1.15배) 4.66초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽으로 미끄러졌다. 화물은 보존했다.
- 미션 3: 3단계 7.07m, 화물 19.5 kg. 출발점 옆 큰 상자 곁으로 가파른 내리막(피치 약 −20도)을 내려가 4.42초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽으로 미끄러졌다. 화물은 보존했다.
- 미션 4: 1단계 6.14m, 화물 6.9 kg. 비탈을 가로질러 4.72초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽으로 미끄러졌다. 화물은 보존했다.
- 미션 5: 2단계 5.30m, 화물 19.1 kg. 내리막을 달려 상자 옆을 지나 3.18초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽으로 미끄러졌다. 화물은 보존했다.
- 미션 6: 3단계 5.80m, 화물 6.4 kg. 출발점 옆 높은 상자를 옆으로 돌아 2.94초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽으로 미끄러졌다. 화물은 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
