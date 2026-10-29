# 02-goal-reach / stage3 / u2400-v066

- 과제·계약: goal-reach-v1 / goal-reach-v4 / 지형 mixed-natural-obstacles-v5
- 업데이트: 2400 | 학습 버전: v066 (docs/trainlog #066 이후의 학습 방법)
- 정책 SHA-256: 6480afbf41659575… | 동결: 2026-10-13T07:02:27+09:00
- 심사 결정: **maintain-and-correct**

> First goal-reach-v4 sweep, reviewed on the decoded videos and the timeseries. Formal 4/6. Stage-1/2 missions 0,1,3,4 stopped inside the circle (0.11-0.25 m) but braked at 2.6-3.5 m/s^2 and slid the cargo 0.09-0.25 m to the tray's front corner: not a stable stop. Both stage-3 missions carried 22-24 kg and met a box on the route: trial 5 tried to climb it at 1.6 m/s and fell (pitch 23.5, roll -15.7 deg, body contact at 1.9 s); trial 2 pressed its front against the box side and stood still 30 s, 4.3 m short. stage-gate-v2: training (v4 rows 2370-2400, 18144 missions) success .918, safety .033 (falls .019, body contacts .013, cargo .001; 18-25 kg .053); formal fall in trial 5; current stage 0/2; formal 4/6.

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.19 m | 18.6 kg | 성공 | 4.5 s / 22.7 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 7.92 m | 24.0 kg | 성공 | 9.4 s / 39.6 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 5.89 m | 21.9 kg | 실패 | - / 34.4 s | 없음 | 없음 | fail | mission-3.mp4 |
| 4 | 1 | 6.58 m | 20.5 kg | 성공 | 5.1 s / 28.3 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 2 | 6.15 m | 5.2 kg | 성공 | 4.8 s / 31.2 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 3 | 6.85 m | 24.0 kg | 실패 | - / 39.7 s | 있음 | 없음 | fail | mission-6.mp4 |

## 영상 관찰

- 미션 1: 1단계, 화물 18.6 kg. 평지를 곧게 달려 4.54초에 노란 원 위에 섰다(중심 0.21 m). 진입 속도 0.95 m/s에서 최대 감속 3.0 m/s²로 급제동했고, 화물이 받침 앞 모서리로 0.25 m 미끄러졌다. 발이 벌어진 자세로 섰다. 그 뒤 하드코딩 하강에서 넘어졌다(진단).
- 미션 2: 2단계, 화물 24.0 kg. 납작한 상자 옆을 지나 4.7초쯤 원 가장자리(0.25~0.27 m)에 섰다가, 9.4초에 조금 더 들어와 0.248 m에서 정지가 확정됐다. 최대 감속 2.6 m/s², 화물 0.17 m 미끄러짐. 하드코딩 하강에서 넘어졌다(진단).
- 미션 3: 3단계, 화물 21.9 kg. 출발 모서리 옆의 상자 쪽으로 가다 약 2.5초에 앞몸을 상자 옆면에 붙인 채 멈췄다. 4초부터 34초까지 움직이지 않았다(목적지 4.3 m 전, 발 4개, 롤 12도). 넘어짐·화물 손실은 없다.
- 미션 4: 1단계, 화물 20.5 kg. 평지를 달려 5.08초에 원 위(0.19 m)에 섰다. 최대 감속 2.8 m/s², 화물 0.19 m 미끄러짐. 하드코딩 하강에서 넘어졌다(진단).
- 미션 5: 2단계, 화물 5.3 kg. 납작한 상자를 돌아 4.8초에 원 중심 0.11 m에 섰다. 진입 1.43 m/s에서 최대 감속 3.5 m/s². 하드코딩 하강에서 넘어졌다(진단).
- 미션 6: 3단계, 화물 24.0 kg. 출발 직후 앞의 큰 상자를 돌지 않고 올라타려 했다. 1.6 m/s로 다가가 앞다리를 상자에 올린 순간 피치 23.5도, 롤 −15.7도로 기울며 몸이 닿아 1.9초에 넘어짐으로 끝났다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
