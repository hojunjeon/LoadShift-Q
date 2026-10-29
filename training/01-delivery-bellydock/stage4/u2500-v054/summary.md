# 01-delivery-bellydock / stage4 / u2500-v054

- 과제·계약: delivery49-bellydock-v2 / belly-near-ground-v7-measured-tilt / 지형 -
- 업데이트: 2500 | 학습 버전: v054 (docs/trainlog #054 이후의 학습 방법)
- 정책 SHA-256: 26cfba9d283043d6… | 동결: 2026-10-09T09:27:19+09:00
- 심사 결정: **maintain**

> Stage-4 2500 (terrain v4, turn step since 1713): formal 4/8, video and numeric agree. Stages 2-3 trials 1 and 2 ran 1.2-1.4 m/s downhill (command 0.5), overshot and stood still 0.13-0.17 m from the centre, just outside the 0.12 m stop zone. Stage-4 trials 3 and 7 stalled on uphill starts (goal 0.76 m and 1.3 m higher) with bearing 0.4-0.55 rad. stage-gate-v2 fails: formal current stage 0/2, pooled 4/8, training success .683, safety .053. Training: falls .067 -> .053 but timeouts .174 -> .233; the turn-step check (0.5-0.9 rad timeouts < 5%) fails at 9.8%.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.64 m | 성공 | 6.0 s / 22.6 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 7.05 m | 실패 | - / 33.5 s | 없음 | 없음 | fail | mission-2.mp4 |
| 3 | 3 | 5.82 m | 실패 | - / 32.0 s | 없음 | 없음 | fail | mission-3.mp4 |
| 4 | 4 | 5.24 m | 실패 | - / 32.8 s | 없음 | 없음 | fail | mission-4.mp4 |
| 5 | 1 | 5.98 m | 성공 | 5.8 s / 23.9 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 2 | 6.08 m | 성공 | 6.8 s / 28.9 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 3 | 6.29 m | 성공 | 6.2 s / 34.6 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 4 | 7.38 m | 실패 | - / 46.1 s | 없음 | 없음 | fail | mission-8.mp4 |

## 영상 관찰

- 미션 1: 1단계 5.64m(지형 v4). 걸어 6.0초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 2: 2단계 7.05m, 목표가 뒤쪽(-2.01rad). 돌아서 내리막을 명령(0.5m/s)보다 훨씬 빠르게(약 1.4m/s) 달려 목표를 지나쳤다. 8초부터 패드 위 목표 중심 0.13m(정지 구간 0.12m 바로 밖)에 뒤돌아 선 채, 뒤로 가라는 작은 명령에도 34초 동안 움직이지 않았다. 내려앉지 않았다. 화물을 보존했다.
- 미션 3: 3단계 5.82m, 목표가 뒤쪽(-1.72rad). 돌아서 내리막을 약 1.2m/s로 달려 목표를 지나쳤다. 6초부터 패드 위 목표 중심 0.17m에 뒤돌아 선 채 34초 동안 움직이지 않았다. 내려앉지 않았다. 화물을 보존했다.
- 미션 4: 4단계 5.24m, 목표가 뒤쪽(-2.41rad)이고 목표가 0.76m 높은 오르막. 돌아서 0.7m를 간 뒤 방위가 0.54rad로 벌어진 채 출발 코너 근처에서 35초 동안 제자리걸음만 했다. 넘어지지 않았고 화물을 보존했다.
- 미션 5: 1단계 5.98m. 걸어 5.8초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 6: 2단계 6.08m, 목표가 뒤쪽(-2.52rad). 돌아서 걸어 6.8초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 7: 3단계 6.29m. 경사를 내려와 6.2초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 8: 4단계 7.38m, 목표가 뒤쪽(-2.53rad)이고 목표가 1.3m 높은 오르막. 돌아서 0.8m를 간 뒤 방위 0.4~0.5rad에서 출발 코너 근처를 50초 동안 맴돌며 거의 나아가지 못했다. 넘어지지 않았고 화물을 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
