# 01-delivery-bellydock / stage4 / u1500-v053

- 과제·계약: delivery49-bellydock-v2 / belly-near-ground-v7-measured-tilt / 지형 -
- 업데이트: 1500 | 학습 버전: v053 (docs/trainlog #053 이후의 학습 방법)
- 정책 SHA-256: 8db23d9474c22616… | 동결: 2026-10-08T22:52:37+09:00
- 심사 결정: **maintain**

> Stage-4 1500 (first sweep on terrain v4): formal 6/8, video and numeric agree on every trial. Stages 1-3 pass 6/6. Both stage-4 missions fail on the known turn-to-walk taper freeze (heading error 0.65-0.73 rad, mixed command about [0.2-0.3, 0.2, 1.0-1.1]; trial 7 fully still for 37 s, trial 3 stepping in place 1.17 m from the goal). stage-gate-v2 fails: formal current stage 0/2, training success .743, safety .156 on v4 rows. The v4 training window is only 34 updates (21.8 s per world), shorter than every approach deadline, so it is censored: no timeouts, falls over-represented. Same-phase TensorBoard comparison puts v4 falls at about 1.5x v3 (estimate).

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 7.07 m | 성공 | 6.2 s / 28.3 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 7.50 m | 성공 | 7.8 s / 35.6 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 6.16 m | 성공 | 6.3 s / 33.9 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 7.53 m | 실패 | - / 47.1 s | 없음 | 없음 | fail | mission-4.mp4 |
| 5 | 1 | 6.99 m | 성공 | 6.2 s / 28.0 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 2 | 6.51 m | 성공 | 6.4 s / 30.9 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 3 | 5.26 m | 성공 | 8.1 s / 28.9 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 4 | 6.74 m | 실패 | - / 42.1 s | 없음 | 없음 | fail | mission-8.mp4 |

## 영상 관찰

- 미션 1: 1단계 7.07m(지형 v4), 목표 방향 +0.85rad. 돌아서 걸어 6.2초에 원 위에 멈췄다. 다리를 굽혀 패드 위로 내려앉고 유지했다. 화물을 보존했다.
- 미션 2: 2단계 7.50m, 목표가 뒤쪽(+2.26rad). 돌아서 경로 위 돌 사이를 걸어 7.8초에 원 위에 멈췄다. 굽혀 낮은 자세를 유지했다. 화물을 보존했다.
- 미션 3: 3단계 6.16m. 돌이 많은 내리막(피치 최대 약 23도)을 걸어 6.3초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 4: 4단계 7.53m. 경사를 내려와 16초에 목표 1.17m 앞까지 왔다. 그 뒤 목표가 비스듬히(약 +0.65rad) 놓인 채 40초 동안 제자리걸음을 했다. 전진·옆걸음·회전이 섞인 명령([0.27,0.21,1.0])을 따르지 못했다. 넘어지지 않았고 화물을 보존했다.
- 미션 5: 1단계 6.99m. 걸어 6.2초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 6: 2단계 6.51m, 목표 방향 -0.92rad. 돌아서 경로 위 잔돌을 지나 6.4초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 7: 3단계 5.26m. 돌밭을 걸어 8.1초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 8: 4단계 6.74m, 목표가 뒤쪽(-2.65rad). 돌아서 0.9m만 움직인 뒤 14초부터 51초 시간 초과까지 네 발을 딛고 완전히 멈췄다(속도 0, 각속도 0). 그때 목표는 비스듬히(+0.73rad) 놓였고 명령은 [0.18,0.17,1.10]이었다. 넘어지지 않았고 화물을 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
