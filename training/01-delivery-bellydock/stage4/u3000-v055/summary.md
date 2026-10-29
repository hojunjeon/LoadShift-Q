# 01-delivery-bellydock / stage4 / u3000-v055

- 과제·계약: delivery49-bellydock-v2 / belly-near-ground-v7-measured-tilt / 지형 -
- 업데이트: 3000 | 학습 버전: v055 (docs/trainlog #055 이후의 학습 방법)
- 정책 SHA-256: c192ce0a419f453c… | 동결: 2026-10-09T15:40:09+09:00
- 심사 결정: **maintain**

> Stage-4 3000 (terrain v4, turn step, progress-gated time cost since 2715): formal 8/8, video and numeric agree, stage 4 2/2. stage-gate-v2 fails on training: stage-4 success .670 < .85, safety .038 > .03 in the gate tail 2750-3000 (the whole 2715-3000 window: .705 and .045). Interim check of the 2715 correction at 285 updates: no change in stall rates. The largest failure is the active uphill stall (16.8%, 70% with the goal more than 0.3 m above); falls are 60% downhill. 56% of the formal goal_progress reward comes from speed above the command.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.13 m | 성공 | 6.6 s / 20.5 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 7.96 m | 성공 | 8.5 s / 37.8 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 5.68 m | 성공 | 5.9 s / 31.2 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 6.06 m | 성공 | 5.9 s / 37.9 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 1 | 7.38 m | 성공 | 7.8 s / 29.5 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 2 | 7.55 m | 성공 | 7.0 s / 35.9 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 3 | 5.33 m | 성공 | 11.9 s / 29.3 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 4 | 5.96 m | 성공 | 17.3 s / 37.3 s | 없음 | 없음 | pass | mission-8.mp4 |

## 영상 관찰

- 미션 1: 1단계 5.13m(지형 v4), 목표가 뒤쪽(-2.80rad). 돌아서 걸어 6.6초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다. 접근 속도는 명령의 약 2.4배였다.
- 미션 2: 2단계 7.96m, 목표가 뒤쪽(-2.43rad). 돌아서 걸어 8.5초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다. 접근 속도는 명령의 약 2.5배였다.
- 미션 3: 3단계 5.68m. 돌 많은 내리막을 내려와 5.9초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다. 접근 속도는 명령의 약 2.6배였다.
- 미션 4: 4단계 6.06m. 돌밭 내리막(피치 최대 약 23도)을 내려와 5.9초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다. 접근 속도는 명령의 약 2.8배였다.
- 미션 5: 1단계 7.38m, 목표가 뒤쪽(-2.23rad). 돌아서 걸어 7.8초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 6: 2단계 7.55m. 잔돌 사이를 걸어 7.0초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 7: 3단계 5.33m, 목표 방위 +0.91rad. 돌무더기 사이를 명령에 가까운 속도(약 0.5m/s)로 천천히 걸어 11.9초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 8: 4단계 5.96m, 목표 방향 +1.68rad. 돌아서 돌밭을 명령에 가까운 속도(약 0.4m/s)로 천천히 걸어 17.3초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
