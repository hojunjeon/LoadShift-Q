# 01-delivery-bellydock / stage4 / u3500-v056

- 과제·계약: delivery300-perceptive-v1 / belly-near-ground-v7-measured-tilt / 지형 -
- 업데이트: 3500 | 학습 버전: v056 (docs/trainlog #056 이후의 학습 방법)
- 정책 SHA-256: ea3a8e503e48a15e… | 동결: 2026-10-09T21:47:52+09:00
- 심사 결정: **maintain**

> Stage-4 3500, first sweep of the perceptive 300-input policy (122 updates after the 3378 upgrade): formal 7/8, video and numeric agree. Trial 7 (stage 4) is a real fall: lateral drift of up to 1.0 m during the turn and uphill start put a foot over the tile edge 0.8 m from the start corner. stage-gate-v2 fails: the formal stage-4 pair is 1/2 with a fall, and perceptive training rows are below 250 updates of tail. Early training (3378-3500): success .803, active stall .074, falls .043. No correction: the perception change is judged at 4378.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 6.41 m | 성공 | 5.8 s / 25.6 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 5.15 m | 성공 | 7.1 s / 24.4 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 6.98 m | 성공 | 6.7 s / 38.4 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 6.52 m | 성공 | 6.4 s / 40.7 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 1 | 7.72 m | 성공 | 7.5 s / 30.9 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 2 | 6.65 m | 성공 | 7.1 s / 31.6 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 3 | 5.88 m | 성공 | 6.0 s / 32.3 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 4 | 5.96 m | 실패 | - / 37.3 s | 있음 | 없음 | fail | mission-8.mp4 |

## 영상 관찰

- 미션 1: 1단계 6.41m. 완만한 경사를 걸어 5.8초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다. 접근 속도는 명령의 약 2.5배였다.
- 미션 2: 2단계 5.15m, 목표가 왼쪽 뒤. 돌아서 큰 돌 옆을 지나 7.1초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 3: 3단계 6.98m. 능선에서 돌 사이 내리막을 내려와 6.7초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다. 접근 속도는 명령의 약 2.6배였다.
- 미션 4: 4단계 6.52m. 돌밭 내리막(피치 최대 약 22도)을 내려와 6.4초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다(유지 중 롤 약 10도). 화물을 보존했다. 접근 속도는 명령의 약 2.9배였다.
- 미션 5: 1단계 7.72m. 오르막을 걸어 7.5초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 6: 2단계 6.65m. 내리막을 걸어 7.1초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 7: 3단계 5.88m. 돌 사이 내리막을 내려와 6.0초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 8: 4단계 5.96m 오르막, 출발 코너가 타일 가장자리에서 0.8m이고 경로가 가장자리와 평행했다. 출발 때 몸이 가장자리를 향했다(목표 방위 +1.57rad). 제자리 회전 뒤 걸으며 가장자리 쪽으로 옆으로 밀렸다(1.5초부터, 최대 1.0m). 3.1초에 발이 타일 밖으로 나갔고, 롤 20도 뒤 5.7초에 가장자리 아래로 떨어졌다(최대 기울기 46.6도). 진행 0.95m.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
