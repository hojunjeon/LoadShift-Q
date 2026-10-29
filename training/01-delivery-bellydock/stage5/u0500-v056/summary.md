# 01-delivery-bellydock / stage5 / u0500-v056

- 과제·계약: delivery300-perceptive-v1 / belly-near-ground-v7-measured-tilt / 지형 -
- 업데이트: 500 | 학습 버전: v056 (docs/trainlog #056 이후의 학습 방법)
- 정책 SHA-256: 4f2ba595c0b6e774… | 동결: 2026-10-10T09:17:38+09:00
- 심사 결정: **maintain**

> Stage-5 500 (first sweep after the 4000 promotion): formal 6/10, video and numeric agree. All four stage-4/5 missions stalled without a fall: three static freezes with a walking command (two on open or lightly stony ground) and one active stall on a rocky descent. Training stage 5: success .29 -> .175 while falls .30 -> .13 and active stalls .12 -> .47 over the first 500 updates (falls traded for stalls). Exam approach speed fell to 1.4-1.8x the command. No correction yet: 500 updates into a new stage, the failures are safe stalls, and the cause is a hypothesis.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 6.12 m | 성공 | 8.6 s / 24.5 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 7.05 m | 성공 | 9.5 s / 33.5 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 7.50 m | 성공 | 10.7 s / 41.3 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 6.58 m | 실패 | - / 41.1 s | 없음 | 없음 | fail | mission-4.mp4 |
| 5 | 5 | 5.57 m | 실패 | - / 39.0 s | 없음 | 없음 | fail | mission-5.mp4 |
| 6 | 1 | 7.40 m | 성공 | 8.7 s / 29.6 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 2 | 5.13 m | 성공 | 7.8 s / 24.4 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 3 | 6.66 m | 성공 | 10.9 s / 36.6 s | 없음 | 없음 | pass | mission-8.mp4 |
| 9 | 4 | 5.22 m | 실패 | - / 32.6 s | 없음 | 없음 | fail | mission-9.mp4 |
| 10 | 5 | 6.25 m | 실패 | - / 43.8 s | 없음 | 없음 | fail | mission-10.mp4 |

## 영상 관찰

- 미션 1: 1단계 6.12m. 평지를 걸어 8.6초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다. 접근 속도는 명령의 약 1.6배였다.
- 미션 2: 2단계 7.05m. 잔돌 사이를 걸어 9.5초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 3: 3단계 7.50m. 능선에서 돌 사이 내리막을 내려와 10.7초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 4: 4단계 6.58m 내리막. 돌무더기를 지나 원 1.78m 앞까지 왔다. 앞은 트인 땅이었다. 16초부터 50초까지 네 발을 딛고 완전히 멈췄다(발 속도 0, 피치 약 −8도). 화물은 보존했다.
- 미션 5: 5단계 5.57m 오르막. 출발 코너에서 돌아선 뒤 3.9초부터 47초까지 돌이 빽빽한 오르막(피치 약 13도) 앞에서 네 발을 딛고 멈췄다. 진행 0.31m. 화물은 보존했다.
- 미션 6: 1단계 7.40m. 평지를 걸어 8.7초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 7: 2단계 5.13m. 큰 돌 옆 오르막을 지나 7.8초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 8: 3단계 6.66m. 내리막을 내려와 10.9초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 9: 4단계 5.22m. 돌 사이를 지나 원 2.43m 앞의 잔돌 구역에서 13초부터 41초까지 네 발을 딛고 멈췄다. 화물은 보존했다.
- 미션 10: 5단계 6.25m 내리막. 돌 사이를 내려오다 원 2.56m 앞의 돌무더기에서 22초부터 52초까지 앞발을 들었다 놓으며 제자리걸음을 했다(진행 없음). 넘어지지 않았고 화물은 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
