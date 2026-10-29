# 01-delivery-bellydock / stage5 / u1000-v056

- 과제·계약: delivery300-perceptive-v1 / belly-near-ground-v7-measured-tilt / 지형 -
- 업데이트: 1000 | 학습 버전: v056 (docs/trainlog #056 이후의 학습 방법)
- 정책 SHA-256: 36f584c5a874f679… | 동결: 2026-10-10T15:40:01+09:00
- 심사 결정: **correct**

> Stage-5 1000: formal 1/10, video and numeric agree. Seven missions arrived on time and failed the hold with the body lowered on three feet and tilted 13.5-15.1 deg (limit 12.5); one tipped onto two feet while lowering (contact termination); one static freeze on a 25 deg start slope. docking_progress charged tilt only above 12.5 deg, and the deterministic lowered roll had crept from 7-9 deg (stage 4, 1000) to 11-13 (4000) and now 13.5-15.1. Correction at 1002: a continuous level-posture cost in lower and hold (0.5 per 10 deg of tilt, weight 8), pass limit unchanged.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.49 m | 실패 | 7.9 s / 21.9 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 2 | 6.01 m | 실패 | 9.8 s / 28.5 s | 없음 | 없음 | fail | mission-2.mp4 |
| 3 | 3 | 6.61 m | 실패 | 9.6 s / 36.4 s | 없음 | 없음 | fail | mission-3.mp4 |
| 4 | 4 | 6.52 m | 실패 | 13.7 s / 40.7 s | 없음 | 없음 | fail | mission-4.mp4 |
| 5 | 5 | 6.96 m | 성공 | 16.6 s / 48.7 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 1 | 6.66 m | 실패 | 8.5 s / 26.6 s | 있음 | 없음 | fail | mission-6.mp4 |
| 7 | 2 | 5.38 m | 실패 | 8.6 s / 25.5 s | 없음 | 없음 | fail | mission-7.mp4 |
| 8 | 3 | 7.23 m | 실패 | 12.9 s / 39.8 s | 없음 | 없음 | fail | mission-8.mp4 |
| 9 | 4 | 7.92 m | 실패 | 14.9 s / 49.5 s | 없음 | 없음 | fail | mission-9.mp4 |
| 10 | 5 | 5.45 m | 실패 | - / 38.2 s | 없음 | 없음 | fail | mission-10.mp4 |

## 영상 관찰

- 미션 1: 1단계 5.49m. 7.9초에 원 위에 멈추고 몸을 낮췄다. 한 다리를 들고 세 발로 지탱해 몸이 옆으로 기운 채(측정 롤 14.0도) 30초까지 머물렀다. 화물은 보존했다.
- 미션 2: 2단계 6.01m. 9.8초에 원 위에 멈추고 몸을 낮췄다. 한 다리를 들고 세 발로 지탱해 옆으로 기운 채(측정 13.9도) 37초까지 머물렀다. 화물은 보존했다.
- 미션 3: 3단계 6.61m. 9.6초에 원 위에 멈추고 몸을 낮췄다. 한 다리를 들고 세 발로 지탱해 옆으로 크게 기운 채(측정 15.1도) 45초까지 머물렀다. 화물은 보존했다.
- 미션 4: 4단계 6.52m 돌밭. 13.7초에 원 위에 멈추고 몸을 낮췄다. 한 다리를 들고 세 발로 지탱해 옆으로 기운 채(측정 14.1도) 49초까지 머물렀다. 화물은 보존했다.
- 미션 5: 5단계 6.96m. 돌이 빽빽한 내리막을 명령보다 느리게(약 0.56배) 골라 내려와 16.6초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 6: 1단계 6.66m. 8.5초에 원 위에 멈췄다. 몸을 낮추는 동안 롤이 6.5도에서 15.6도로 커졌고 두 발이 들린 채 10.1초에 몸체 접촉으로 종료됐다. 화물은 보존했다.
- 미션 7: 2단계 5.38m. 8.6초에 원 위에 멈추고 몸을 낮췄다. 한 다리를 들고 세 발로 지탱해 옆으로 기운 채(측정 14.9도) 34초까지 머물렀다. 화물은 보존했다.
- 미션 8: 3단계 7.23m. 12.9초에 원 위에 멈추고 몸을 낮췄다. 한 다리를 들고 세 발로 지탱해 옆으로 기운 채(측정 13.5도) 48초까지 머물렀다. 화물은 보존했다.
- 미션 9: 4단계 7.92m. 14.9초에 원 위에 멈추고 몸을 낮췄다. 한 다리를 들고 세 발로 지탱해 옆으로 기운 채(측정 14.2도) 58초까지 머물렀다. 화물은 보존했다.
- 미션 10: 5단계 5.45m. 출발 코너의 가파른 경사(피치 약 25도, 롤 약 21도)에서 돌무더기 옆에 2초부터 47초까지 네 발을 딛고 멈췄다. 진행 1.8m. 화물은 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
