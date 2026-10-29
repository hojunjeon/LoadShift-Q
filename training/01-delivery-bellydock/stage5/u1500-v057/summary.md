# 01-delivery-bellydock / stage5 / u1500-v057

- 과제·계약: delivery300-perceptive-v1 / belly-near-ground-v7-measured-tilt / 지형 -
- 업데이트: 1500 | 학습 버전: v057 (docs/trainlog #057 이후의 학습 방법)
- 정책 SHA-256: 0ce6201c51a84317… | 동결: 2026-10-10T22:46:12+09:00
- 심사 결정: **maintain**

> Stage-5 1500: formal 8/10, video and numeric agree. All eight passes stopped in the circle and lowered on four feet at 9.1-11.9 deg (1000: 13.5-15.1 deg on three feet), so the 1002 level-posture correction met its early check. Both stage-5 missions stalled. Stage-5 training tail .431. The user has redirected the project to a goal-reaching design without the scripted straight-line command; this run continues only until that is implemented.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 6.50 m | 성공 | 8.5 s / 26.0 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 5.28 m | 성공 | 6.7 s / 25.1 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 5.03 m | 성공 | 9.2 s / 27.7 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 7.23 m | 성공 | 9.4 s / 45.2 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 5 | 7.34 m | 실패 | - / 51.4 s | 없음 | 없음 | fail | mission-5.mp4 |
| 6 | 1 | 5.13 m | 성공 | 6.9 s / 20.5 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 2 | 7.36 m | 성공 | 9.7 s / 35.0 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 3 | 6.20 m | 성공 | 9.9 s / 34.1 s | 없음 | 없음 | pass | mission-8.mp4 |
| 9 | 4 | 6.70 m | 성공 | 8.8 s / 41.9 s | 없음 | 없음 | pass | mission-9.mp4 |
| 10 | 5 | 7.07 m | 실패 | - / 49.5 s | 없음 | 없음 | fail | mission-10.mp4 |

## 영상 관찰

- 미션 1: 1단계. 8.5초에 원 위에 멈추고 네 발로 지탱하며 몸을 낮춰 유지했다(측정 롤 11.6도). 화물을 보존했다.
- 미션 2: 2단계. 6.7초에 원 위에 멈추고 네 발로 지탱하며 몸을 낮춰 유지했다(10.3도). 화물을 보존했다.
- 미션 3: 3단계. 돌 사이를 지나 9.2초에 원 위에 멈추고 네 발로 몸을 낮춰 유지했다(11.4도). 화물을 보존했다.
- 미션 4: 4단계 돌밭. 9.4초에 원 위에 멈추고 네 발로 몸을 낮춰 유지했다(9.1도). 화물을 보존했다.
- 미션 5: 5단계. 큰 바위 무더기 옆 돌밭 내리막을 30초 동안 천천히 내려왔다. 원 2.6m 앞에서 제자리걸음을 하다가 52초부터 피치 약 −27도 경사에서 네 발을 딛고 멈췄다. 화물은 보존했다.
- 미션 6: 1단계. 6.9초에 원 위에 멈추고 네 발로 몸을 낮춰 유지했다(9.8도). 화물을 보존했다.
- 미션 7: 2단계. 9.7초에 원 위에 멈추고 네 발로 몸을 낮춰 유지했다(9.8도). 화물을 보존했다.
- 미션 8: 3단계. 9.9초에 원 위에 멈추고 네 발로 몸을 낮춰 유지했다(11.9도). 화물을 보존했다.
- 미션 9: 4단계. 8.8초에 원 위에 멈추고 네 발로 몸을 낮춰 유지했다(10.1도). 화물을 보존했다.
- 미션 10: 5단계. 출발 직후 타일 가장자리 옆 작은 돌 앞 오르막(피치 약 12.5도)에서 7초부터 58초까지 네 발을 딛고 멈췄다. 진행 0.13m. 화물은 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
