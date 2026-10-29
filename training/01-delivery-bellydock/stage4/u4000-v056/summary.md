# 01-delivery-bellydock / stage4 / u4000-v056

- 과제·계약: delivery300-perceptive-v1 / belly-near-ground-v7-measured-tilt / 지형 -
- 업데이트: 4000 | 학습 버전: v056 (docs/trainlog #056 이후의 학습 방법)
- 정책 SHA-256: ee294928322f8ff3… | 동결: 2026-10-10T03:08:22+09:00
- 심사 결정: **promote**

> 4000, perceptive 300-input policy 622 updates after the 3378 upgrade. stage-gate-v2 passed: stage-4 training tail 3750-4000 success .905 over 33,661 missions, safety .024; stage 3 .983. Formal 7/8 with no fall or cargo loss; both stage-4 missions arrived (one walked a rocky 6.79 m climb at 1.15x the command). Trial 5 (stage 2) failed the grounded posture clause: roll 12.9 deg for 36 s on a flat goal pad (0.0 deg), beyond 12.5 deg (user 10 deg + approved 25 %); the video cannot confirm that clause, the measurement is valid, no goal change proposed.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.57 m | 성공 | 6.3 s / 22.3 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 7.29 m | 성공 | 7.4 s / 34.6 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 6.13 m | 성공 | 7.3 s / 33.7 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 6.79 m | 성공 | 14.3 s / 42.5 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 1 | 7.26 m | 성공 | 7.5 s / 29.0 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 2 | 7.82 m | 실패 | 7.7 s / 37.1 s | 없음 | 없음 | fail | mission-6.mp4 |
| 7 | 3 | 7.25 m | 성공 | 7.3 s / 39.9 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 4 | 5.54 m | 성공 | 7.8 s / 34.6 s | 없음 | 없음 | pass | mission-8.mp4 |

## 영상 관찰

- 미션 1: 1단계 5.57m. 돌아서 평지를 걸어 6.3초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다. 접근 속도는 명령의 약 2.0배였다.
- 미션 2: 2단계 7.29m. 잔돌 사이를 걸어 7.4초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 3: 3단계 6.13m. 능선에서 돌 사이 내리막을 내려와 7.3초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 4: 4단계 6.79m 돌밭 오르막. 명령에 가까운 속도(약 1.15배)로 돌 사이를 천천히 올라 14.3초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 5: 1단계 7.26m. 평지를 걸어 7.5초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 6: 2단계 7.82m. 7.7초에 원 위에 멈췄고 굽혀 내려앉았다(배 간격 0.064m). 화물을 보존했다. 평평한 목표 패드(지면 경사 0.0도, 지형 재구성 측정) 위에서 몸이 옆으로 기운 채 46초까지 머물렀다. 기운 정도는 같은 심사의 다른 통과 미션(롤 10.9~12.5도)과 눈으로 구별되지 않는다. 영상은 기울기 조항의 준수를 확인하지 못한다(경계 0.4도).
- 미션 7: 3단계 7.25m. 돌 사이 내리막을 내려와 7.3초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 8: 4단계 5.54m 오르막. 오른쪽 큰 바위 무더기 옆의 돌밭을 지나 7.8초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
