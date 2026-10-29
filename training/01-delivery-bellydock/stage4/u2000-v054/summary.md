# 01-delivery-bellydock / stage4 / u2000-v054

- 과제·계약: delivery49-bellydock-v2 / belly-near-ground-v7-measured-tilt / 지형 -
- 업데이트: 2000 | 학습 버전: v054 (docs/trainlog #054 이후의 학습 방법)
- 정책 SHA-256: c45638378916b5e9… | 동결: 2026-10-09T04:20:11+09:00
- 심사 결정: **maintain**

> Stage-4 2000 (terrain v4, turn step since 1713): formal 7/8, video and numeric agree; stage 4 1/2 (trial 3 passes 7.82 m downhill through rocks; trial 7 froze 40 s at the walk restart, bearing 0.55 rad, command [0.38,0.23,0.82]). stage-gate-v2 fails on training: stage-4 success .711 < .85, safety .067 > .03 (v4 rows 1750-2000). The turn step removed the freeze from 0.6-0.9 rad in formal rows (0% of 78) but moved it to 0.5-0.6 rad (97% of 2087 formal rows; training timeouts 0.6% -> 3.4%); heading-related timeouts are unchanged (8.1% -> 8.4%). Not a safety rollback: same-phase body-contact terminations fell (.071 -> .055).

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.22 m | 성공 | 5.0 s / 20.9 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 5.87 m | 성공 | 5.7 s / 27.9 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 5.37 m | 성공 | 5.2 s / 29.6 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 7.82 m | 성공 | 11.4 s / 48.9 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 1 | 7.70 m | 성공 | 7.8 s / 30.8 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 2 | 5.55 m | 성공 | 5.5 s / 26.4 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 3 | 5.16 m | 성공 | 5.0 s / 28.4 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 4 | 6.21 m | 실패 | - / 38.8 s | 없음 | 없음 | fail | mission-8.mp4 |

## 영상 관찰

- 미션 1: 1단계 5.22m(지형 v4), 목표 방위 +1.04rad. 제자리 회전 뒤 걸어 5.0초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 2: 2단계 5.87m. 잔돌 사이를 걸어 5.7초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 3: 3단계 5.37m. 돌밭 사면을 걸어 5.2초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 4: 4단계 7.82m. 돌이 많은 경사(피치 최대 약 23도)를 내려와 11.4초에 원 위에 멈췄다. 굽혀 내려앉아 유지했다. 몸체 중심은 원 중심에서 0.16m로 원 안이다. 화물을 보존했다.
- 미션 5: 1단계 7.70m, 목표가 뒤쪽(-2.50rad). 돌아서 걸어 7.8초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 6: 2단계 5.55m, 목표 방위 +1.02rad. 돌아서 걸어 5.5초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 7: 3단계 5.16m. 돌밭을 걸어 5.0초에 원 위에 멈췄다. 굽혀 내려앉고 유지했다. 화물을 보존했다.
- 미션 8: 4단계 6.21m, 목표 방위 -1.84rad. 돌아서 2.5m를 걸은 뒤 돌무더기 옆에서 방위가 0.64rad로 벌어져 제자리 회전 명령을 받았다. 0.55rad까지 돌아 보행 명령([0.38,0.23,0.82])으로 바뀐 7초부터 47초 시간 초과까지 세 발을 딛고 완전히 멈췄다. 넘어지지 않았고 화물을 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
