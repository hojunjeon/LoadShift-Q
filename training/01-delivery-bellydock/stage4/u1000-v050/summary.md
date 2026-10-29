# 01-delivery-bellydock / stage4 / u1000-v050

- 과제·계약: delivery49-bellydock-v2 / belly-near-ground-v5-video-calibrated-stop / 지형 -
- 업데이트: 1000 | 학습 버전: v050 (docs/trainlog #050 이후의 학습 방법)
- 정책 SHA-256: ee77408bafc320c9… | 동결: 2026-10-08T17:19:37+09:00
- 심사 결정: **maintain**

> Stage-4 1000: formal 7/8 calibrated (both stage-4 missions pass; trial 4 lenient pass: crouched 24 s at roll 10.9 deg; trial 5 failed mission: belly touchdown 0.178 m/s ended the episode before the hold). stage-gate-v2 fails on training: stage-4 success .750, safety .051 (51,943 missions in 718-1000). Safety fell from .079 (500) so the registered check passed. Largest failure is the turn-to-walk taper freeze (9.5%), not falls.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 7.44 m | 성공 | 7.7 s / 29.8 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 5.76 m | 성공 | 6.1 s / 27.3 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 5.01 m | 성공 | 5.7 s / 27.6 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 5.29 m | 성공 | 7.4 s / 33.1 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 1 | 5.76 m | 실패 | 5.8 s / 23.1 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 2 | 6.92 m | 실패 | 10.2 s / 32.9 s | 있음 | 없음 | fail | mission-6.mp4 |
| 7 | 3 | 7.44 m | 성공 | 8.1 s / 40.9 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 4 | 5.75 m | 성공 | 7.2 s / 36.0 s | 없음 | 없음 | pass | mission-8.mp4 |

## 영상 관찰

- 미션 1: 1단계 7.44m, 목표가 뒤쪽(-2.40rad). 돌아서 걸어 원 위에 멈췄다. 굽힘과 유지가 이어졌다. 화물을 보존했다.
- 미션 2: 2단계 5.76m. 걸어 원 위에 멈췄다. 굽혀 낮은 자세를 유지했다. 화물을 보존했다.
- 미션 3: 3단계 5.01m, 목표 방향 +1.62rad. 돌 사이로 걸어 원 위에 멈췄다. 굽힘과 유지가 이어졌다. 화물을 보존했다.
- 미션 4: 4단계 5.29m. 돌밭을 걸어 7.4초에 원 위에 멈췄다. 다리를 굽혀 낮추고 유지했다. 화물을 보존했다.
- 미션 5: 1단계 5.76m. 원 위에 멈춘 뒤 다리를 완전히 굽혀 배를 지면 5.5cm까지 낮췄다. 그 자세로 24초 동안 움직이지 않고 안정적으로 머물렀다. 몸체 롤은 약 10.9도다. 화물을 보존했다.
- 미션 6: 2단계 6.92m, 목표가 뒤쪽(-2.61rad). 돌아서 걸어 원 위에 멈췄다. 다리를 굽혀 천천히 내려앉다가 배가 패드에 닿는 순간 평가가 끝났다. 넘어지지 않았고 화물은 상자 안에 있다. 1초 유지는 영상에 없다.
- 미션 7: 3단계 7.44m, 목표가 뒤쪽(-2.31rad). 돌아서 돌밭을 걸어 원 위에 멈췄다. 굽힘과 유지가 이어졌다. 화물을 보존했다.
- 미션 8: 4단계 5.75m. 높은 코너에서 가파른 내리막(피치 최대 약 23도)을 걸어 원 위에 멈췄다. 굽혀 낮추고 유지했다. 화물을 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
