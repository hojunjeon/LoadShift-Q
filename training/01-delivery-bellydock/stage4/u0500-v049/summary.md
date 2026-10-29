# 01-delivery-bellydock / stage4 / u0500-v049

- 과제·계약: delivery49-bellydock-v2 / belly-near-ground-v5-video-calibrated-stop / 지형 -
- 업데이트: 500 | 학습 버전: v049 (docs/trainlog #049 이후의 학습 방법)
- 정책 SHA-256: 318246f1dd03e58d… | 동결: 2026-10-08T11:44:14+09:00
- 심사 결정: **maintain**

> Stage-4 500: formal 5/8 (video and numbers agree). Both stage-4 missions stalled after turning (heading error ~0.7rad, taper command not executed); stage-1 trial 0 arrived 7-8cm from the centre and never lowered (0.075m brake-radius deadlock). stage-gate-v2 fails: stage-4 training success .723, safety .087, current stage 0/2. Stage 4 has ~286 effective policy updates; the per-tile route + random yaw change (138) is judged at 1138. No new command/reward correction overlaps it now.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 7.62 m | 실패 | - / 30.5 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 2 | 5.42 m | 성공 | 5.2 s / 25.8 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 7.98 m | 성공 | 17.0 s / 43.9 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 7.65 m | 실패 | - / 47.8 s | 없음 | 없음 | fail | mission-4.mp4 |
| 5 | 1 | 6.09 m | 성공 | 5.7 s / 24.4 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 2 | 5.97 m | 성공 | 6.3 s / 28.4 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 3 | 7.33 m | 성공 | 8.2 s / 40.3 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 4 | 5.63 m | 실패 | - / 35.2 s | 없음 | 없음 | fail | mission-8.mp4 |

## 영상 관찰

- 미션 1: 1단계 7.62m. 목표가 뒤쪽(-2.53rad)이었다. 빠르게 돌아서 약 1.5m/s로 걸어 9초에 원 위에 도착했다. 그 뒤 목표 중심에서 7~8cm 떨어진 곳에 4발로 선 채 30초 동안 다리를 굽히지 않았다. 낙상과 화물 이탈은 없다.
- 미션 2: 2단계 5.42m. 걸어 원 위에 멈췄다. 다리를 굽혀 낮은 자세를 유지했다. 화물을 보존했다.
- 미션 3: 3단계 7.98m. 목표가 뒤쪽(-2.42rad)이었다. 출발 코너에서 약 10초 동안 천천히 돌아선 뒤 돌밭을 걸어 17초에 원 위에 멈췄다. 굽힘과 유지가 이어졌다. 화물을 보존했다.
- 미션 4: 4단계 7.65m. 목표가 뒤쪽(-2.28rad)이었다. 3초 동안 거의 돌아선 뒤 출발 코너 근처 돌 사이에서 53초 끝까지 제자리걸음만 했다. 0.9m만 이동했다. 낙상과 화물 이탈은 없다.
- 미션 5: 1단계 6.09m. 직선으로 걸어 원 위에 멈췄다. 굽힘과 유지가 이어졌다. 화물을 보존했다.
- 미션 6: 2단계 5.97m. 내리막을 걸어 원 위에 멈췄다. 굽힘과 낮은 자세 유지가 보인다. 화물을 보존했다.
- 미션 7: 3단계 7.33m. 출발 직후 돌아서 돌 사이를 걸어 8초에 원 위에 멈췄다. 굽힘과 유지가 이어졌다. 화물을 보존했다.
- 미션 8: 4단계 5.63m. 목표가 뒤쪽(+2.15rad)이었다. 3초 동안 1.45rad 돌아선 뒤 출발 코너에서 44초 끝까지 4발로 서서 움직이지 않았다. 낙상과 화물 이탈은 없다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
