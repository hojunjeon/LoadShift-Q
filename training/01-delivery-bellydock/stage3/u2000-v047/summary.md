# 01-delivery-bellydock / stage3 / u2000-v047

- 과제·계약: delivery49-bellydock-v2 / belly-near-ground-v5-video-calibrated-stop / 지형 -
- 업데이트: 2000 | 학습 버전: v047 (docs/trainlog #047 이후의 학습 방법)
- 정책 SHA-256: 34e4b12e82b67317… | 동결: 2026-10-08T06:13:56+09:00
- 심사 결정: **promote**

> 2000 policy: formal 6/6 (5 agree_pass, trial 0 video pass with a 0.98 s rejudged hold = one 20 ms step; recorded evaluator passed). stage-gate-v2 passed: stage-3 training success .911 over 58,811 missions, safety .019; stage 1 .994. All six batches after the 1514 withdrawal recovered (rear-heading .83-.96). Promoted to stage 4 from interrupt_2012.pt.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 6.77 m | 성공 | 6.2 s / 27.1 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 5.95 m | 성공 | 5.9 s / 28.3 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 7.53 m | 성공 | 17.2 s / 41.4 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 1 | 5.12 m | 성공 | 4.8 s / 20.5 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 2 | 5.77 m | 성공 | 5.0 s / 27.4 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 3 | 5.22 m | 성공 | 13.7 s / 28.7 s | 없음 | 없음 | pass | mission-6.mp4 |

## 영상 관찰

- 미션 1: 1단계 6.77m. 코너에서 원까지 걸어 4발 지지로 멈췄다. 다리를 굽혀 낮췄다. 하강 단계가 약 6.3~15초로 길었다. pitch 약 10도로 낮은 자세를 유지했다. 화물을 보존했다.
- 미션 2: 2단계 5.95m. 제자리에서 돌아선 뒤 돌 사이를 걸어 원 위에 멈췄다. 굽힘과 낮은 자세 유지가 이어졌다. 화물을 보존했다.
- 미션 3: 3단계 7.53m, 목표가 뒤쪽(-2.32rad)이었다. 출발 코너 경사(roll -16도)에서 약 9초 동안 천천히 돌아섰다. 그 뒤 돌밭을 걸어 17.2초에 원 위에 멈췄다. 굽힘과 유지가 이어졌다. 낙상과 화물 이탈은 없다.
- 미션 4: 1단계 5.12m. 직선으로 걸어 원 위에 멈췄다. 다리를 굽혀 낮추고 유지했다. 화물을 보존했다.
- 미션 5: 2단계 5.77m. 경사 아래로 걸어 원 위에 멈췄다. 정지 후 굽힘과 낮은 자세 유지가 보인다. 화물을 보존했다.
- 미션 6: 3단계 5.22m, 목표가 뒤쪽(+1.88rad)이었다. 돌 사이에서 돌아서는 동안 pitch가 -18.6도까지 흔들렸다. 넘어지지 않고 걸어 13.7초에 원 위에 멈췄다. 굽힘과 유지가 이어졌다. 화물을 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
