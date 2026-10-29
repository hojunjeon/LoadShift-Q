# 02-goal-reach / stage1 / u2500-v058

- 과제·계약: goal-reach-v1 / goal-reach-v1 / 지형 mixed-natural-obstacles-v5
- 업데이트: 2500 | 학습 버전: v058 (docs/trainlog #058 이후의 학습 방법)
- 정책 SHA-256: 12fdc9125ab094c7… | 동결: 2026-10-11T20:58:33+09:00
- 심사 결정: **promote**

> Goal-reach stage-1 2500: both formal missions arrived (2.72 s and 2.82 s), video and numeric agree, no fall or cargo loss in transport. stage-gate-v2 passed on the exact tail 2250-2499 (307404 missions, success .993, safety .0068). The 1000 turning failure is gone. Open risks carried to stage 2: speed keeps rising (formal mean 2.2-2.5 m/s, flying trot), the cargo slides to the tray front when stopping, and obstacles start at stage 2.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.93 m | 성공 | 2.7 s / 25.7 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 1 | 7.06 m | 성공 | 2.8 s / 30.2 s | 없음 | 없음 | pass | mission-2.mp4 |

## 영상 관찰

- 미션 1: 1단계 5.93m. 출발 직후 목표 쪽으로 방향을 잡고 공중 단계가 있는 트롯으로 달려 2.72초에 원 안에 섰다(평균 약 2.2 m/s). 넘어짐·화물 손실은 없다. 멈출 때 화물이 받침 앞쪽 끝까지 미끄러졌다(x −0.17→+0.16 m). 도착 뒤 하드코딩 도킹 중 몸이 29~36도 기울었다(진단, 운송 판정과 별개).
- 미션 2: 1단계 7.06m. 오른쪽 앞 목표로 비스듬히 달려 2.82초에 원 안에 섰다(평균 약 2.5 m/s). 넘어짐·화물 손실은 없다. 멈출 때 화물이 받침 앞쪽 끝까지 미끄러졌다(x +0.17 m). 도킹 하강은 크게 기울지 않았다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
