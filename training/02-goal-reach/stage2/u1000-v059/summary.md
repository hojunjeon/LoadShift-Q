# 02-goal-reach / stage2 / u1000-v059

- 과제·계약: goal-reach-v1 / goal-reach-v1 / 지형 mixed-natural-obstacles-v5
- 업데이트: 1000 | 학습 버전: v059 (docs/trainlog #059 이후의 학습 방법)
- 정책 SHA-256: 0bba60dc17b61d1d… | 동결: 2026-10-12T05:29:29+09:00
- 심사 결정: **promote**

> Goal-reach stage-2 1000: formal 4/4 (stage 1 3.10 s and 3.60 s, stage 2 2.94 s and 3.08 s), video and numeric agree; a stage-2 mission now detoured a box. stage-gate-v2 passed on the exact tail 750-999 (315876 missions, success .976, safety .0239). Watch: the safety rate stopped falling at .022-.027 while speed keeps rising (1.57 to 1.78 m/s).

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 6.59 m | 성공 | 3.1 s / 28.4 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 5.20 m | 성공 | 2.9 s / 26.7 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 1 | 7.31 m | 성공 | 3.6 s / 31.2 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 2 | 6.41 m | 성공 | 3.1 s / 32.4 s | 없음 | 없음 | pass | mission-4.mp4 |

## 영상 관찰

- 미션 1: 1단계 재시험 6.59m. 0.9초 무렵 피치가 −20도까지 숙여지는 달리기 자세로 목표 쪽으로 가서 3.10초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽으로 미끄러졌다. 화물은 보존했다.
- 미션 2: 2단계 5.20m. 출발점과 목표 사이 왼쪽에 상자가 있었다. 상자를 넘지 않고 오른쪽으로 돌아가(경로 1.17배) 2.94초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽으로 미끄러졌다. 화물은 보존했다.
- 미션 3: 1단계 재시험 7.31m. 목표 쪽으로 달려 3.60초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽으로 미끄러졌다. 화물은 보존했다.
- 미션 4: 2단계 6.41m. 출발점 옆 상자 곁을 지나 목표로 달려 3.08초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽으로 미끄러졌다. 화물은 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
