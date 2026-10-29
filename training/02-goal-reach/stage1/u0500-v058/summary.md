# 02-goal-reach / stage1 / u0500-v058

- 과제·계약: goal-reach-v1 / goal-reach-v1 / 지형 mixed-natural-obstacles-v5
- 업데이트: 500 | 학습 버전: v058 (docs/trainlog #058 이후의 학습 방법)
- 정책 SHA-256: f762638e17beb699… | 동결: 2026-10-11T06:09:40+09:00
- 심사 결정: **maintain**

> Goal-reach stage-1 500 (alpha 0 in the exam, .70 in training): both formal missions failed, video and numeric agree. With a zero command the policy folded its legs, lowered the belly to .06 and -.01 m and stayed at the start. Training at alpha .95-.70 arrived in .93 of missions and kept most of its speed as alpha fell, so the goal inputs are taking over, but not yet enough to walk without the command. This is the expected state halfway through the scaffold; no collapse.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.31 m | 실패 | - / 23.3 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 1 | 7.02 m | 실패 | - / 30.1 s | 없음 | 없음 | fail | mission-2.mp4 |

## 영상 관찰

- 미션 1: 1단계 5.31m. 출발 코너에서 약 3초 안에 다리를 접어 배 간격을 0.21m에서 0.06m로 낮췄다(피치 -12도). 23.3초 제한까지 제자리에 머물렀다. 측지 거리 5.57m에서 5.55m. 넘어짐·화물 손실은 없다.
- 미션 2: 1단계 7.02m. 출발 코너에서 약 5초 안에 다리를 접어 배 간격을 0.11m에서 -0.01m로 낮췄다. 30.1초 제한까지 제자리에 머물렀다. 측지 거리 7.53m에서 7.37m. 넘어짐·화물 손실은 없다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
