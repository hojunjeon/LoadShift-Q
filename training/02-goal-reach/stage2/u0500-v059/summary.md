# 02-goal-reach / stage2 / u0500-v059

- 과제·계약: goal-reach-v1 / goal-reach-v1 / 지형 mixed-natural-obstacles-v5
- 업데이트: 500 | 학습 버전: v059 (docs/trainlog #059 이후의 학습 방법)
- 정책 SHA-256: fb5aa0ef1cdff68b… | 동결: 2026-10-12T01:44:29+09:00
- 심사 결정: **maintain**

> Goal-reach stage-2 500: formal 4/4 (stage 1 3.66 s and 3.50 s, stage 2 2.94 s and 3.86 s), video and numeric agree; in one stage-2 mission the robot ran over a box corner (pitch 24 deg) instead of detouring. stage-gate-v2 failed on training safety: tail 250-499 .117 > .03 (success .883). The failures are body contacts in the obstacle corridor; the rate fell from .687 (updates 0-49) to .059 (450-499), halving about every 100 updates. This is adaptation to the new terrain, not a collapse; no correction.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 6.41 m | 성공 | 3.7 s / 27.7 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 5.14 m | 성공 | 2.9 s / 26.4 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 1 | 6.53 m | 성공 | 3.5 s / 28.1 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 2 | 5.49 m | 성공 | 3.9 s / 28.1 s | 없음 | 없음 | pass | mission-4.mp4 |

## 영상 관찰

- 미션 1: 1단계 재시험 6.41m. 목표 쪽으로 곧게 달려 3.66초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽 끝까지 미끄러졌다(x 약 +0.16 m). 화물은 보존했다.
- 미션 2: 2단계 5.14m. 경로 옆에 상자(회색 판)가 있었다. 돌아가지 않고 2.2초 무렵 상자 모서리를 밟고 넘어가며 피치가 24도까지 들렸다. 2.94초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽 끝까지 미끄러졌다(x 약 +0.16 m). 화물은 보존했다.
- 미션 3: 1단계 재시험 6.53m. 목표 쪽으로 곧게 달려 3.50초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽 끝까지 미끄러졌다(x 약 +0.16 m). 화물은 보존했다.
- 미션 4: 2단계 5.49m. 출발점 옆 상자는 경로를 막지 않았다. 내리막(피치 약 −13도)을 달려 3.86초에 원 안에 섰다. 넘어짐은 없다. 멈출 때 화물이 받침 앞쪽 끝까지 미끄러졌다(x 약 +0.16 m). 화물은 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
