# 02-goal-reach / stage1 / u1000-v058

- 과제·계약: goal-reach-v1 / goal-reach-v1 / 지형 mixed-natural-obstacles-v5
- 업데이트: 1000 | 학습 버전: v058 (docs/trainlog #058 이후의 학습 방법)
- 정책 SHA-256: daae4f6328d4ea71… | 동결: 2026-10-11T09:40:59+09:00
- 심사 결정: **maintain**

> Goal-reach stage-1 1000 (alpha 0 in the exam, .20 in training): both formal missions failed, video and numeric agree. Without the command the policy now walks to the goal in a clean trot, but it cannot yet turn toward side and rear goals: trial 0 stopped with the goal at its side, trial 1 rolled over in a sideways lunge. Training kept .91-.98 arrival as alpha fell to .2 and sped up, so the goal inputs have taken over translation. Alpha reaches 0 at 1200; turning is then trained only through the goal inputs. No collapse, safety .013 (< .03). No training change.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 7.86 m | 실패 | - / 33.4 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 1 | 7.73 m | 실패 | - / 32.9 s | 있음 | 없음 | fail | mission-2.mp4 |

## 영상 관찰

- 미션 1: 1단계 7.86m. 대각선 트롯(발당 약 2.1 Hz, 0.75~0.9 m/s)으로 목표를 향해 걸어 9.7초에 측지 1.70m까지 갔다. 목표가 왼쪽 옆에 오자 멈췄고, 이후 천천히 앞으로 걸어 목표에서 멀어졌다(33.4초 측지 4.61m). 오른쪽 앞발이 공중 이동 중에 지면을 짧게 두드렸다. 넘어짐·화물 손실은 없다.
- 미션 2: 1단계 7.73m. 목표가 뒤쪽(방위 136도)에 있었다. 시계 방향으로 돌아 목표를 오른쪽 뒤에 두고 4~7초 동안 거의 서 있었다. 7.5초부터 옆으로 1.3 m/s로 급히 움직였고 8.0초에 롤 46도로 넘어져 종료됐다. 프레임은 7.76초(롤 17도)까지이고 넘어짐 순간은 시계열로 확인했다. 화물은 보존했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
