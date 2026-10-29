# 02-goal-reach / stage3 / u2200-v065

- 과제·계약: goal-reach-v1 / goal-reach-v3 / 지형 mixed-natural-obstacles-v5
- 업데이트: 2200 | 학습 버전: v065 (docs/trainlog #065 이후의 학습 방법)
- 정책 SHA-256: b49857b54624d288… | 동결: 2026-10-13T05:20:26+09:00
- 심사 결정: **maintain**

> goal-reach-v3 at stage-3 2200. Formal 3/6, video and numeric agree, no fall or cargo loss. Stage-1/2 missions 0, 3, 4 stopped (0.05, 0.07, 0.02 m); missions 1, 2, 5 stood still at 0.15-0.16 m. The scripted lowering did not fall in any of the 3 (clearance 0.11-0.14 m, drift 0.17-0.21 m; diagnostic). stage-gate-v2 tail 1950-2200: stage 3 success .479, safety .031; stage 2 success .512; formal 3/6, current stage 0/2.

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 7.15 m | 5.5 kg | 성공 | 4.8 s / 30.6 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 5.94 m | 8.8 kg | 실패 | - / 30.2 s | 없음 | 없음 | fail | mission-2.mp4 |
| 3 | 3 | 5.40 m | 20.5 kg | 실패 | - / 31.7 s | 없음 | 없음 | fail | mission-3.mp4 |
| 4 | 1 | 6.05 m | 6.8 kg | 성공 | 4.5 s / 26.2 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 2 | 6.63 m | 15.2 kg | 성공 | 6.1 s / 33.5 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 3 | 7.84 m | 15.8 kg | 실패 | - / 45.1 s | 없음 | 없음 | fail | mission-6.mp4 |

## 영상 관찰

- 미션 1: 1단계, 화물 5.5 kg. 4.82초에 중심 0.05 m에서 지지 정지했다. 하드코딩 하강은 넘어지지 않았지만 몸이 0.21 m 밀렸고 배 유지는 확인되지 않았다(진단).
- 미션 2: 2단계, 화물 8.8 kg. 원 근처에서 제동해 중심 0.16 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 3: 3단계, 화물 20.5 kg. 원 근처에서 제동해 중심 0.16 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 4: 1단계, 화물 6.8 kg. 4.5초에 중심 0.07 m에서 지지 정지했다. 하드코딩 하강은 넘어지지 않았지만 몸이 0.17 m 밀렸고 배 유지는 확인되지 않았다(진단).
- 미션 5: 2단계, 화물 15.3 kg. 6.14초에 중심 0.02 m에서 지지 정지했다. 하드코딩 하강은 넘어지지 않았지만 몸이 0.17 m 밀렸고 배 유지는 확인되지 않았다(진단).
- 미션 6: 3단계, 화물 15.8 kg. 원 근처에서 제동해 중심 0.15 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
