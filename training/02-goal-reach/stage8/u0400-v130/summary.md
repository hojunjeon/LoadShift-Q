# 02-goal-reach / stage8 / u0400-v130

- 과제·계약: goal-reach-v1 / goal-reach-v12 / 지형 mixed-natural-obstacles-v13
- 업데이트: 400 | 학습 버전: v130 (docs/trainlog #130 이후의 학습 방법)
- 정책 SHA-256: f9b010d0b4eb078c… | 동결: 2026-11-04T08:49:59+09:00
- 심사 결정: **correct**

> Both evaluators recommend correct; numeric and video verdicts agree on all 16 missions. Trainlog 130 falsification (1) fired: off-tile validation falls 723 -> 719, past 2.6 m 155 -> 184, off-tile time 0.438 -> 0.407. Learning stagnated (training success 0.11-0.16 over 250 updates; stuck end 0.457 vs 0.251 at stage 7). Training and validation ended at any body contact over 1 N with -200 while a formal mission (user 2026-10-20) recovers: 29 of 65 formal stage-7/8 missions with a contact passed (45 %). The validation success is therefore measured under a stricter rule than the formal one, and the policy is taught that a bump on a ledge is a fall.

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.85 m | 24.9 kg | 실패 | 7.9 s / 25.4 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 6.10 m | 7.8 kg | 성공 | 6.1 s / 31.0 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 7.25 m | 12.0 kg | 실패 | 8.2 s / 41.9 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 5.77 m | 22.9 kg | 실패 | 6.9 s / 38.1 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 5 | 7.85 m | 7.8 kg | 실패 | 8.9 s / 57.0 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 6 | 5.39 m | 13.9 kg | 실패 | - / 43.8 s | 없음 | 없음 | fail | mission-6.mp4 |
| 7 | 7 | 7.13 m | 12.5 kg | 실패 | 17.7 s / 62.6 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 8 | 7.36 m | 16.5 kg | 실패 | - / 70.1 s | 있음 | 있음 | fail | mission-8.mp4 |
| 9 | 1 | 6.86 m | 9.9 kg | 성공 | 6.3 s / 29.4 s | 없음 | 없음 | pass | mission-9.mp4 |
| 10 | 2 | 7.23 m | 22.6 kg | 성공 | 8.4 s / 36.3 s | 없음 | 없음 | pass | mission-10.mp4 |
| 11 | 3 | 5.61 m | 18.6 kg | 성공 | 6.1 s / 32.9 s | 없음 | 없음 | pass | mission-11.mp4 |
| 12 | 4 | 6.11 m | 21.0 kg | 실패 | - / 40.2 s | 없음 | 없음 | fail | mission-12.mp4 |
| 13 | 5 | 7.73 m | 21.1 kg | 실패 | 12.3 s / 56.1 s | 없음 | 없음 | pass | mission-13.mp4 |
| 14 | 6 | 7.25 m | 8.5 kg | 실패 | 12.2 s / 58.2 s | 없음 | 없음 | pass | mission-14.mp4 |
| 15 | 7 | 7.17 m | 20.2 kg | 실패 | - / 63.0 s | 없음 | 없음 | fail | mission-15.mp4 |
| 16 | 8 | 5.66 m | 19.6 kg | 성공 | 9.9 s / 54.4 s | 없음 | 없음 | pass | mission-16.mp4 |

## 영상 관찰

- 미션 1: 원 안에 수평으로 정지했다. 하강 중 다리가 퍼졌다. 주행 구간은 보지 못했다.
- 미션 2: 원 위에 수평으로 정지했다. 앞다리가 앞으로 뻗었다.
- 미션 3: 원 안에 수평으로 정지했다. 다리가 퍼졌다.
- 미션 4: 원 안에 수평으로 정지했다.
- 미션 5: 원 안에 수평으로 정지했다. 다리가 퍼졌다.
- 미션 6: 약 4 s에 높은 벽 윗단에 걸렸다. 43.7 s까지 정지했다.
- 미션 7: 원 경계 근처, 원이 몸 앞 절반 아래에 있다. 수평이다.
- 미션 8: 출발 코너 능선에서 목적지 반대쪽으로 걸었다. 약 20.5 s에 지형 끝을 넘어 월드 밖으로 떨어졌다.
- 미션 9: 원 위에 수평으로 정지했다.
- 미션 10: 원 위에 수평으로 정지했다.
- 미션 11: 원 위에 섰다. 다리가 몸 밑에 수직으로 있다.
- 미션 12: 약 4 s에 낮은 콘크리트 턱 앞에 도착했다. 40.2 s까지 정지했다.
- 미션 13: 벽을 왼쪽으로 우회했다. 원 안에 수평으로 정지했다.
- 미션 14: 원 안에 섰다. 다리가 몸 밑에 있다.
- 미션 15: 2 s부터 62.9 s까지 출발점 근처 경사에서 정지했다.
- 미션 16: 벽 끝 아래 경사로 우회했다. 7~8 s에 크게 기울었다가 회복했다. 10 s에 원 안에 수평으로 섰다. 11 s 이후 카메라가 지형에 가려 보지 못했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
