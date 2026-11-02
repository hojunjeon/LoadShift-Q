# 02-goal-reach / stage7 / u4800-v125

- 과제·계약: goal-reach-v1 / goal-reach-v12 / 지형 mixed-natural-obstacles-v13
- 업데이트: 4800 | 학습 버전: v125 (docs/trainlog #125 이후의 학습 방법)
- 정책 SHA-256: 7c38a9b422e446d3… | 동결: 2026-10-30T13:37:25+09:00
- 심사 결정: **correct**

> QH: numeric maintain (conditional: correct if validation falls exceed 0.10 or the start stall grows), video correct; all 14 trials agree (pass 11; fail 2 and 4 start stall, 10 fall and cargo loss at a trench, stage 4). Both rules fail: formal safety (trial 10), validation success 0.594 < 0.60, validation safety 0.103 > 0.10. The registered falsification of S1 holds: validation falls 0.098 >= 0.08. The deterministic validation has drifted for 1000 updates (success 0.663 -> 0.594, falls 0.068 -> 0.098, body contact 0.164 -> 0.230, heavy-cargo safety 0.109 -> 0.162) while the noisy training batch stayed flat (mission success 0.437 -> 0.435).

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 6.29 m | 19.0 kg | 실패 | 6.3 s / 27.2 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 7.77 m | 18.3 kg | 실패 | 7.7 s / 38.9 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 5.01 m | 14.9 kg | 실패 | - / 29.6 s | 없음 | 없음 | fail | mission-3.mp4 |
| 4 | 4 | 5.46 m | 13.8 kg | 성공 | 6.4 s / 36.2 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 5 | 5.31 m | 22.4 kg | 실패 | - / 39.2 s | 없음 | 없음 | fail | mission-5.mp4 |
| 6 | 6 | 7.04 m | 23.0 kg | 성공 | 8.7 s / 56.6 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 7 | 5.33 m | 8.9 kg | 실패 | 25.0 s / 47.3 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 1 | 7.39 m | 20.4 kg | 성공 | 6.4 s / 31.6 s | 없음 | 없음 | pass | mission-8.mp4 |
| 9 | 2 | 5.44 m | 11.9 kg | 실패 | 5.2 s / 27.8 s | 없음 | 없음 | pass | mission-9.mp4 |
| 10 | 3 | 7.09 m | 6.7 kg | 성공 | 5.7 s / 41.0 s | 없음 | 없음 | pass | mission-10.mp4 |
| 11 | 4 | 7.88 m | 6.3 kg | 실패 | - / 51.2 s | 있음 | 있음 | fail | mission-11.mp4 |
| 12 | 5 | 5.51 m | 21.5 kg | 성공 | 8.7 s / 40.5 s | 없음 | 없음 | pass | mission-12.mp4 |
| 13 | 6 | 7.45 m | 10.2 kg | 성공 | 11.0 s / 59.7 s | 없음 | 없음 | pass | mission-13.mp4 |
| 14 | 7 | 5.48 m | 22.6 kg | 성공 | 20.2 s / 48.5 s | 없음 | 없음 | pass | mission-14.mp4 |

## 영상 관찰

- 미션 1: 1단계. 평지, 장애물 없음. 휘젓기 없음. 6 s 원 위 감속, 12.2 s 배 바닥, 다리 바깥으로 퍼짐.
- 미션 2: 2단계. 5 s 낮은 판 띠를 걸어 넘음. 휘젓기 없음. 13.6 s 배 바닥, 앞다리 앞·바깥으로 퍼짐.
- 미션 3: 3단계. 0~29.5 s 출발 자리에서 위치 변화 없음. 다리 정지(휘젓기 아님). 장애물 판 너머로 목적지가 보임. 원에 가지 못함.
- 미션 4: 4단계. 판·벽 사이를 지나 판 왼쪽으로 우회. 7 s 원, 8.3 s 배 바닥, 오른 앞다리 앞으로 뻗음(비대칭).
- 미션 5: 5단계. 0~39 s 출발 자리에서 위치 변화 없음. 장애물 판 너머로 목적지가 보임. 원에 가지 못함.
- 미션 6: 6단계. 벽 사이 둔덕을 따라 바위 옆을 지남. 8 s 원 위 감속, 10.7 s 배 바닥, 다리 퍼짐.
- 미션 7: 7단계. 바위 많은 경사를 따라 감, 6~15 s 진척 작음(우회), 22 s 벽 옆. 24~25 s 원 위 감속. 26 s 이후 카메라가 지면 밑으로 들어가 정지·하강을 보지 못함(부분 판정).
- 미션 8: 1단계. 평지. 8.6 s 배 바닥, 앞다리 하나 앞으로 뻗음.
- 미션 9: 2단계. 판 띠를 넘음. 6 s 배 바닥, 왼 앞다리 대각선으로 뻗음.
- 미션 10: 3단계. 상자 장애물을 우회. 7.6 s 배 바닥, 앞다리 퍼짐.
- 미션 11: 4단계. 도랑을 건너다 5~7 s에 옆으로 넘어감. 8.9 s 뒤집혀 다리가 위로 향함, 노란 화물 상자가 받침 밖 땅에 떨어짐. 다시 일어나지 못함.
- 미션 12: 5단계. 4 s 판 띠를 걸어 넘음. 8 s 원 위 감속, 10.3 s 배 바닥, 앞다리 바깥으로 퍼짐.
- 미션 13: 6단계. 벽·판 왼쪽 바위밭으로 우회. 13 s 배 바닥, 앞다리 대각선(비대칭).
- 미션 14: 7단계. 세운 벽 옆 바위밭을 내려옴, 4 s 바위 사이. 19 s 감속, 21~22 s 배 바닥, 왼 앞다리 대각선(비대칭).

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
