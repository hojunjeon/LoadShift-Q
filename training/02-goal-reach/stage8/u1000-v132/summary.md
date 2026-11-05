# 02-goal-reach / stage8 / u1000-v132

- 과제·계약: goal-reach-v1 / goal-reach-v12 / 지형 mixed-natural-obstacles-v13
- 업데이트: 1000 | 학습 버전: v132 (docs/trainlog #132 이후의 학습 방법)
- 정책 SHA-256: 6ea550fdc417848b… | 동결: 2026-11-05T21:57:25+09:00
- 심사 결정: **correct**

> Not promotable: validation 0.313/0.211 against 0.60/0.10 and one formal fall with cargo loss (trial 14, stage 7). Correct: the conductor found and both evaluators confirmed a training defect. The stage-7 onboard switch recorded distill.start 2001 in the stage-local count; the promotion to stage 8 restarted the count at 0 and distilling(completed, 2001) stayed true for updates 1-1001 (distill_beta 34.35 -> 17.68, teacher executed 1.0 in all 1002 logged updates, actor entropy fixed at -2.2885818). The frozen stage-7 teacher (interrupt_1433.pt) executed every action, the actor learned only by behaviour cloning and PPO trained the critic only. So stage-8 training statistics were the teacher's, and trainlog 129-132 never reached the actor. Trainlog 133 (commit 05596ff) ends any distillation recorded in another stage or past its window; run 126 resumed at 1002 from interrupt_1002.pt (sha 206ca8bc) and the first update logged distill_done, no distill_bc, critic_warmup 0 and a moving entropy (-2.2906). No other correction is stacked: 131/132 act on the actor for the first time and are judged at the 1200 validation.

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 7.81 m | 24.8 kg | 실패 | 10.1 s / 33.2 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 6.97 m | 21.7 kg | 성공 | 7.8 s / 35.1 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 5.83 m | 7.0 kg | 실패 | 13.5 s / 34.0 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 6.50 m | 18.2 kg | 성공 | 7.3 s / 42.6 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 5 | 7.71 m | 18.9 kg | 성공 | 9.6 s / 56.0 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 6 | 5.33 m | 7.0 kg | 성공 | 24.2 s / 43.3 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 7 | 5.05 m | 23.1 kg | 실패 | 13.7 s / 45.0 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 8 | 5.84 m | 10.3 kg | 실패 | - / 56.0 s | 없음 | 없음 | fail | mission-8.mp4 |
| 9 | 1 | 6.72 m | 7.7 kg | 성공 | 6.5 s / 28.9 s | 없음 | 없음 | pass | mission-9.mp4 |
| 10 | 2 | 7.66 m | 16.3 kg | 성공 | 9.3 s / 38.4 s | 없음 | 없음 | pass | mission-10.mp4 |
| 11 | 3 | 5.82 m | 9.5 kg | 실패 | 7.0 s / 34.0 s | 없음 | 없음 | pass | mission-11.mp4 |
| 12 | 4 | 7.04 m | 12.9 kg | 실패 | 9.0 s / 46.0 s | 없음 | 없음 | pass | mission-12.mp4 |
| 13 | 5 | 6.73 m | 14.7 kg | 실패 | 8.5 s / 49.1 s | 없음 | 없음 | pass | mission-13.mp4 |
| 14 | 6 | 5.98 m | 23.1 kg | 성공 | 14.6 s / 48.3 s | 없음 | 없음 | pass | mission-14.mp4 |
| 15 | 7 | 5.83 m | 17.2 kg | 실패 | - / 51.6 s | 있음 | 있음 | fail | mission-15.mp4 |
| 16 | 8 | 6.16 m | 22.9 kg | 실패 | 15.3 s / 58.9 s | 없음 | 없음 | pass | mission-16.mp4 |

## 영상 관찰

- 미션 1: 패드 위 원에서 정지, 넘어짐·화물 이탈 없음. 마지막 프레임(16.04 s) HUD lower, belly hold not yet. 앞다리 둘이 몸 폭 밖으로 앞·옆으로 뻗음, 몸 수평. 화물은 받침 안 뒤쪽
- 미션 2: 패드 위 원에서 정지. 9.36 s HUD hold, not yet. 앞다리 왼쪽은 옆, 오른쪽은 앞으로 뻗음, 몸 수평. 화물 받침 안 앞쪽
- 미션 3: 패드 위 원에서 정지. 19.44 s HUD lower, not yet. 앞다리 둘 몸 폭 밖으로 뻗음, 몸 수평. 화물 받침 안
- 미션 4: 판석 벽 앞 패드에서 정지. 8.96 s HUD done, belly hold verified. 몸 낮음, 앞다리 몸 밖으로 뻗음, 몸 수평. 화물 받침 안
- 미션 5: 6 s 판석 벽 오른쪽 바위 지대에서 벽을 오른쪽으로 우회 중. 11.76 s 패드 위 hold, not yet. 다리 몸 밖으로 퍼짐, 몸 수평. 화물 받침 안
- 미션 6: 12 s 출발 근처 타일 아래 가장자리(빈 공간 근접)에서 걸음. 20 s 벽 오른쪽 바위 경사를 오름. 26.6 s 벽과 바위 사이 패드에서 hold, not yet. 앞다리 퍼짐, 몸 수평. 화물 받침 안
- 미션 7: 5 s 타일 가장자리 옆 긴 회색 둔덕 위를 걸음. 10 s 벽 오른쪽 끝 모래 경사(빈 공간 약 1 m 옆)를 오름. 14 s 패드 위 정리, 19.68 s lower, not yet. 다리 퍼짐, 몸 수평. 화물 받침 안. 미션 14와 같은 벽 끝 돌아가기 경로
- 미션 8: 0~3 s 위쪽 상자 구조물 왼쪽으로 내려감. 4 s부터 상자 벽과 S자 둔덕·바위 사이 좁은 틈에 몸이 옆으로 기운 채(HUD roll 약 -24) 끼어 55.96 s까지 같은 자세. 물러서기·재시도 없음. 넘어짐 없음, 화물 받침 안 앞쪽 모서리. 직선 거리(HUD goal)는 5.84→4.33 m로 줄었고 측지 거리만 9.55→13.6 m로 늘어 목적지 반대쪽 이탈이 아니라 측지상 막힌 골로 들어간 형태. 타일 안쪽이며 바깥 띠 아님
- 미션 9: 패드 위 원에서 정지. 8.44 s hold, not yet. 다리 퍼짐, 몸 수평. 화물 받침 안
- 미션 10: 패드 위 원에서 정지. 11 s hold, not yet. 앞다리 몸 밖, 몸 수평. 화물 받침 안
- 미션 11: 패드 위 원에서 정지. 13 s lower, not yet. 앞다리 둘 앞·옆으로 넓게 뻗음. 화물 받침 안
- 미션 12: 패드 위 원에서 정지. 14.92 s lower, not yet. 다리 퍼짐, 몸 수평. 화물 받침 안
- 미션 13: 바위와 판석 사이 패드에서 정지. 14.48 s lower, not yet. 다리 퍼짐, 몸 수평. 화물 받침 안
- 미션 14: 6 s 벽·S자 둔덕 오른쪽 모래 경사(타일 가장자리에서 약 2 m)로 우회. 16.36 s 벽 뒤 패드에서 hold, not yet. 다리는 벽에 가려 미확인. 화물 받침 안
- 미션 15: 0~2 s 벽 밑을 따라 오른쪽(벽 끝 방향)으로 이동. 3 s 벽 밑 회색 턱을 비스듬히 오름(HUD pitch 32.9). 4 s 턱 아래 끝, 타일 가장자리 근처 모래 경사에서 옆으로 뒤집힘(다리가 위를 향함, HUD roll 78.8). 5 s 다시 일어섬, 노란 화물이 땅에 떨어짐(5, 6, 8.24 s 화물이 땅 위). 이후 화물 없이 목적지 쪽으로 걸음. 넘어짐 뒤 5 s 녹화 있음(8.24 s까지). 3~4 s 사이 동작은 프레임 없음
- 미션 16: 0 s 왼쪽 고지에서 출발. 2~6 s 목적지 반대쪽 아래 타일 가장자리 부근(빈 공간 1~2 m)으로 내려감(HUD 측지 7.60→13.43 m). 8~10 s 두 판석 벽 아래 끝과 회색 둔덕의 낮은 끝을 넘음. 10~14 s 바위 능선을 올라 패드. 15 s brake, 16 s lower. 21.2 s lower, not yet. 정지 자세: 왼쪽 앞다리 앞·옆으로 길게 뻗음, 오른쪽 앞다리 옆으로 뻗음, 몸 수평. 화물 받침 안 뒤 왼쪽 모서리. 넘어짐 없음

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
