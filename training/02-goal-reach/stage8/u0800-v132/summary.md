# 02-goal-reach / stage8 / u0800-v132

- 과제·계약: goal-reach-v1 / goal-reach-v12 / 지형 mixed-natural-obstacles-v13
- 업데이트: 800 | 학습 버전: v132 (docs/trainlog #132 이후의 학습 방법)
- 정책 SHA-256: b3f99e7b8bcd9ac1… | 동결: 2026-11-05T14:01:39+09:00
- 심사 결정: **hold**

> Not promotable: validation 0.279/0.206 against 0.60/0.10 and one formal fall. Hold, not correct: trainlog 132 (stage-8 terrain curriculum, training batches only) was applied 147 updates ago and is at blend 0.5 (ground stage 7.5); its training success rose 0.146 -> 0.335-0.440 on the blended ground, and whether it carries to full stage 8 can only be judged once the blend reaches 1.0 (update ~990 at the latest). No falsification fired: validation stop 0.279 >= 0.268, safety 0.206 <= 0.224, training falls 0.08-0.10 <= 0.236. The other causes (H-F freezing on slopes, H-O leaving against the plan) have no check yet that separates them from H-B; a second correction now would mix the effects. Numeric recommends hold, video recommends correct (escape learning, anti-departure signal); the conductor records both as the next candidates.

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 6.18 m | 23.3 kg | 실패 | 7.5 s / 26.7 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 6.67 m | 18.3 kg | 성공 | 8.0 s / 33.7 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 7.40 m | 7.6 kg | 성공 | 8.0 s / 42.7 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 4 | 6.57 m | 22.8 kg | 실패 | 7.8 s / 43.0 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 5 | 7.56 m | 14.5 kg | 실패 | - / 54.9 s | 없음 | 없음 | fail | mission-5.mp4 |
| 6 | 6 | 5.76 m | 24.5 kg | 실패 | 12.0 s / 46.6 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 7 | 7.41 m | 14.2 kg | 실패 | 11.8 s / 64.9 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 8 | 6.43 m | 5.2 kg | 실패 | 25.1 s / 61.5 s | 없음 | 없음 | pass | mission-8.mp4 |
| 9 | 1 | 7.35 m | 18.5 kg | 성공 | 11.0 s / 31.4 s | 없음 | 없음 | pass | mission-9.mp4 |
| 10 | 2 | 7.82 m | 16.5 kg | 성공 | 8.4 s / 39.2 s | 없음 | 없음 | pass | mission-10.mp4 |
| 11 | 3 | 5.53 m | 14.9 kg | 성공 | 5.8 s / 32.4 s | 없음 | 없음 | pass | mission-11.mp4 |
| 12 | 4 | 5.31 m | 20.8 kg | 실패 | 5.8 s / 35.2 s | 없음 | 없음 | pass | mission-12.mp4 |
| 13 | 5 | 7.77 m | 11.3 kg | 성공 | 8.5 s / 56.4 s | 없음 | 없음 | pass | mission-13.mp4 |
| 14 | 6 | 5.13 m | 24.6 kg | 성공 | 7.4 s / 41.7 s | 없음 | 없음 | pass | mission-14.mp4 |
| 15 | 7 | 6.50 m | 7.1 kg | 실패 | - / 57.2 s | 있음 | 없음 | fail | mission-15.mp4 |
| 16 | 8 | 7.96 m | 19.4 kg | 실패 | - / 75.6 s | 없음 | 없음 | fail | mission-16.mp4 |

## 영상 관찰

- 미션 1: 원 위에서 정지. 화물은 받침 안. 접근, 험지, 제동 미확인
- 미션 2: 원 위에서 정지. 화물은 받침 안. 접근 미확인
- 미션 3: 원 위에서 정지. 화물은 받침 안. 접근 미확인
- 미션 4: 상자 벽 앞 패드에서 정지. 화물은 받침 오른쪽 끝. 접근 미확인
- 미션 5: 0~3 s 오른쪽 출발점에서 위쪽 능선으로 오름. 6 s부터 54.92 s까지 긴 경사판 위쪽 끝 옆의 능선 위에서 정지(6, 7, 20, 54.92 s 자세 같음). 목적지는 왼쪽 아래, 세로 판석 2장과 도랑 너머에 있음. 넘기, 우회, 물러서기 시도 없음. 넘어짐 없음, 화물은 받침 안. 뒤가 하늘이라 타일 가장자리 근처로 추정, 바깥 띠 여부 미확인
- 미션 6: 6 s 회색 판 오른쪽 끝 오르막에서 머리를 들고 왼쪽 앞다리를 높이 듦(미션 14와 같은 장소 형태). 이후 통과해 바위 사이 패드에서 정지. 화물은 받침 안
- 미션 7: 6 s 판석 줄 오른쪽 모래 경사를 머리를 들고 오름(타일 안). 10 s 패드 앞 경사 위. 정지는 패드 위. 바깥 띠 사용은 보이지 않음
- 미션 8: 출발 뒤 큰 판석 벽 오른쪽으로 우회. 5~18 s 벽 오른쪽 바위 경사를 머리를 들고 왼쪽 앞다리를 높이 든 자세로 천천히 오름. 12~15 s 측지 거리가 약간 늘어 잠깐 옆·뒤로 감. 21 s 목적지 위쪽 바위 지대에 있고, 24 s 패드 위, 26 s 하강. 넘어짐 없음, 화물은 받침 안. 바깥 띠는 화면상 보이지 않음(미확인). 제동은 1 s 간격이라 미확인
- 미션 9: 원 위에서 정지. 접근 미확인
- 미션 10: 원 위에서 정지. 접근 미확인
- 미션 11: 원 위에서 정지. 접근 미확인
- 미션 12: 판석 벽 뒤 패드에서 정지. 몸 대부분이 벽에 가려짐
- 미션 13: 원 위에서 정지. 화물은 받침 안
- 미션 14: 판석 옆 패드에서 정지. 화물은 받침 오른쪽 끝
- 미션 15: 0~2 s 바위 사이로 출발해 오른쪽 위로 감. 4~8.24 s 회색 평판(도랑 바닥 형태) 오른쪽 끝의 모래 오르막에서 머리를 들고 왼쪽 앞다리를 높이 든 자세로 고착(4, 5, 6, 7, 8, 8.24 s 위치 거의 같음). 영상은 8.24 s에서 끝나고 마지막 프레임은 서 있음. 쓰러짐, 몸통 접촉, 회복은 보이지 않음. 넘어짐 판정 뒤 5 s 녹화가 없음. 화물은 받침 안, 뒤쪽 모서리로 밀림
- 미션 16: 0 s 화면 아래 가운데의 좁은 모래 골짜기 출발점에서 목적지(화면 위)를 봄. 2~4 s 목적지 반대쪽인 오른쪽 아래로 이동. 5 s부터 75.56 s까지 화면 오른쪽 아래 가장자리에서 정지(8, 20, 50, 75.56 s 프레임이 같음). 몸 대부분이 화면 밖이라 자세, 지형, 넘어짐 여부를 판독 못 함. 장애물에는 들어가지 않음. 미니맵 흰 선은 5 s 뒤 로봇 왼쪽을 가리키나 로봇은 돌지 않음(미니맵 정의 미확인, 추정)

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
