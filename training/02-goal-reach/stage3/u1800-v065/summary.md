# 02-goal-reach / stage3 / u1800-v065

- 과제·계약: goal-reach-v1 / goal-reach-v3 / 지형 mixed-natural-obstacles-v5
- 업데이트: 1800 | 학습 버전: v065 (docs/trainlog #065 이후의 학습 방법)
- 정책 SHA-256: 37d09c61511042ba… | 동결: 2026-10-13T02:04:56+09:00
- 심사 결정: **maintain**

> goal-reach-v3 at stage-3 1800. Formal 2/6, video and numeric agree, no fall or cargo loss in the approach. Trials 2 and 5 stopped at 0.11 and 0.07 m (trial 2's scripted lowering did not fall but slid 0.08 m; diagnostic). The other four stood still at 0.20, 0.18-0.22, 0.27 and 0.30 m; trial 1 walked back in to 0.06 m and overshot. Training success per 50 updates rose .29 (1340-1640) -> .38 -> .42 -> .48 (1790-1800); stage-gate-v2 tail 1550-1800: success .361, safety .040, formal 2/6.

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 6.13 m | 8.7 kg | 실패 | - / 26.5 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 2 | 7.14 m | 5.3 kg | 실패 | - / 35.9 s | 없음 | 없음 | fail | mission-2.mp4 |
| 3 | 3 | 7.50 m | 14.8 kg | 성공 | 5.6 s / 43.2 s | 없음 | 없음 | pass | mission-3.mp4 |
| 4 | 1 | 6.07 m | 5.6 kg | 실패 | - / 26.3 s | 없음 | 없음 | fail | mission-4.mp4 |
| 5 | 2 | 7.92 m | 18.5 kg | 실패 | - / 39.6 s | 없음 | 없음 | fail | mission-5.mp4 |
| 6 | 3 | 7.42 m | 9.7 kg | 성공 | 5.4 s / 42.8 s | 없음 | 없음 | pass | mission-6.mp4 |

## 영상 관찰

- 미션 1: 1단계, 화물 8.7 kg. 장애물을 지나 원 근처에서 제동해 중심 0.2 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 2: 2단계, 화물 5.3 kg. 0.14 m에서 3.5초 섰다가 중심 쪽으로 다시 걸어 0.06 m까지 갔지만, 멈추지 못하고 0.18~0.22 m로 밀려나 섰다. 넘어짐 없음, 화물 보존.
- 미션 3: 3단계, 화물 14.8 kg. 5.56초에 중심 0.11 m에서 지지 정지했다. 하드코딩 하강은 넘어지지 않았지만 몸이 0.08 m 밀렸고 배 유지는 확인되지 않았다(진단).
- 미션 4: 1단계, 화물 5.6 kg. 장애물을 지나 원 근처에서 제동해 중심 0.3 m(노란 원 밖)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 5: 2단계, 화물 18.5 kg. 장애물을 지나 원 근처에서 제동해 중심 0.27 m(노란 원 밖)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 6: 3단계, 화물 9.7 kg. 5.42초에 중심 0.07 m에서 지지 정지했다. 하드코딩 하강은 진단상 실패(넘어짐)했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
