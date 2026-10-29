# 02-goal-reach / stage3 / u1400-v065

- 과제·계약: goal-reach-v1 / goal-reach-v3 / 지형 mixed-natural-obstacles-v5
- 업데이트: 1400 | 학습 버전: v065 (docs/trainlog #065 이후의 학습 방법)
- 정책 SHA-256: 97f1f0d1ae8e2e9e… | 동결: 2026-10-12T22:36:42+09:00
- 심사 결정: **maintain**

> First goal-reach-v3 sweep (model: overcome the terrain and stop; scripted belly hold diagnostic). Formal 2/6, video and numeric agree. Trials 4 and 5 stopped at 0.06 and 0.03 m (stop stance 0.28-0.29 m off nominal; the scripted lowering failed, diagnostic only). Trials 0, 1, 3 stood still inside the yellow circle at 0.13-0.17 m, outside the 0.12 m stop zone. Trial 2 (stage 3) caught its front on a box edge (pitch -25 deg, 2 feet) and stayed there 30 s, 4.3 m short. stage-gate-v2: training 1150-1400 success .224, safety .044, formal 2/6.

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 7.64 m | 16.8 kg | 실패 | - / 32.6 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 2 | 5.89 m | 13.1 kg | 실패 | - / 30.0 s | 없음 | 없음 | fail | mission-2.mp4 |
| 3 | 3 | 6.06 m | 18.9 kg | 실패 | - / 35.3 s | 없음 | 없음 | fail | mission-3.mp4 |
| 4 | 1 | 6.55 m | 15.4 kg | 실패 | - / 28.2 s | 없음 | 없음 | fail | mission-4.mp4 |
| 5 | 2 | 6.55 m | 15.6 kg | 성공 | 5.8 s / 33.1 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 3 | 7.23 m | 20.5 kg | 성공 | 6.4 s / 41.8 s | 없음 | 없음 | pass | mission-6.mp4 |

## 영상 관찰

- 미션 1: 1단계, 화물 16.8 kg. 원 근처에서 급제동해 중심 0.14 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 2: 2단계, 화물 13.1 kg. 원 근처에서 급제동해 중심 0.13 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 3: 3단계, 화물 18.9 kg. 출발 직후 옆의 상자 장애물 모서리에 앞몸을 올렸다가 피치 −25도, 발 2개 접지 상태로 걸렸다. 약 4초부터 35초까지 움직이지 못했다. 목적지까지 4.3 m 남았다. 화물 보존.
- 미션 4: 1단계, 화물 15.4 kg. 원 근처에서 급제동해 중심 0.17 m(노란 원 안)에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 5: 2단계, 화물 15.6 kg. 5.8초에 원 중심 0.06 m에서 지지 정지했다. 정지 자세의 평균 발 거리 0.29 m. 하드코딩 하강은 진단상 실패(넘어짐)했다. 모델 판정은 정지까지다.
- 미션 6: 3단계, 화물 20.5 kg. 6.4초에 원 중심 0.03 m에서 지지 정지했다. 정지 자세의 평균 발 거리 0.28 m. 하드코딩 하강은 진단상 실패(넘어짐)했다.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
