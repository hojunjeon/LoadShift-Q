# 02-goal-reach / stage3 / u1000-v062

- 과제·계약: goal-reach-v1 / goal-reach-v2 / 지형 mixed-natural-obstacles-v5
- 업데이트: 1000 | 학습 버전: v062 (docs/trainlog #062 이후의 학습 방법)
- 정책 SHA-256: c31c65d70e5535fa… | 동결: 2026-10-12T17:28:36+09:00
- 심사 결정: **maintain-and-correct**

> First formal sweep under goal-reach-v2 (user 2026-10-12: stable stop, scripted belly lowering, 1 s hold). Formal 0/6, video and numeric agree. Trials 0, 3, 5 qualified the supported stop (deterministic policy, 4 feet) but the scripted lowering failed: within 0.16 s of its start the body speed rose from 0.03 to 0.4-0.6 m/s, then tipping (trial 0) or trunk contact (trial 3 front contact at pitch -13.8 deg, trial 5 drop with 8947 N). Cause: docking_targets starts from the measured joint angles, which drops the PD offset that carried the body weight. Trials 1, 2, 4 stood still (4 feet, 0.001 m/s) inside the 0.25 m circle at 0.14-0.16 m, outside the 0.12 m stop zone, so no lowering. Training: 0 qualified stops from 699 to 1000 although the deterministic policy stands; action std 0.5 breaks the instantaneous 0.05 m/s clause (hypothesis 1 confirmed by this sweep).

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 5.16 m | 13.8 kg | 실패 | 7.9 s / 22.6 s | 없음 | 없음 | fail | mission-1.mp4 |
| 2 | 2 | 7.01 m | 9.4 kg | 실패 | - / 35.3 s | 없음 | 없음 | fail | mission-2.mp4 |
| 3 | 3 | 5.67 m | 9.5 kg | 실패 | - / 33.2 s | 없음 | 없음 | fail | mission-3.mp4 |
| 4 | 1 | 6.66 m | 7.0 kg | 실패 | 5.7 s / 28.7 s | 없음 | 없음 | fail | mission-4.mp4 |
| 5 | 2 | 7.44 m | 9.1 kg | 실패 | - / 37.3 s | 없음 | 없음 | fail | mission-5.mp4 |
| 6 | 3 | 7.94 m | 15.1 kg | 실패 | 6.3 s / 45.7 s | 없음 | 없음 | fail | mission-6.mp4 |

## 영상 관찰

- 미션 1: 1단계, 화물 13.8 kg. 7.92초에 원 중심 0.09 m에서 발 4개로 섰다(지지 정지 확정). 정지 확정 뒤 하강 스크립트가 시작되자 0.16초 안에 몸 속도가 0.03에서 0.4~0.6 m/s로 뛰었다(다리 처짐). 몸이 옆으로 기울어(롤 −30도, 피치 23도) 몸통이 땅에 닿았다. 화물은 보존했다.
- 미션 2: 2단계, 화물 9.4 kg. 4.0초에 원(0.25 m)에 들어가 약 5초부터 중심 0.16 m에서 발 4개, 0.001 m/s로 끝까지 섰다. 노란 원 안의 안정된 정지다. 넘어짐 없음, 화물 보존.
- 미션 3: 3단계, 화물 9.5 kg. 3.6초에 원에 들어가 4.5초부터 중심 0.15 m에서 발 4개, 0.001 m/s로 끝까지 섰다(프레임 시트 마지막 3.2초 확인). 넘어짐 없음, 화물 보존.
- 미션 4: 1단계, 화물 7.0 kg. 5.72초에 중심 약 0.10 m에서 섰다(경사, 피치 약 −11도). 정지 확정 뒤 하강 스크립트가 시작되자 0.16초 안에 몸 속도가 0.03에서 0.4~0.6 m/s로 뛰었다(다리 처짐). 다리를 접는 동안 몸이 앞으로 0.2 m/s로 밀렸고 피치 −13.8도에서 몸 앞쪽이 먼저 땅에 닿았다(배 간격 0.05 m). 화물 보존.
- 미션 5: 2단계, 화물 9.1 kg. 4.3초에 원에 들어가 5.3초부터 중심 0.15~0.16 m에서 발 4개로 끝까지 섰다. 넘어짐 없음, 화물 보존.
- 미션 6: 3단계, 화물 15.1 kg. 6.34초에 섰다(피치 약 −10도). 정지 확정 뒤 하강 스크립트가 시작되자 0.16초 안에 몸 속도가 0.03에서 0.4~0.6 m/s로 뛰었다(다리 처짐). 다리를 접는 동안 몸이 0.2 m/s로 밀렸고 마지막에 0.47~0.62 m/s로 떨어져 몸통이 8947 N으로 땅에 부딪혔다. 화물 보존.

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
