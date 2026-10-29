# 02-goal-reach / stage4 / u0800-v100

- 과제·계약: goal-reach-v1 / goal-reach-v12 / 지형 mixed-natural-obstacles-v5
- 업데이트: 800 | 학습 버전: v100 (docs/trainlog #100 이후의 학습 방법)
- 정책 SHA-256: fb4cf1ec85d48d02… | 동결: 2026-10-16T17:04:41+09:00
- 심사 결정: **correct**

> 정식 지지 정지 7/8(4단계 2/2), 넘어짐·화물 0. trial 2(3단계, 21.54 kg)는 상자와 도랑이 겹친 곳 옆에 서서 시간 초과. 검증(새 상한 2,948 스텝, 모든 월드 종료): 지지 정지 0.775, 안전 0.037, 배 유지 0.521. 20 s 안 기준도 0.768이라 상한 변경은 판정을 거의 바꾸지 않았다. 수치 평가: 세 검증 배치의 타일 특징 분포가 같고, 600 정책을 800 맵에 옮긴 예측이 0.838이라 하락 0.065(타일 부트스트랩 표준오차의 약 3.2배)는 정책 퇴보다. 원인: 재생 배치(20 %)가 배치 전체를 이전 단계로 바꾸고, 맵은 모든 월드가 첫 미션을 끝낼 때까지(약 50~80 업데이트) 유지된다. 622~715에 1단계 배치만 약 90 업데이트 학습했고, 4단계 복귀 직후 학습 안전 실패 0.585, 도랑 근처 고착 170 → 422건. 등록 반증 조건 '학습 안전 0.03 초과 지속'(꼬리 0.107)에 해당하므로 바로 교정한다.

## 정식 미션

| 미션 | 단계 | 거리 | 화물 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 7.27 m | 25.0 kg | 성공 | 6.5 s / 31.1 s | 없음 | 없음 | pass | mission-1.mp4 |
| 2 | 2 | 5.64 m | 6.3 kg | 실패 | 5.1 s / 28.8 s | 없음 | 없음 | pass | mission-2.mp4 |
| 3 | 3 | 6.11 m | 21.5 kg | 실패 | - / 35.6 s | 없음 | 없음 | fail | mission-3.mp4 |
| 4 | 4 | 5.80 m | 12.0 kg | 실패 | 6.6 s / 38.2 s | 없음 | 없음 | pass | mission-4.mp4 |
| 5 | 1 | 6.45 m | 6.3 kg | 성공 | 5.5 s / 27.8 s | 없음 | 없음 | pass | mission-5.mp4 |
| 6 | 2 | 7.44 m | 17.8 kg | 성공 | 6.2 s / 37.3 s | 없음 | 없음 | pass | mission-6.mp4 |
| 7 | 3 | 5.96 m | 8.9 kg | 실패 | 5.6 s / 34.8 s | 없음 | 없음 | pass | mission-7.mp4 |
| 8 | 4 | 7.25 m | 12.2 kg | 실패 | 7.4 s / 47.3 s | 없음 | 없음 | pass | mission-8.mp4 |

## 영상 관찰

- 미션 1: 1단계 평지를 넘어짐 없이 지나 원 안에 섰다. 정지 순간 앞다리 하나가 앞 바깥으로 뻗어 있었고 0.4 s 뒤 정리했다. 정지 자세: 앞 벌림(한 다리 앞 바깥으로 뻗음), 0.4 s 뒤 정리. 대표 프레임: operator-review/video-frames/brake-0/trial-0-brake-014.png (6.3 s, 원경); operator-review/video-frames/brake-0/trial-0-brake-017.png (6.6 s, 근경)
- 미션 2: 상자를 돌아 2단계 원 안에 섰다. 정지 자세는 앞뒤로 벌린 A자였다. 도킹은 다리를 퍼뜨린 낮은 자세로 5 s 유지했다. 정지 자세: 앞뒤 벌림(A자). 대표 프레임: operator-review/video-frames/brake-1/trial-1-brake-013.png (4.8 s)
- 미션 3: 3단계: 상자에 뒷다리를 붙인 채 32 s 동안 움직이지 않고 시간 초과했다. 정지 자세: 해당 없음(고착). 대표 프레임: operator-review/video-frames/stuck-2/trial-2-stuck-t20.0.png (20 s, 고착)
- 미션 4: 4단계: 벽 끝을 돌아 내리막을 내려와 원 안에 섰다. 정지 자세는 앞뒤 벌림, 도킹은 다리를 퍼뜨린 낮은 자세. 정지 자세: 앞뒤 벌림. 대표 프레임: operator-review/video-frames/brake-3/trial-3-brake-014.png (6.3 s); operator-review/video-frames/brake-3/trial-3-brake-017.png (6.6 s, 근경)
- 미션 5: 1단계 평지를 직선으로 지나 원 안에 섰다. 정지 자세는 앞뒤 가위형 벌림. 정지 자세: 앞뒤 벌림(가위형). 대표 프레임: operator-review/video-frames/brake-4/trial-4-brake-014.png (5.3 s); operator-review/video-frames/brake-4/trial-4-brake-016.png (5.5 s, 근경)
- 미션 6: 상자를 돌아 2단계 원 안에 섰다. 정지 순간 뒷다리 하나를 뒤로 길게 뻗었다. 정지 자세: 앞뒤 벌림(뒷다리 뒤로 뻗음). 대표 프레임: operator-review/video-frames/brake-5/trial-5-brake-011.png (6.0 s); operator-review/video-frames/brake-5/trial-5-brake-013.png (6.2 s, 근경)
- 미션 7: 3단계: 상자 두 개를 오른쪽으로 돌고 도랑 끝을 건너 원 안에 섰다. 정지 순간 앞다리 하나가 앞 대각선으로 뻗었다가 곧 정리했다. 정지 자세: 앞 대각선 벌림, 0.3 s 뒤 정리(앞 두 다리를 몸 밑으로). 대표 프레임: operator-review/video-frames/brake-6/trial-6-brake-015.png (5.4 s); operator-review/video-frames/brake-6/trial-6-brake-017.png (5.6 s, 근경)
- 미션 8: 4단계: 벽 뒤 둔덕에서 가파른 내리막을 내려와 원에 도착했다. 뒷다리 하나를 든 세 발 자세로 정지했고, 몸 중심은 원 가장자리 부근이다. 정지 자세: 들린 발 + 옆 기울기 + 앞발 옆 벌림. 대표 프레임: operator-review/video-frames/brake-7/trial-7-brake-013.png (7.2 s); operator-review/video-frames/brake-7/trial-7-brake-016.png (7.5 s, 근경)

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록). 영상 정지 화면과 훈련 기록은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
