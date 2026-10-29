# 01-delivery-bellydock / stage1 / u0500-v002

- 과제·계약: delivery49-bellydock-v2 / - / 지형 -
- 업데이트: 500 | 학습 버전: v002 (docs/trainlog #002 이후의 학습 방법)
- 정책 SHA-256: 15d38e6ad4565bb7… | 동결: 2026-10-01T16:03:18+09:00
- 심사 결정: **maintain**

> Both missions approach and stop within deadline with retained cargo and no fall. Lowering stalls without any belly contact; no concrete code/control/physics defect established. Same-stage autonomous learning continues.

## 정식 미션

| 미션 | 단계 | 거리 | 결과 | 도착 시간 / 제한 | 낙상 | 화물 손실 | 영상 판정 | 영상 |
|---|---|---|---|---|---|---|---|---|
| 1 | - | - | 실패 | 5.9 s / 8.0 s | 없음 | 없음 | - | mission-1.mp4 |
| 2 | - | - | 실패 | 6.0 s / 8.0 s | 없음 | 없음 | - | mission-2.mp4 |

## 자료

- `model.pt`: 이 체크포인트의 정책.
- `data/`: 원본 증거(평가, 시계열, 심사 기록, 훈련 기록). 영상 정지 화면은 게시하지 않는다. `data/layout.json`은 옛 경로와 SHA를 담는다.
