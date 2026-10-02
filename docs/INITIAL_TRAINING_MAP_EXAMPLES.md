# 초기학습 1~9단계 맵 예시

2026-10-03 사용자 결정: 현재 진행 중인 교육과정을 **초기학습**으로 부른다. 이후 실제 상황과 비슷한 맵 환경을 구성해 **실제상황 학습**을 이어갈 예정이다. 실제상황 환경의 형상·물성·평가 계약은 아직 구성·검증하지 않았다.

현재 `scripts/delivery_workflow.py:make_cfg`의 생성 설정을 사용한 정적 맵 예시다. 1단계 평지는 8×8m 범위만 표시했고, 2~9단계는 실제 native 생성기로 CPU에서 메시를 만들었다. 잠긴 단계의 정책 시험이나 승급 심사는 수행하지 않았다.

| 단계 | 후보 지형 | 예시 수 |
|---|---|---|
| 1 | 평지 | 1 |
| 2~3 | 경사·블록·바위 | 각 3 |
| 4~9 | 경사·블록·바위·계단·잔해 | 각 5 |

총 37개 예시이며 한 단계의 여러 후보를 나란히 표시했다. 실제 생성은 해당 단계 후보 중 하나를 선택한다. 각 맵에서 출발·도착의 평면 거리는 2m다. 파란 점은 출발, 분홍 원은 반경 .25m의 도착 원, 점선은 직선 거리 기준이다. 점선은 계획된 이동 경로나 통과 성공을 뜻하지 않는다.

렌더링은 높이를 확대하지 않았다. 색상은 높이를 구분하기 위한 시각화이며 사진의 재질을 재현한 것이 아니다. 매립된 기초 구조는 표시에서 잘라내고, 지표의 블록·계단 수직 면은 보존했다. 원본 메시의 바이트는 변경하지 않았다.

원본: `runs/experiments/initial-training-map-examples-20261003/`. 게시본: `artifacts/verification/initial-training-maps-20261003/`. 메시와 생성 코드 SHA, 이미지별 크기·SHA는 [manifest](../artifacts/verification/initial-training-maps-20261003/manifest.json)에 있다. 기존 2~4단계 11개 메시는 같은 생성 코드·메시 SHA를 확인해 재사용했고, 새 5~9단계 25개 메시는 같은 seed의 재생성 SHA를 대조했다. 1단계는 평면 표시다. 9개 PNG와 manifest의 원본·게시본 SHA가 일치한다.

![초기학습 1단계](../artifacts/verification/initial-training-maps-20261003/stage-1.png)

![초기학습 2단계](../artifacts/verification/initial-training-maps-20261003/stage-2.png)

![초기학습 3단계](../artifacts/verification/initial-training-maps-20261003/stage-3.png)

![초기학습 4단계](../artifacts/verification/initial-training-maps-20261003/stage-4.png)

![초기학습 5단계](../artifacts/verification/initial-training-maps-20261003/stage-5.png)

![초기학습 6단계](../artifacts/verification/initial-training-maps-20261003/stage-6.png)

![초기학습 7단계](../artifacts/verification/initial-training-maps-20261003/stage-7.png)

![초기학습 8단계](../artifacts/verification/initial-training-maps-20261003/stage-8.png)

![초기학습 9단계](../artifacts/verification/initial-training-maps-20261003/stage-9.png)
