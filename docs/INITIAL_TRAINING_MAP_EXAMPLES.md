# 초기학습 1~9단계 복합 맵 예시

2026-10-03 사용자 정정: 초기학습도 실전 형상을 반영하고, 단계마다 맵 하나로 구성한다. 이후 실제상황 학습은 별도 현장·물성 검증을 거친다. 새 지형 계약은 `mixed-natural-initial-v2`다.

| 단계 | 구성 | 기준 사면 | 바위 수 | 파편 수 | 암반 단차 수 |
|---|---|---:|---:|---:|---:|
| 1 | 요철 흙길 | 3° | 28 | 12 | 3 |
| 2 | 돌 섞인 낮은 사면 | 5° | 35 | 16 | 3 |
| 3 | 불규칙 돌길 | 8° | 42 | 20 | 4 |
| 4 | 암반 구릉 | 12° | 52 | 24 | 4 |
| 5 | 거친 바위 사면 | 18° | 62 | 32 | 5 |
| 6 | 산악 진입 사면·능선·골 | 24° | 72 | 42 | 5 |
| 7 | 산악 너덜·암반 | 28° | 86 | 54 | 6 |
| 8 | 암반 능선·골 | 32° | 100 | 66 | 6 |
| 9 | 급경사 산악 복합구간 | 36° | 116 | 80 | 7 |

모든 맵에는 기복·바위·암석 파편·암반 단차가 함께 있다. 각도는 큰 경사 성분이며 위치별 실제 각도나 2m 미션 평균 경사가 아니다. 상위 단계는 능선과 골을 별도 지형 성분으로 구현했다. 단차를 배경에만 두지 않고 실제 미션 경로에도 넣었다. 구성값은 교육과정 설계이며 실측 지형 분포나 정책 통과 능력을 뜻하지 않는다.

맵은 8×8m, 출발–도착 평면 거리는 2m다. 파란 점은 출발, 분홍 원은 반경 .25m 도착, 점선은 직선 거리 기준이다. 카메라는 전체 지형을 담도록 맞췄고 높이 확대는 하지 않았다. 색상·조명은 CPU 렌더 표현이며 형상은 native 생성기의 실제 충돌 메시와 같다. 실제 GPU 정책 주행은 미실행이다.

원본: `runs/experiments/mountain-initial-maps-20261003/`. 게시본: `artifacts/verification/mountain-initial-maps-20261003/`. [manifest](../artifacts/verification/mountain-initial-maps-20261003/manifest.json)는 생성 코드/메시 SHA, 생성 시간, 지면 각도·고도차·형태 신호·25도 초과 면적·실제 물체 점유율·파일 SHA를 기록한다. [조사·수정 계획](REALISTIC_INITIAL_TERRAIN_PLAN.md)에 일차 자료와 설계 근거가 있다.

현재 운영의 1988 체크포인트·중단 state·control·active pointer 바이트는 보존했다. 생성 코드가 바뀌어도 이전 영상과 계보 JSON은 다시 쓰지 않는다.

![초기학습 1단계](../artifacts/verification/mountain-initial-maps-20261003/stage-1.png)

![초기학습 2단계](../artifacts/verification/mountain-initial-maps-20261003/stage-2.png)

![초기학습 3단계](../artifacts/verification/mountain-initial-maps-20261003/stage-3.png)

![초기학습 4단계](../artifacts/verification/mountain-initial-maps-20261003/stage-4.png)

![초기학습 5단계](../artifacts/verification/mountain-initial-maps-20261003/stage-5.png)

![초기학습 6단계](../artifacts/verification/mountain-initial-maps-20261003/stage-6.png)

![초기학습 7단계](../artifacts/verification/mountain-initial-maps-20261003/stage-7.png)

![초기학습 8단계](../artifacts/verification/mountain-initial-maps-20261003/stage-8.png)

![초기학습 9단계](../artifacts/verification/mountain-initial-maps-20261003/stage-9.png)

과거 단일 종류 37개 예시는 `artifacts/verification/initial-training-maps-20261003/`, 폐기한 저경사 초안은 `artifacts/verification/mixed-initial-maps-20261003/`에 보존한다. 두 자료는 현재 지형 계약의 성공·승급 근거가 아니다.
