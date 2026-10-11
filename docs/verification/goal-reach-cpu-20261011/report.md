goal-reach-v1을 별도 task로 구현했다. 실제 저장소와 실행 중인 GPU 학습에는 변경하지 않았다. 관리자 GPU smoke test는 수행하지 않았다.

변경한 소스는 `scripts/delivery_workflow.py`, `scripts/gate_calibration.py`, `src/loadshift_q/isaac/delivery.py`, `mixed_terrain.py`, `training_gate.py`, `promotion_rule.py`, `gate_calibration.py`, `criteria.json`이다. 새 소스는 `src/loadshift_q/geodesic.py`, `goal_reach.py`, `goal_terrain.py`, `isaac/goal_reach.py`, `tests/test_goal_reach.py`이다. 기존 파일의 CRLF를 유지했다. 검증 코드와 로그는 이 디렉터리에 보존했다. devlog는 `docs/devlog/261011.md`에 추가했다.

actor 입력은 다음 순서의 701개다.

| 열 | 입력 |
|---|---|
| 0–47 | 기존 공식 기본 입력 48개. 기존 breadth-first 관절 순서와 스케일을 유지한다. |
| 48–234 | 정밀 높이 187개. x=-0.8…0.8, y=-0.5…0.5, 0.1m 간격, x 우선. clip(base_z-ground-0.5, -1, 1). 학습에서만 점마다 ±0.1m 잡음. |
| 235–238 | yaw 좌표계 목표 x/8, y/8, 거리/8, 지면 높이 차/2. |
| 239 | 남은 시간/제한 시간. 제한 시간은 approach_deadline+2초. |
| 240–460 | 거친 높이 221개. x=-1…3, y=-1.5…1.5, 0.25m 간격, x 우선. clip(base_z-ground-0.5, -2, 2)/2. |
| 461–700 | 8개 제어 단계의 각속도 3, 중력 3, 실제 관절 위치 12, 관절 속도 12. 오래된 값부터 저장하고 reset에서 0으로 만든다. |

critic은 같은 `policy` 701개와 `privileged` 17개를 받는다. 화물 상대 위치·속도 6, 질량·마찰 2, 본체 무게중심 오프셋 3, 발 접촉 4, 단계 1, alpha 1이다. rsl_rl의 실제 CPU runner에서 공유 관측 저장과 critic만 갱신하는 warm-up을 확인했다. 첫 100회 갱신의 actor와 std는 고정된다. alpha는 단계별 완료 수로 계산하며 200까지 1, 1200까지 선형 감소한다. 평가·READY에는 0을 기록한다.

Newton 학습에서는 에피소드마다 질량 5–11kg, 관성의 비례 변경, 화물과 받침 5개 면의 마찰 0.05–0.30을 적용한다. Newton은 접촉 마찰의 큰 값을 사용하므로 양쪽을 같은 값으로 변경한다. 시작 오프셋은 x ±0.10m, y ±0.06m다. 초기 수평 속도는 0–0.3m/s다. 3–6초마다 수평 속도를 무작위로 바꿔 충격을 준다. 본체 무게중심도 지원 API로 ±0.05m 변경한다. 형식 심사는 기존 8kg·마찰을 유지한다. 지원 소스와 모의 쓰기를 검증했으며, 실제 GPU 적용은 미확인이다. 구현에서 지원 불가로 제외한 항목은 없다.

v5는 박스·도랑·벽을 추가한다. 도랑은 기존 삼각형을 잘라 실제 0.4m 깊이로 만든다. 벽의 0.3m 여유와 타일 경계 0.4m 안쪽은 측지 거리에서 막는다. Dijkstra로 도달 가능성을 검사하고 실패하면 장애물을 다시 뽑는다. v4 고정 seed 메시 해시는 비교본과 같다. 새 계약은 도착 시간·낙상·화물 보존을 판정한다. 도킹 자세·높이·기울기는 진단으로 남긴다. 새 훈련 기록만 승급 통계에 포함한다.

8192×32=262,144개 전이에서 float32 관측 저장은 policy 701MiB+privileged 17MiB다. actions, mean/std, reward/value/return/advantage/log-prob와 byte done을 더한 rollout 저장은 **759.25MiB**다. 529개 측지 필드는 약 13.24MiB다. 높이 격자, Newton 상태·접촉, PPO minibatch·활성값·optimizer·보존 사본은 별도다. 전체 VRAM과 7.6GB 한도는 GPU 측정이 필요하다.

CPU 테스트는 CUDA_VISIBLE_DEVICES=-1, PYTHONPATH=src, stdin=DEVNULL, 2400초 제한으로 수행했다. 비교본과 WORK는 같은 pytest 명령을 사용했다.

| 검사 | 결과 |
|---|---|
| 새 테스트 | 25 passed |
| goal-head 전체 | 457 passed, 47 failed, 5 skipped |
| WORK 전체 | 482 passed, 47 failed, 5 skipped |
| 별도 dock test, 양쪽 | 3 failed, 6 skipped |
| 새 실패 | 0. 실패 식별자 목록이 양쪽에서 같다. |
| 공식 checkpoint CPU dry check | 1000개 입력, 최대 절대 차이 2.86102294921875e-6, atol=rtol=1e-5 |

기존 실패는 continuous pipeline, belly proximity, checkpoint workflow, telemetry integration과 dock alignment에 있다. 정확한 목록은 `summary.json`에 있다. 초기 변경에서 생긴 실패 5건은 schema 상수와 조기 checkpoint 읽기를 수정해 제거했다. Newton manager import 경로도 모의 테스트에서 발견해 수정했다.

관리자가 실제 저장소에 패치를 적용한 뒤 사용할 명령은 다음과 같다. 이 명령은 여기서 실행하지 않았다.

```powershell
& '.\vendor\IsaacLab\.venv\Scripts\python.exe' '.\scripts\delivery_workflow.py' train --task goal-reach-v1 --run 'runs/delivery/goal-reach-20261011'
```

GPU smoke test, 실제 payload 재설정·충격, renderer/HUD, scripted docking 안전성, 처리량과 VRAM은 남은 검증이다. swing 기록은 발마다 512개를 보존하며, 초과하면 median을 미확인으로 남긴다. 새 정책의 운송 성공이나 행동 개선은 주장하지 않는다.
