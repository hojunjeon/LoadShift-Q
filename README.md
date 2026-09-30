# LoadShift-Q

동적 적재물의 무게중심 변화에 적응하는 4족 로봇의 험지 운송 연구 프로젝트.

## 확정 기술 스택
- Framework: Isaac Lab 3.0 EA, kit-less
- Physics: Newton / MJWarp (`newton_mjwarp`)
- Robot: ANYmal C
- RL: RSL-RL PPO
- Payload: body-x 방향 passive 1-DoF prismatic rail + rigid payload
- Estimator: 최근 센서 이력 기반 causal temporal estimator
- Compute: 로컬 PC 단독 사용, Core Ultra 9 185H / RAM 64 GB / VRAM 8 GB
- Remote GPU server: 사용하지 않음

이 저장소는 standalone MuJoCo/SB3 프로젝트가 아니다. MuJoCo-Warp는 Newton backend의 solver로만 사용한다.

## 연구 비교군
- B0: empty/static nominal locomotion
- B1-D: dynamic payload domain randomization, payload state 미제공
- B1-H: history latent adaptation baseline
- B2 Oracle: true payload state 제공
- Proposed: sensor-history payload estimator + conditioned PPO actor

## 로컬 전략
1. 1 env physics smoke test
2. 8/16/32 env benchmark
3. VRAM/throughput 기반으로 64/128 env 확장
4. 한 번에 한 학습 run만 수행
5. seed는 순차 실행
6. training 중 렌더링/카메라 비활성화

## 구조
```
src/loadshift_q/
  config.py
  physics.py
  estimator.py
  isaac/
    env_cfg.py
    mdp.py
    registry.py
    rsl_rl_cfg.py
scripts/
  preflight.py
  train.py
tests/
docs/
```

현재 코드의 CPU 단위 테스트는 물리식/추정기/설정 계약을 검증한다. 실제 Newton GPU 실행은 로컬 장비에서 별도 smoke test가 필요하다.
