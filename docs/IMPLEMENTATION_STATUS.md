# 구현 상태

## 구현됨
- 로컬 전용 하드웨어 프로파일
- passive rail force model
- payload state 정의
- causal temporal estimator
- Isaac Lab task registration
- ANYmal C rough config 상속
- 12-leg-action contract
- generated USD payload composition script
- RSL-RL PPO config
- CPU 단위 테스트와 GitHub Actions

## 로컬 실행 후 검증 필요
- 사용 GPU 모델/CUDA runtime
- Isaac Lab 3.0 EA 설치 성공
- generated USD가 Newton에서 articulation으로 정상 로드되는지
- payload_slide joint indexing/effort target API
- 1/8/16/32 env throughput와 peak VRAM
- RSL-RL smoke training
- estimator observation-history 실시간 연결

CPU 테스트 통과와 Newton 학습 성공은 다른 조건이다. 둘을 혼동하지 않는다.
