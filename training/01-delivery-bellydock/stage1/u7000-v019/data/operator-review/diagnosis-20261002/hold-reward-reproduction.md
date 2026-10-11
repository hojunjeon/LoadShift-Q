# 완료 hold 보상 불연속의 CPU 재현

현재 소스의 실제 `height_potential`, `dock_potential`, `docking_progress` AST를 추출해 torch CPU에서 실행했다. Isaac Lab 전체 import는 `warp.init()`/캐시 초기화를 호출하므로 사용하지 않았다. GPU/학습/정책/원본 평가/프로덕션 파일 변경은 없고 CUDA도 초기화되지 않았다. 이것은 합성 동일 자세 재현이며 실제 물리 rollout이나 7000 실패의 인과 증명은 아니다.

실행 기준 소스 SHA256: `0eecaddfa14fa299f64593195892b32b2a02d982b8cead745a6691362645bf5b`. 실제 설정의 `docking_progress.weight=8`, 환경 step `0.02s`, vendor RewardManager의 `func * weight * dt`를 확인했다. raw 함수 반환, 가중 초당 값, 실제 step 보상을 구분한다.

| 동일 stationary 유효 자세의 phase | raw 함수값 | 해당 항 /s | 해당 항 /step | 후보 /s |
|---|---:|---:|---:|---:|
| 2 lower | -.25 | -2 | -.04 | -2 |
| 3 hold | 1.75 | 14 | .28 | 14 |
| 4 done | -.25 | -2 | -.04 | 14 |

관절/높이/자세/속도/화물/접촉을 바꾸지 않고 `Δpotential=0`, deficit=0으로 유지했을 때 phase 3→4에서 **16/s, .32/step 급락**한다. 실제 BatchedDockingState에서 hold .98→1.00s, phase 3→4 전이를 재현해 동일 결과를 확인했다. `dock_potential`와 `docking_progress`는 입력/state를 수정하지 않았다.

최초 supported stop 7.5s/8.0s는 on time, 8.00001s/11.5s는 late이다. 실제 ApproachClock의 `time_s<=8`과 현재 `_command`의 `done & approach.verified`는 변하지 않는다. late 상태는 phase 4에 머물러도 도착 종료/200점 보너스가 없다. 동일 late done 상태를 8초 유지하면 기존 docking 항 누적은 -16, 후보는 +112이다. 전체 보상에는 자세/속도/화물 및 다른 항이 추가되므로 이를 전체 순보상으로 표현하면 안 된다. on time은 도착 보너스와 종료가 있으므로 기존 완료 상태의 전체 보상이 음수라는 주장도 하지 않는다.

최소 후보는 딱 한 표현의 변경이다:

```diff
- 2.*(env.dock.phase==3)
+ 2.*((env.dock.phase==3)|(env.dock.phase==4))
```

이를 기존 `active=(phase>=2)&~failed`와 그대로 곱한다. phase 2, lowering deficit, potential 항, weight 8, approach 비용, success 시한/hold시간/관측/물리/termination은 변하지 않는다. 정상 `_command`에서 자세가 invalid가 되면 실제 상태 머신은 phase 4→2로 돌아가 bonus가 사라지며, cargo/unsafe/fall failure도 기존 그대로 bonus를 차단한다. phase 2까지 bonus를 확장하는 안은 요구 범위를 넘고 lowering 신호를 바꾸므로 제외했다.

`python -m pytest test_hold_reward_reproduction.py -q -p no:cacheprovider` 결과는 **30 passed in 2.87s**다. 검사에는 on time/late 4경계, 1초 실제 전이, 완료 후 8초, 성공 조건 17개 개별 위반, 6개 허용 경계, failed gate, phase2/deficit 보존, reward의 무변경/무상태전이, docking_progress를 제외한 후보 AST의 완전 동일성이 포함된다. 완료 상태의 reward만 별도로 raw phase값에 강제로 적용하는 행과 실제 상태 머신을 통과한 reachable 상태 행을 JSON에서 분리했다.

`test_completed_hold_reward.py`는 프로덕션에 넣을 수 있는 별도 회귀 테스트 초안이다. 아직 프로덕션 import로 실행하거나 저장하지 않았고, 원본 함수에서는 완료 행 테스트가 실패해야 한다. 수치 재현은 `test_hold_reward_reproduction.py`에서 실제 소스 AST와 후보 AST에 대해 이미 실행했다. patch 역시 workspace 제안이며 적용하지 않았다.

회귀 위험/검증 한계:

- 후보는 기존 phase3 유효 hold의 보상을 완료 뒤에도 유지한다. late 에피소드의 추가 양의 hold 누적이 생겨 return 구조가 변한다. 최대 남은 15초에서 완료 hold 항만 약210점을 누적할 수 있어, 200점 즉시 도착 보너스와 시간/discount의 관계는 실제 학습 후 확인해야 한다. 이는 late success를 허용했다는 뜻이 아니며, 현재 성공 판정은 계속 실패다. 전역 가중치 증폭은 제안하지 않는다.
- frozen7000 정책의 행동 추론은 reward를 입력으로 사용하지 않는다. 이 한 줄만 바꾸면 같은 정책/초기조건의 paired rollout에서 이동/roll이 즉시 개선될 이유는 없다. paired 결과는 reward 재채점과 관측/물리/종료의 불변성을 확인하는 자료이고, 학습 개선은 재개 후 후속 경계에서 별도 판단해야 한다.
- 방향 명령 추종 실패와 phase2의 roll11.65° 실패를 이 보상 불연속으로 설명하지 않는다. 이 후보만으로 해당 실패가 해결된다고 주장하지 않는다.

공개 commit147698b의 docking_progress AST도 현재 함수와 같았다. 다만 그 파일의 byte hash는 frozen7000 manifest의 전체 파일 byte hash와 같지 않아, 이를 frozen 전체 소스 복원 검증으로 취급하지 않는다. 실제 사용/후보/진단 실행의 파일 SHA는 root가 최종 실행 경계에서 별도로 고정해야 한다.

산출물: `hold-reward-reproduction.json`(모든 행/소스 SHA/불변성), `hold-reward-minimal-fix.patch`, 실행 스크립트 `hold_reward_reproduction.py`, 검증된 `test_hold_reward_reproduction.py`, 프로덕션 테스트 초안 `test_completed_hold_reward.py`.
