# Hold objective replay final v2

Latest parent decision: **REJECT persistent phase4 hold extension.** Resume lower-only7026 under the parent; the memory-only candidate is not applied. No GPU, production, or archived report changes were made.

This v2 corrects only the pre-phase3 invalid-stall scenario to preserve its recorded lower-to-prehold prefix. All other seven scenarios are unchanged. All20 weighted snapshot terms and actual gamma=.99 are retained; repeated states remain synthetic CPU rescores, not new physical rollouts.

| path | v1 snapshot-only DG (rounded) | v2 prefix-preserved DG | end |
|---|---:|---:|---|
| baseline | 8.375217 | 1.933666 | timeout24s / lower / held0 |
| lower-fixed | 5.287376 | 0.228730 | timeout24s / lower / held0 |

The controlled replay ranking remains PASS, but does not authorize learning adoption or prove global optimality. Finite-horizon timeout has zero effective successor value/GAE contribution by source audit; the critic tensor itself was not measured or asserted zero.

Detailed replay follows.
# Hold objective CPU replay

현재 production 함수의 실제 import와 namespace에서 한 식만 바꾼 메모리 후보를 호출했다. 소스·GPU·가중치는 변경하지 않았다. 실제 default joint regex, 저장된 joint/root, 직전 물리행으로 potential을 계산했으며 reward cache로 역추정하지 않았다.

전체 weighted cached 항 중 docking·arrival·failure·gait는 actual 함수로 다시 계산했다. 나머지는 동일한 실제 저장 항을 보존했다. 선택 궤적은 전부 phase>=2라 actual teacher gate0이며, production 접근 학습 total reward의 실측은 아니다.

| saved path | old on-time DG | candidate on-time DG | old late + synthetic tail DG | candidate late + synthetic tail DG | max docking cached residual per s |
|---|---:|---:|---:|---:|---:|
| baseline | 70.025941 | 70.118897 | 9.908646 | 19.144416 | 9.63211e-05 |
| lower-fixed | 70.615602 | 70.708558 | 10.624278 | 19.860048 | 0.000143051 |

| path / requested scenario | old DG | candidate DG | terminal arrived / failure / timeout |
|---|---:|---:|---|
| baseline/on_time | 70.025941 | 70.118897 | True / False / False |
| baseline/late_valid_completion | 9.908646 | 19.144416 | False / False / True |
| baseline/before_phase3_delay_1s | 43.129325 | 43.185564 | True / False / False |
| baseline/mid_phase3_reset_delay_1s | 42.943592 | 42.999831 | True / False / False |
| baseline/before_phase3_invalid_stall_to_timeout | 1.933666 | 1.933666 | False / False / True |
| baseline/mid_phase3_invalid_reset_stall_to_timeout | 1.464333 | 1.464333 | False / False / True |
| baseline/lower_idle_unfolded_to_timeout | -23.138783 | -23.138783 | False / False / True |
| baseline/failure_immediate_unsafe | -200.003748 | -200.003748 | False / True / False |
| lower-fixed/on_time | 70.615602 | 70.708558 | True / False / False |
| lower-fixed/late_valid_completion | 10.624278 | 19.860048 | False / False / True |
| lower-fixed/before_phase3_delay_1s | 42.812323 | 42.868563 | True / False / False |
| lower-fixed/mid_phase3_reset_delay_1s | 43.948483 | 44.004722 | True / False / False |
| lower-fixed/before_phase3_invalid_stall_to_timeout | 0.228730 | 0.228730 | False / False / True |
| lower-fixed/mid_phase3_invalid_reset_stall_to_timeout | 3.104597 | 3.104597 | False / False / True |
| lower-fixed/lower_idle_unfolded_to_timeout | -23.138783 | -23.138783 | False / False / True |
| lower-fixed/failure_immediate_unsafe | -200.003748 | -200.003748 | False / True / False |

DG는 실제 PPO gamma=.99를 사용한 보상 할인 합이다. 7.5/11.5초 clock은 비교용 명시적 개입이고, delay/late 이후 반복 샘플은 합성 유지다. 모든20개 cached 항의 full sum을 보존하며 docking·terminal·gait는 actual 함수로 재평가했다. formal 성공률·새 물리 실측으로 집계하지 않는다.
Actual DockingState·ApproachClock·DeliveryEnv._command·arrived/failure 판정을 재생하여 성공 상태가 보상 식과 무관하게 동일한지 확인했다. phase2/3은 보상 변화가 없고 phase4만 +16/s다.
무기한 phase3 유지는 actual state machine에서 가능하지 않다. 위 mid-delay/stall은 실제 관측된 invalid sample로 held를0으로 되돌려 phase2로 reset한 뒤 평가했다. 물리적 반복 동역학은 실측하지 않았으므로 그 범위와 conservative 상한47을 함께 유지한다.
동일 common approach prefix의 teacher 및 다른 모든 보상은 분기 순위에서 상쇄된다. 서로 다른 전체 물리 경로의 전역 최적성은 이번 요청 범위가 아니다. 현재 finite horizon=true이고 actual timeout 메서드에서24초 종료를 확인했다. RSL wrapper/PPO의 종료 뒤 유효 value contribution0 근거는 hold-return-bounds timeout 감사에 있다. Controlled 조건의 통과 여부는 JSON controlled_rank_pass에 기록하며 production 적용은 부모 검토 후 수행한다.
