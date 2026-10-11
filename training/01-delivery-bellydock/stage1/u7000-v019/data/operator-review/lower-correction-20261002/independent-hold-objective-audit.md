# Independent hold objective audit

The candidate preserves a strong local incentive to complete an on-time valid hold. It does not establish a universal ordering of complete physical trajectories. gamma=.99 per 20ms discounts the terminal event sharply, and sufficiently costly lowering can favor a delayed identical reward path. The numerical counterexample below is reward algebra, not an observed or physically verified policy exploit.

Current source SHA: `cd1f211fd24ffeb95a75c747a45b422128d8e063bc8affe413f8389856e8a772`. The phase4 extension is not applied. This audit reads sources and runs CPU primitives only; no simulator, policy, GPU, or production writes.

## Actual objective and effective terms

Arrival is a 200 event: reward function divides by dt and RewardManager multiplies by weight*dt. It requires the original valid belly hold and first supported stop within 8+1.5*level seconds. A late valid phase4 world gets no arrival event and plays to failure/24s timeout. On-time valid phase4 terminates before reward and then receives its event on that physical terminal tick. Finite horizon suppresses timeout bootstrap; profile/runner_for never overrides gamma. Discount half-life is 1.37935s.

| term | effective weight | phase>=2 contribution |
|---|---:|---|
| track_lin_vel_xy_exp | 1 | positive <= 1.0/s |
| track_ang_vel_z_exp | 0.5 | positive <= 0.5/s |
| lin_vel_z_l2 | -2 | nonpositive |
| ang_vel_xy_l2 | -0.05 | nonpositive |
| dof_torques_l2 | -2.5e-05 | nonpositive |
| dof_acc_l2 | -2.5e-07 | nonpositive |
| action_rate_l2 | -0.01 | nonpositive |
| feet_air_time | 0.5 | zero: actual XY command cap .04 < strict .1 gate |
| undesired_contacts | -1 | nonpositive |
| flat_orientation_l2 | -20 | nonpositive |
| dof_pos_limits | 0 | disabled |
| goal_progress | 10 | zero by phase gate (teacher term always <=0) |
| arrived | 200 | 200 event only with on-time verified arrival |
| delivery_failure | -200 | -200 event; no positive failure credit |
| cargo_motion | -0.05 | nonpositive |
| docking_progress | 8 | candidate valid stationary phase3/4 +14/s, phase2 <=-2/s before phi/deficit |
| supported_stop | 5 | disabled |
| gait_anchor | 2 | zero by phase gate (teacher term always <=0) |
| approach_time | -8 | zero by phase gate (teacher term always <=0) |
| turn_error | -4 | zero by phase gate (teacher term always <=0) |

Only tracking (<=1.5/s) and docking readiness (+14/s) can sustain positive phase3/4 reward. The added phase4 component is +16/s relative to baseline -2/s; the resulting component is +14/s, not +16/s. Stationary total upper is 15.5/s=.31/step. Other costs reduce it.

## Bounds and their conditions

The two exponential pose/height terms give 0<phi<=2. Over an uninterrupted phase>=2 active suffix:

`sum(gamma^k*8*(phi[k+1]-phi[k])) = 8*(-phi[0]+(1-gamma)*sum(gamma^(j-1)*phi[j], j=1..N-1)+gamma^(N-1)*phi[N]) <= 8*(2-phi[0]) <=16.`

This is a discounted sum bound, not an instantaneous docking rate cap or a theorem of policy-invariant shaping. The existing difference lacks gamma. Phase cannot return to approach during this suffix; failure becomes absorbing. Therefore no unbounded potential pumping credit is hidden in the bound.

| remaining time | stationary positive upper | including maximum phi transient |
|---:|---:|---:|
| 1s | 12.244812 | 28.244812 |
| 2s | 19.652997 | 35.652997 |
| 8s | 30.443533 | 46.443533 |
| 15s | 30.983490 | 46.983490 |
| 24s | 30.999821 | 46.999821 |

At a shared physical terminal pose/tick, terminal penalties and potential change cancel when only arrival-clock eligibility differs. Arrival 200 then dominates the <=47 optimistic continuation. This comparison is not `total immediate reward >=200`: its own action-rate/torque/acceleration costs can be large and negative.

Breaking an imminent valid hold resets held_s and requires >=50 new holding steps. Under shared/zero immediate potential and common negative costs, delayed event plus maximum added positive credit minus immediate event is <=16-(200-31)*(1-.99^50)=-50.753975. Valid holding cannot stall in phase3 beyond 1s. Ordinary on-time phase4 has already terminated; continued valid phase4 is possible only in late worlds.

Strict stationary approach/brake idle is <=-6.5/s (no progress, no first-contact airtime). Stationary phase2 at zero deficit is <=-.5/s. Failure pays -200; no failure-specific positive term exists. These local bounds do not compare arbitrary preceding trajectories.

## Same reward path delayed: exact adversarial condition

Let P be the discounted physical rewards before an early arrival event at N steps. Delay the identical physical reward sequence D steps, pay intervening approach reward I_D, remove the now-ineligible arrival event, and append late valid hold value H. Then:

`J_late-J_early = I_D-(1-gamma^D)*P + gamma^N*(gamma^D*H-200-r_terminal_physical).` Here N is the zero-based terminal reward index (649 for 650 control steps), H includes the late completion tick, and r_terminal_physical is -.01 old or +.31 new in this optimistic stationary algebra.

Example fork t=8s, D=.5s, lower12s, valid hold1s, early completion21s vs late21.5s, late tail2.5s; stationary tracking/hold upper and constant phi. Late is better when P<-14.210530. The following net lowering rates are algebraic inputs, not measured feasibility claims:

| net phase2 rate | old early | old late | new early | new late | new change to late-early |
|---:|---:|---:|---:|---:|---:|
| -0.5/s | -0.674668 | -3.642542 | -0.674198 | -3.616271 | 0.025801 |
| -10/s | -19.628973 | -18.385606 | -19.628502 | -18.359334 | 0.025801 |
| -20/s | -39.580873 | -33.904619 | -39.580402 | -33.878348 | 0.025801 |

Old rewards already favor late in the -10/s and -20/s examples. Do not attribute those inversions to the extension. The new tail changes late-minus-early by only 0.025801 in this long path. Old early is better but new late is better only for P in [-14.326657, -14.210530); width=0.116127. At its midpoint P=-14.268593: old early=-13.974660, old late=-13.987560; new early=-13.974189, new late=-13.961289. This narrow example is arithmetic and has no demonstrated physical feasibility.

Negative total path costs make discounting their occurrence attractive. Raw action_rate_l2 uses unbounded actor actions: exact CPU source evaluation with twelve action deltas1000 gives -2400 reward in one step. The wrapper defaults clip_actions=None. Thus no universal lower bound on successful path return follows from source. This is a mathematical limitation, not evidence that the current learned policy takes those actions. Goal-progress/airtime during approach and different teacher costs further invalidate replacing full path rewards by the tail bound.

## Parent decision material

The controlled CPU replay below was produced by the separate agent from centered READY pose paths. It recomputes actual source phi/terminal terms and reuses all other weighted terms. Clock changes, stalls, delays, unsafe failure and constant tails are synthetic transformations; it is not a full2m path or new physical rollout. Returns use gamma=.99 from the common phase2 fork.

| lower-fixed scenario | old DG | persistent phase4 DG |
|---|---:|---:|
| on_time | 70.615602 | 70.708558 |
| late_valid_completion | 10.624278 | 19.860048 |
| before_phase3_delay_1s | 42.812323 | 42.868563 |
| mid_phase3_reset_delay_1s | 43.948483 | 44.004722 |
| before_phase3_invalid_stall_to_timeout | 5.287376 | 5.287376 |
| mid_phase3_invalid_reset_stall_to_timeout | 3.104597 | 3.104597 |
| lower_idle_unfolded_to_timeout | -23.138783 | -23.138783 |
| failure_immediate_unsafe | -200.003748 | -200.003748 |

All controlled ranks retain early on-time completion above late, phase3 delay/reset, stalls, idle, and failure. This is positive local evidence, and the unbounded-negative argument alone is not an absolute operational blocker.

**Recommendation for the current bundle: keep the hold reward unchanged; resume the independently approved lower correction only.** On-time valid phase4 terminates immediately and already pays200, so this extension adds .32 on one terminal tick; it cannot teach prolonged postdone physical holding on successful missions. Persistent extra credit mostly rewards deadline-ineligible late worlds through timeout. There is no controlled causal evidence that this additional tail is needed for the present mission bottleneck. Do not add a one-shot credit without causal need.

Do not claim global success dominance from tail47<event200, or physical behavior from algebra alone. A localized experiment may be justified by the measured phase3-to4 reward cliff, with exact criteria intact and full mission evaluation required. If strict objective preservation is required before adoption, the recurrence needs a separate design review.

Minimal additional-credit alternative for review: one-time phase4 transition credit rather than a new recurrent tail (no coefficient approved here). It bounds new credit but leaves the original late phase3-loiter incentive and may fail to teach stable postdone holding. Stronger alternative: replace recurrent phase3/4 readiness credits by bounded gamma-correct hold progress potential `F=gamma*Phi(next)-Phi(current)`, with Phi=0 at every absorbing arrival/failure/24s terminal. Its discounted episode sum is fixed by initial Phi. This needs a separate experiment and cannot repair all existing running-cost/discount preferences by itself. Neither option changes arrival thresholds, deadline, horizon, gamma, teacher, observation49, policy, optimizer, or approval gates in this audit.

## Evidence locations

- delivery.py:137-181 (phi/rewards); 214-250 (horizon/weights); 369-396 (deadline, lower command cap); 473-489 (per-step previous phi).
- docking.py:78-102 (validhold gate, reset held_s, 1s completion).
- rsl_rl_cfg.py:28-40 and delivery_workflow.py:634-648 (gamma, no profile override).
- vendor core velocity/mdp/rewards.py:27-46 (actual strict .1 XY airtime gate).
- vendor core velocity/velocity_env_cfg.py:283-320 (base reward terms), Anymal flat_env_cfg.py:29-32 (overrides).
- vendor reward_manager.py:139-157 (dt scaling); rsl_rl/vecenv_wrapper.py:37,175-186 (no action clip default, finite timeout); manager_based_rl_env.py:252-257 (termination before reward).
- SHA256 of every source and exact CPU gate values: independent-hold-objective-audit.json. Related saved-pose replay: hold-objective-replay.json (produced by the separate agent).
