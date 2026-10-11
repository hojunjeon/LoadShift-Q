# 홀드 연장 보상: 통제된 할인 순위·timeout 감사

판정: 동일 접근·자세 경로 비교에서 PASS. 공통 teacher/접근 보상은 상쇄되고, phase4 +16/s가 지각홀드·타이머초기화·idle·실패를 정상완료보다 높게 만드는 역전은 없다. 다른 물리 경로 전체의 최적성은 이번 요구 범위가 아니며 채택 차단 사유로 사용하지 않는다.

실제 gamma=.99/control20ms, horizon24s. READY baseline/fixed effective-config.full_cfg 모두 finite_horizon=true/episode_length_s=24.0를 확인했다. native time_out은 episode_length_buf>=ceil(24/.02)=1200에서 truncated=True, wrapper가 dones=1로 합친다. finite=True에서는 time_outs extras를 생성하지 않으므로 PPO timeout 보상bootstrap이 없다. PPO done mask0는 다음criticvalue 및 다음GAE 기여를0으로 만든다. critic tensor 자체가0으로 기록된다는 뜻은 아니다.

| 통제된 경로 | baseline centered | lower-fixed centered |
|---|---:|---:|
| 실측 종료 경로 discounted return | 70.025939 | 70.615602 |
| 후보 정상완료 rescore | 70.118896 | 70.708559 |
| 같은prefix 지각+가정상수hold24s rescore | 19.191293 | 19.905829 |
| 정상완료−지각연장 margin | 50.927603 | 50.802730 |
| 정상완료−비완료상한47 margin | 23.119075 | 23.708738 |

centered 실측은 syntheticphase2 시작·2.48s/124행 종료이고 정식2m 성공을 뜻하지 않는다. 지각24s 경로는 같은실측prefix에서200 이벤트를 제거하고 후보완료step .32 및 마지막상태의 전체20term cache를 가정상수로 이어 붙인 CPU rescore다.24s 물리 유지 실측이 아니다. cachedreward에서potential 역추정은 하지 않았다.

+16/s 자체 무한할인상한32, tracking≤1.5/s 및 dockPotential 할인변화≤16을 포함한 failure-free 비완료lower/hold 상한47. phase>=2 teacheranchor0, command≤.04라 feet_air_time gate(>.1)0. 따라서 production lower에서 teacher 미측정항은 남지 않는다.

phase3은 연속valid1s에 반드시phase4로 간다. 남은≤1s의200 이벤트 할인값은121 이상으로47보다 크다. phase3을 깨서phase2로 되돌리는 resetcycle도47 안이고, 관측 정상완료 후보70.12/70.71이 이를 넘는다.

| 경우 | 실제 종료 규칙 | 순위 |
|---|---|---|
| on-time supportedstop + valid1s hold | arrived at firstphase4step | candidate controlled lowerprefix return70.11890/70.70856; highest among these controlledcomparators |
| late supportedstop + valid1s hold + sustainedphase4 | time_out24s/1200controls ifnofailure; arrived neverfires | Controlled sameprefix + synthetic heldpose continuation 19.19129/19.90583; below matchedontime. Generic noncompletionupper47. |
| phase3 before/mid continuousvalidhold | phase4 afterremaining<=50controls; arrived if speedverified | discounted eventalone>=121>47; uninterruptedphase3 cannotpersist past1s |
| break phase3hold, phase2 resetcycle | time_out24s ifnevervalid1s; physicalfailure canterminate earlier | candidate fullreturn<=47, belowmatchedobservedontime70.12/70.71; invaliddeficits reduceupper |
| stationary approachidle outside supportedstopcondition | time_out24s ifnofailure | staticnogain/groundfeet fullrate<=-6.5/s;24s upper-12.9999; belowcontrolledontime |
| stationary loweridle with holdingconditionfalse | time_out24s ifnofailure; trulyready state progressesclock and cannotstayphase2 | no potentialchange fullrate<=-.5/s;24supper~-1. Withboundedpotentialgain24supper<=15.00001; belowcontrolledontime |
| lower unsafecontact/cargolost failure | base_contact orcargo_lost immediately terminates | failed dockrewardinactive; trackingpositive<=1.5/s=>eventstepupper-199.97; belowontime. Idle-vs-failure ordering conditionalonnegativecosts. |

미종료32-step rollout 경계는 criticbootstrap을 사용할 수 있지만 최종24s·arrived·failure done1에서는 reset다음episode의 가치를 현재return으로 잇지 않는다. roughabsorb가 time_outs를 추가해도 allFalse이고 기존완료world reward0/done1이므로 bootstrap0이다.

근거 source SHA·정확한 줄, 두 effectiveconfig SHA, 전체20term rate, horizon별 상한·조건식은JSON에 수록했다.

| source | SHA256 | 주요 줄 |
|---|---|---|
| C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q\src\loadshift_q\isaac\delivery.py | `cd1f211fd24ffeb95a75c747a45b422128d8e063bc8affe413f8389856e8a772` | 214,215 |
| C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q\scripts\delivery_workflow.py | `b8476ebb29db3503dee7ee11dd8f807159b9f2e084326cbf1bafe438ebd285bd` | 575,576 |
| C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q\vendor\IsaacLab\source\isaaclab\isaaclab\envs\manager_based_rl_env.py | `cfeefa64d6c3171696119031d7570fca05f6c6335dac435446004fcb9994ee05` | 97,99,104,253,308 |
| C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q\vendor\IsaacLab\source\isaaclab\isaaclab\managers\termination_manager.py | `7b2373b563ca8f3e9f41fb3d48cbcf86657bcbc4bbdc2df4a6f7d9ee496b14b8` | 107 |
| C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q\vendor\IsaacLab\source\isaaclab\isaaclab\envs\mdp\terminations.py | `c7a048ea1c45ebd25bd3f7cef1b71f3ce5931fee7c98707d2c4f790ca8b962f3` | 35 |
| C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q\vendor\IsaacLab\source\isaaclab\isaaclab\envs\manager_based_env.py | `b471ea0fd67ad1ce83f7d9892d45fe287c1b2b4fc16efd288e5ed9c7f0ed0e3c` | 168 |
| C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q\vendor\IsaacLab\source\isaaclab_rl\isaaclab_rl\rsl_rl\vecenv_wrapper.py | `95744e3fe1f4199e3b5fc815128df5f98759dd88339d9e964292b841650a2dc4` | 183,186,187 |
| C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q\vendor\IsaacLab\.venv\Lib\site-packages\rsl_rl\algorithms\ppo.py | `022a37a1f75102ae7529edc52288ca9dde76fd2c78939e56d54cc1529c500352` | 141,151,153,177,179,181 |
| C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q\vendor\IsaacLab\source\isaaclab\isaaclab\managers\reward_manager.py | `2ff82f8e385593e4c2206446ab4ef8de7c72dc0ef444f3e02f60df321d71919e` |  |

GPU·생산 코드·Git·프로세스 제어 없이 독립source/CPU 감사만 수행했다. 실제 학습·승급평가에서 자세·주행 개선 효과를 확인해야 한다.
