# 승인된 lower 목표 보정 후보: CPU 검증 완료

프로덕션은 변경하지 않았다. 현재 GPU 기준선 완료 후 root가 적용할 한 줄 후보를 workspace에 준비했다. 후보 함수의 실제 `_command`와 `ObservationManager` 경로를 CPU에서 검증해 **104 tests passed, 0 failures/errors, 7.49 s**를 기록했다. GPU 성능 개선이나 학습 성공을 뜻하는 결과는 아니다.

- [한 줄 패치](C:/Users/SSAFY/Documents/Codex/2026-10-02/task-3/lower_goal_correction.patch)
- [검증 코드](C:/Users/SSAFY/Documents/Codex/2026-10-02/task-3/test_lower_goal_correction.py)
- [전체 수치/원본·보호 파일 SHA](C:/Users/SSAFY/Documents/Codex/2026-10-02/task-3/lower_goal_correction.result.json)
- [JUnit 결과](C:/Users/SSAFY/Documents/Codex/2026-10-02/task-3/lower_goal_correction.junit.xml)
- [기준 source](C:/Users/SSAFY/Documents/Codex/2026-10-02/task-3/lower_goal_correction.before.py), [후보 source](C:/Users/SSAFY/Documents/Codex/2026-10-02/task-3/lower_goal_correction.candidate.py)

## 수정 범위와 근거

`DeliveryEnv._command`의 lower/hold/done correction 원본 한 줄만 교체한다.

```diff
- correction=cmd.vel_command_b[:,:2]
+ correction=local[:,:2]
```

`local`은 현재 root yaw만 역회전한 world goal delta다. 기존 `.04 / norm.clamp_min(.04)` 계산과 `phase>=2`, yaw 0, `distance<BRAKE_RADIUS(.075)`에서 전체 command 0을 그대로 둔다. 목표 정중앙 0도 유지한다. walking turn mask가 correction의 방향까지 지우는 경우에만 방향을 복원한다.

현재 level 0..8에서는 walking cap이 .335.. .55이고 radius 밖 walking norm의 최소는 .20이므로, 기존 유효 lower 명령은 이미 .04다. 새 명령도 같은 방향의 .04여서 부동소수점 오차 범위에서 같다. approach/brake는 기존 command를 그대로 사용한다. 독립 CPU 검토의 1,980 조합에서도 기존 유효 보정의 최대 차이는 7.45e−9 m/s였다.

| lower 거리 m / bearing rad | 기존 command `[vx,vy,omega]` | 후보 command |
|---|---|---|
| 0 / 0 | `[0,0,0]` | 동일 |
| .049 / 0 | `[0,0,0]` | 동일 |
| .074 / 0 | `[0,0,0]` | 동일 |
| .075 / 0 | `[.04,0,0]` | 동일 (수치 오차 ≤1e−17) |
| .076 / 0 | `[.04,0,0]` | 동일 |
| .301 / .599 | `[.033036,.022553,0]` | 동일 |
| .301 / .600 | `[.033013,.022586,0]` | 동일 |
| .301 / .601 | `[0,0,0]` | `[.032991,.022619,0]` |
| .301 / −.601 | `[0,0,0]` | `[.032991,−.022619,0]` |
| .301 / π | `[0,0,0]` | `[−.04,~0,0]` |

기준 lower `.301m/.601rad`와 on-target `.049m/0rad`는 전체 49 관측의 차이가 0이었다. 후보에서는 실제 manager 관측 9..11만 달라져 최대 차이가 **.0329908224**이며, 나머지 입력 46개와 기존 on-target 관측은 그대로다. 입력 차원이 여전히 49이고 별도 goal 채널/phase/입력 배율을 추가하지 않는다.

## 보호와 검사

후보 한 줄을 역치환하면 기준 source 전체가 byte/AST 동일하다. 따라서 `_command` 내부의 arrival/approach 판정 및 파일의 나머지 reward/observation/config/termination 함수는 바뀌지 않는다. `docking.py`, `mission_speed.py`, `training_gate.py`, `rsl_rl_cfg.py`, `delivery_workflow.py`는 SHA 동일성을 별도로 확인했다.

104개 CPU 검사는 level 0..8 × float32/float64에서 phase 0/1의 bitwise 동일성과 phase 2/3/4의 방향·기존 유효 correction 보존을 포함한다. 거리 0, .049/.050/.051/.074/.075/.076/.299/.300/.301/2, bearing ±π/±π/2/±.599/±.600/±.601/0의 grid를 사용했다. norm≤.04(+1e−8 수치 허용), yaw 0, `.075` 내부 0, 좌우 부호·axis, yaw 회전·roll/pitch 불변, native goal/quaternion/관절 tensor 불변, 실제 49 관측 반영을 확인했다.

기준 delivery SHA: `0eecaddfa14fa299f64593195892b32b2a02d982b8cead745a6691362645bf5b`.

후보 delivery SHA: `cd1f211fd24ffeb95a75c747a45b422128d8e063bc8affe413f8389856e8a772`.

검사 후 실제 프로덕션 delivery SHA가 기준과 같은 것도 확인했다. 후보 준비/검증은 상태·가중치·옵티마이저·학습 횟수·GPU 프로세스에 손대지 않았다.

## 실제 적용 후 재검증과 실험 판단

현재 테스트는 workspace source에서 `_command` AST만 컴파일해 실제 production globals와 native math를 사용한다. production class/module을 monkeypatch하지 않는다. `LOADSHIFT_TEST_CANDIDATE=1`을 지우고 같은 테스트를 실행하면 실제 `DeliveryEnv._command`를 검사한다. root가 승인 범위에서 한 줄을 적용한 후 그 모드로 재검증할 수 있다.

```powershell
Remove-Item Env:LOADSHIFT_TEST_CANDIDATE -ErrorAction SilentlyContinue
& 'C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q\vendor\IsaacLab\.venv\Scripts\python.exe' -B -m pytest -p no:cacheprovider 'C:\Users\SSAFY\Documents\Codex\2026-10-02\task-3\test_lower_goal_correction.py' -q
```

가설은 lower 단계의 목표 밖 drift가 작은 위치 command로 다시 관측·교정된다는 것이다. 위험은 이전에 0이던 측방/후방 crouching command가 자세·접촉·화물 안정성에 미칠 영향이며, phase 4(done)에도 기존 `phase>=2` 범위가 적용된다. CPU 구조 검증으로 학습 개선을 확정하지 않는다. 기준 GPU 결과와 frozen checkpoint의 단일 변경 진단을 비교하고, regression이 없을 때 학습을 재개한 뒤 기존 전체 sweep·승급 기준을 유지한다. hold bonus 변경과 별도 실험으로 취급한다.
