# GUI 학습과 배 접촉 도착 심사

## 제자리 선회 정체 보상 교정 (2026-10-02, 4000 증거)

4000의 첫 전체2m 미션은 뒤쪽 측면 목표를 향해 선회하지 못하고 출발 부근2.13m에서 정체했다. 둘째는7.64초에 지지정지를 완료하고 실제로 굽혔으나 배간격12.98cm·hold0으로 실패했다. 각1200시계열과0..23.96초25native영상표본을 총괄이 직접 검토했다(연속재생 아님). 승급하지 않는다.

각속도 오차1.2rad/s에서 기존 지수 추종보상이.001576으로 포화되는 경로를CPU검사로 확인했다. 이것이 유일한 실측 원인이라는 뜻은 아니다. 접근중 제자리 선회명령에만 각속도 제곱오차 벌점 `turn_error`를 가중치0→−1로 추가했다. 정지선회오차1.2의 추가비용은−1.44/s, 명령일치는0이며 보행·제동·lower에는 적용하지 않는다. repair로 실제4097을 저장하고 같은정책·옵티마이저를continue/Detach로 재개했다. 신규 정책롤백·굽힘삭제 없이 단계카운터·seed·episode·화물·고정PPO·5ms·성공조건을 보존했다. 첫update/nativeframe 확인은 적용근거이며 효과는 다음새완료증거에서 확인한다. 경계를 기다리지 않는다.

## 제동 경계 명령 전환 교정 (2026-10-02, 3500 증거)

3500의 첫 전체2m 미션은7.5cm 주변에서approach/brake를반복해지지정지.5초를완료하지못했다. 둘째는실제굽힘·배간격5.81cm·11.9초유지를보였으나접근완료10.66초로8초제한을넘겼다. 총괄이완료증거무결성·각1200시계열·0..23.96초각25영상표본을직접확인했다(연속재생아님).

repair로실제3598저장후같은가중치·옵티마이저continue. 공유goal_velocity의명령정지위치7.5cm→5cm로좁혀기존지지정지반경안에2.5cm여유를만든다. DeliveryEnv의중복7.5cm정지덮어쓰기를제거한다. 지지정지반경7.5cm·발3개이상.5초·8초기한·낮춤중7.5cm정지/.04m/s보정·10cm/1초·고정PPO·5ms·25%0m연습은유지한다. 새정책교체/카운터롤백없음. 실제효과는다음새완료증거에서확인하며경계를기다리지않는다.

## 목표 직전 정체 교정 (2026-10-02, 3000 증거)

3000의 두 전체2m 미션은 낙상·화물이탈 없이 목표13.8/15.5cm 앞에서 정체했고 24초 모두approach였다. 해당 거리의 명령은약.095/.121m/s였다. repair로실제3089를저장한뒤 같은정책·옵티마이저로continue했다. 제동반경밖 접근명령최소값만.04→.20m/s로교정했으며 단계별최대속도·.075m정지반경·lower의.04m/s보정·고정PPO·5ms·성공기준은유지한다. 25%0m연습도유지한다. 첫재개업데이트와실제GUI확인은적용근거이며, 전체미션개선은다음새완료증거에서확인한다. 과거772/852심사는재실행하지않는다.

## 사용자 계약 (2026-09-30, 2026-10-01 갱신)

**최신10cm정정:** 사용자의 사진검토 요청에 따라 실제 배패드 바닥중앙 지면간격을10cm까지 허용하고, 높이보상목표를8cm로 둔다. 계약은 belly-near-ground-v2다. 원안/다리굽힘/발3개 .5초정지/저속/기울기/화물보존/1초안정유지/접근시간은 유지한다. 아래3cm는 이전변경기록이며 새판정에는10cm를쓴다. 새 manual-exam_852 결과로 승급 또는같은1단계재개를판단한다. 기존772실패증거는새성공으로고쳐쓰지않는다.

**최신 사용자 정정:** 배 패드의 실제 접촉은 선택 사항이다. 실제 pad 바닥 중앙을 몸통 위치·quaternion과 pad 오프셋으로 계산하고 실제 지면과의 간격 `belly_clearance_m`이3cm 이내(물리 수치 오차 -.5cm 허용), 원 안에서1초 안정 유지하면 성공이다. 보상 목표 간격은2cm. 기존 접근 속도·3개 발 .5초 지지 정지·다리 굽힘·저속·자세·화물 보존은 유지한다. 접촉력은 충격/위험 접촉 감시에만 사용하며 >1N 접촉을 성공의 필수 조건으로 쓰지 않는다. 아래 과거 접촉 필수 설명보다 이 정정이 우선한다. 새 계약 `belly-near-ground-v1`과 근접 수치가 없는 과거 증거는 새 성공으로 재해석하지 않는다.

**이번 요청의 즉시 승급 심사:** 772 저장정책을 별도 manual-exam_772/freeze로 동결하고 모든 이전단계 두 순회 영상을 먼저 만든다. 모든 미션 영상·수치·무결성 통과시 기존 promote/resume 핸드오프로2단계 카운터0 시작, 실패/불확실이면772에서1단계 continue한다. 일반10000승급 기준은 유지하며 이 사용자 요청은 `--manual-promotion-exam`으로 명시한다.

사용자 단계 **1..9**는 내부 지형 level **0..8**에 대응한다. 평지인 단계 1부터 시작한다. 단계 2..9는 경사·블록·돌, 후반에는 계단·정적 rubble를 새 seed로 생성하고 높이·경사를 증가시킨다. 지형 severity는 .02/.05/.09/.14/.18/.22/.26/.30이다. 도착에는 1m 정적 평면 패치를 지형 위에 두어 안정적인 배 접촉이 가능하게 한다.

**도착점 무작위화(2026-10-01):** 도착점의 고정 +X 배치를 제거했다. 평지는 환경마다 라운드 초기화 시 방향을 360도 범위에서 다시 뽑는다. 험지는 새 배치/map seed마다 방향을 뽑고 같은 방향에 실제 1m 도착 패치를 생성한다. 심사는 모든 trial에서 출발점부터 수평 거리 2m를 유지한다. 기존 평지 학습용 25% 근거리 연습은 거리 .1m를 유지하며 심사에 쓰지 않는다. 따라서 위치가 랜덤이라는 이유로 이동 거리를 짧게 만들지 않는다.

**노란 도착 표시와 접촉:** Newton 마커는 물리 모델에 추가되지 않는 렌더링 객체다. 기존 노란 원판도 충돌체가 아니며, 화면에서 접촉부를 가리는 문제를 줄이기 위해 선택 환경의 반경 .25m 테두리만 표시한다. 성공은 원판의 색·겹침이 아니라 실제 `base/belly_pad`와 ground의 센서 접촉력 >1N, 원 안 접촉 위치, 정지·다리 굽힘·안정 유지로 판정한다. 원형 표시 자체는 성공 조건이 아니다.

**구현과 보류:** 정적 지형 **9단계(level 0..8)는 구현**되어 있다. 동적 장애물·재난, 고난도 지각, Proposed 센서 이력 추정기, 통계적 최종 인증은 **보류(미구현)** 이며 잠금 상태다. 정적 단계 통과를 이들의 성능으로 보고하지 않는다.

**지속 파이프라인.** 학습은 하나의 자율 GUI 파이프라인이다. 500·10000 경계에서 끝나거나 하트비트·승인을 기다리지 않고 증거 생성 직후 학습을 이어 간다. 완료 PPO 업데이트는 **단계별(stage-local)** 로만 센다. 전체 누적 카운터는 없으며 승급하면 새 단계의 카운터가 0에서 시작한다. 한 업데이트는 고정 프로필의 8192 환경 × 32개 제어 전이(262144개)이고 물리 timestep·에피소드 횟수와 구분한다. GUI에는 1개 환경을 표시하고 증거 평가는 단일 환경으로 수행한다. 중간 정지는 `interrupt_123.pt`로 구분한다. 2026-10-01 이전 실행은 모두 단계 1이므로 과거 문서의 누적 500·1000·1500은 단계 1의 단계별 카운터와 같다.

**경계 증거: 파이프라인은 만들기만 한다.**

- 단계별 완료 업데이트가 **500의 배수**일 때: 정확한 동결 `model_<N>.pt`와 그 정책의 **현재 단계 새 시드 전체 2m 미션 2개**(`current-stage`). 완전한 영상·시계열·수치를 남긴다.
- **10000의 배수**일 때: 위에 더해 같은 pt로 **단계 1..현재를 두 번씩**(1→…→현재→1→…→현재, `full-sweep`). 매 미션 새 평가 seed, 해당 난이도의 랜덤 맵·화물 초기 위치를 쓰고 평가 중 가중치를 학습하지 않는다. 평가 시드는 학습과 별도 namespace다.
- 파이프라인은 pass/fail 판정이나 승급을 **하지 않는다**. 두 번 평가는 빠른 운영 증거이며 통계적 일반화 인증이 아니다. 최종 성능 검증은 별도의 많은 시드 평가로 남긴다.

**판정: 외부 30분 하트비트.** 가장 최근 *완료된* 500 증거는 현재 단계의 **유지(maintain)/교정(repair)** 에만 쓴다. 가장 최근 *완료된* 10000 증거만 **유지/교정/승급(promote)** 에 쓴다. 승급에는 단계 1..현재의 두 순회 전 미션이 영상과 수치를 모두 통과해야 한다. 500 증거는 승급에 쓰지 않는다. 실패·보류·불확실이면 같은 단계에서 계속 학습한다. 승급 후 새 단계의 카운터는 0에서 시작하며 계보(시드·episode·질량·원본 해시)를 보존한다. 이전 3-trial/3×100 계약과 매 500 두 순회 승급은 이 사용자 결정으로 대체했다.

**승급 경로와 핸드오프.** `review`와 `promote`는 완료된 정식 경로 `<run>/model_<N>/full-sweep`(통과한 10000 증거)에만 쓴다. 살아 있는 파이프라인이 요청을 유효하다고 보면 같은 업데이트를 끝내고 최신 체크포인트를 저장한 뒤 `stage-handoff.json`을 쓰고 `awaiting_stage_change`로 끝난다. 이 상태는 오류가 아니다. 이 run은 `continue`·`correct`·`train`으로 이어 가지 않고, `promote`가 출력한 `resume_run`에 `resume --gui --run <resume_run>`을 `-Mode Detach`로 실행한다(사용자 stop이 남아 있으면 명시적 재개 뒤에만 `--resume-user-stop`). 요청은 같은 단계의 가장 새 하위 run으로 전달되며 그 run이 이미 끝났어도 받아 둔다. 다음 단계 해금(`curriculum-state.json`)은 유효한 핸드오프 또는 `resume` 시점에 커밋되므로 `promote` 직후에 해금이 없어도 정상이다. 핸드오프는 한 번만 소비된다. 소비한 child가 핸드오프에 기록되고 같은 핸드오프의 두 번째 `resume`은 기존 `stage-*` run을 알리며 거부된다. 하트비트는 시작 뒤 새 단계 run의 단계별 카운터 0, 계보 보존, 핸드오프 소비 기록을 확인한다. 검토한 동결 pt는 자기 자신만 보증하고 새 단계는 승급 시점의 최신 저장 체크포인트에서 시작한다.

**마지막 단계(9).** 단계 9의 10000 증거가 통과하면 교육과정 완료로 보고하고 결정은 **유지(maintain)** 다. `promote`를 호출하지 않고 학습을 멈추지도 않는다(중단은 사용자만).

**라이브 증거 검토.** 증거 검토는 파이프라인을 멈추지 않는다. 구체적인 결함이 확인되면 `repair --run <run>` 핸드오프를 보낸다. 파이프라인이 다음 업데이트 경계에 저장하고 `awaiting_correction`이 되며, 수정·영향 검사 뒤 `continue`/`correct`로 같은 단계를 다시 시작한다. 결함이 없으면 아무것도 보내지 않는다.

이 문서의 계약·절차 설명(승급 경로, 복구, 물리·제어 수정 포함)은 코드 구현·검증 상태가 아니라 계약이다. 구현·검증 상태는 devlog의 새 번호를 따른다.

## 성공 동작과 측정

`approach → brake → lower → hold → done`

- 기본 전방 2m 노란 원으로 보행한다.
- 안쪽 7.5cm(공유 `BRAKE_RADIUS`, 이전 15cm)에서 수평 속도 <.05m/s, roll/pitch ≤10°, 발 3개 이상 지지로 .5초 정지해야 `lower`가 열린다.
- **PPO가 다리를 굽혀** 낮춘다. 관절·몸통 pose를 강제로 쓰는 도착 연출은 없다. 굽힘 보상은 기본 HFE/KFE 위치의 3.6배를 목표로 하며 성공은 각 다리 |HFE|≥.85rad, |KFE|≥1.7rad를 요구한다.
- 도착 보너스/실패 비용은 각 ±200의 이벤트 값이다. native RewardManager의 dt 곱셈을 보정해, 성공 대신 굽힘 보상을 계속 받는 방향을 줄인다. 실제 학습 효과는 경계 영상으로 검토한다.
- 반경 25cm 안에서 **배 충돌 패드의 실제 지면 접촉**을 요구한다. Newton shape sensor가 배 패드와 ground의 normal force와 힘 가중 평균 접촉점을 측정한다. 패드는 base 아래의 30×18×2cm 충돌 형상이며 별도 질량·구동기가 없다.
- 접촉 >1N, 접촉 직전 선속도 ≤.15m/s, 접촉 힘 ≤1800N, 전신 선속도 <.05m/s, 각속도 <.2rad/s, 자세 ≤10°를 **1초 연속 유지**한다. `src/loadshift_q/docking.py`의 값은 시뮬레이션 조정값이며 실물 안전성 검증이 아니다.
- 이동 중 몸통 접촉, 원 밖 접촉, 정지/굽힘 없이 배부터 부딪히기, 충격 초과, 화물 이탈, 24초 시간 초과는 실패다. 평가 전체 기울기 >45°도 실패다. 정상 배 접촉과 `unsafe_body_contact`를 구분한다.

`visual-review.json`에 모든 미션·시각별로 목적지 이동, 발 지지, 정지, 다리 굽힘, 접촉·유지, 화물 보존을 검토한 근거를 남긴다. 실제 연속 재생과 시간 전체의 프레임 표본 검사를 구분하고 시점이 부족하면 `uncertain`으로 둔다. 대표 성공 장면이나 평균 보상으로 승인하지 않는다. 이 검토와 판정은 하트비트가 쓴다. 파이프라인 증거에는 판정이 없다.

## 물리·제어 수정 (2026-10-01, production 미적용)

model_1500의 정지 진단(CPU 재생)에서 구동기 토크, 관절 한계, 자기 충돌, 패드 형상, 센서 어느 것도 마지막 몇 cm를 막지 않았다. 정지 자세의 첫 패드 접촉이 패드 뒤쪽 모서리에 닿아 목표에서 최대 약 0.265m(원 반경 .25m 초과)가 될 수 있었고, 정지 반경과 높이 잠재값이 접촉으로 이끌지 않았다. 아래 수정은 정지 지오메트리와 보상 기준을 접촉 쪽으로 모으며 **성공 기준은 완화하지 않는다**.

- **제동 반경:** 공유 `BRAKE_RADIUS`는 .075m이며 phase 진입·정지 명령에 함께 쓴다. 현재 접근 명령은 `mission_speed.speed_for_level(level)`이고 반경 안에서 0이 된다. 이전 .35m/s CPU 측정은 당시 코드의 근거이며 현재 속도 검증으로 사용하지 않는다. 스크립트 관절·자세 쓰기는 없다.
- **높이 잠재값:** 기준을 시각 marker가 아닌 **실제 지면 높이**로 바꿨다(marker는 평지 +.02m, 험지 +.04m). 몸통 높이 잠재값의 최댓값은 패드 바닥 높이 `PAD_BOTTOM` .115m(평평한 패드의 실제 접촉)이며 평지와 험지가 같다(이전 평지 .135m, 험지 .155m). 지면 높이는 `set_goal_ground_height`로 갱신하고 험지는 조회한 패치 높이를 쓴다. 보상 가중치는 그대로다.
- **화물 보상:** `cargo_motion`은 순진한 `v_cargo − v_robot_root`가 아니라 보정된 상대 속도(`cargo_relative_velocity`, 몸통 회전 ω×r 보정)를 쓴다.
- **트레이 마찰:** 트레이 바닥·네 벽에 화물과 같은 마찰(동적 .08, 정적 .12)을 결합했다(이전 1.0). MJWarp가 두 형상을 `max(μ)`로 섞으므로 유효 화물-트레이 마찰이 1.0 → .08이다. 발·배 패드는 1.0 그대로이고 화물은 8kg 자유 6-DoF, 상자는 1kg 고정이다. 자산 버전 2를 환경 생성 때 감사하며 낡은 자산은 거부한다.
- **불변:** 49 actor 입력 배치와 Adam 상태 형상(목표 관측을 추가하지 않았다), 성공 원 반경 .25m, 정지 <.05m/s·발 3개 이상·.5초, 굽힘 |HFE|≥.85/|KFE|≥1.7rad, 접촉 >1N·접촉 직전 선속도 ≤.15m/s·힘 ≤1800N, 전신 속도 <.05m/s·각속도 <.2rad/s·자세 ≤10°, 1초 유지.
- **적용 상태:** 위는 코드·자산 수정이다. production run이 실제로 이 수정으로 학습을 시작할 때에만 적용된 학습 수정으로 `docs/trainlog`에 이전→이후 값과 함께 기록한다(root). 테스트·스모크·시작만으로는 기록하지 않는다. 학습 효과와 GPU 동작은 UNVERIFIED다. 진단에서 남은 미설명 정지 종료(비패드 몸통 접촉 대 반경 판정)는 첫 재개 구간의 GPU 증거로 분류한다.

## GUI 스킬과 실행

스킬: [.agents/skills/loadshift-gui-learning/SKILL.md](../.agents/skills/loadshift-gui-learning/SKILL.md).

```powershell
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Install
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Start
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Heartbeat
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode DryRun
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Check
```

컨트롤러는 **gpt-6.1-sol / high / service_tier=default**를 명시하고 데스크톱 bundled CLI를 우선 쓴다. 일반 PATH CLI가 요청 모델을 지원하지 않으면 다른 모델로 바꾸지 않고 오류를 보고한다. 스킬은 현재 대화의 모델을 바꾸지 못하며 하트비트 도구도 모델 필드를 받지 않아, 하트비트가 위 실행기로 실질 평가·교정 작업을 전달한다. 한 프로젝트에 컨트롤러 하나와 GPU 작업 하나만 둔다.

**컨트롤러 수명(2026-10-01 수정).** 컨트롤러 잠금(`controller.lock`)과 GPU 잠금(`gpu.lock`)은 별개다. 2026-10-01 07:17에 컨트롤러 CLI가 `turn.completed`를 냈는데도 런처와 CLI가 GPU 학습이 끝나는 08:10경까지 잠금을 쥐고 있었다. 컨트롤러가 `Start-Process`로 학습 프로세스를 시작했고(`-RedirectStandardOutput/-RedirectStandardError`, 실행 로그로 확인), 이런 시작은 `bInheritHandles=TRUE`에 핸들 목록이 없어 상속 가능한 모든 핸들을 하위로 넘긴다. 하위 프로세스가 파이프 핸들을 쥐면 파이프 EOF가 하위 종료까지 오지 않는다는 점을 가짜 하위 프로세스로 재현했다(실제 Codex 체인의 핸들 보유는 직접 관측하지 않았다). 수정 내용:

- 런처는 Codex를 파이프 없이 시작한다. stdin은 프롬프트 파일, stdout/stderr는 로그 파일이고 상속 핸들은 이 셋으로 제한한다(`CreateProcess` 핸들 목록). 대기는 프로세스 핸들로 하며 파이프 EOF를 기다리지 않는다. 이벤트는 로그 파일에서 읽어 그대로 출력한다.
- `turn.completed`/`turn.failed` 이후 `-TurnGraceSeconds`(기본 30초) 안에 CLI가 스스로 끝나지 않아도 런처는 기다림을 끝내고 잠금을 놓는다. 끝난 컨트롤러와 그 하위 프로세스(GPU 학습 포함)는 **종료하지 않으며**(하위 학습이 컨트롤러에 묶여 있는지 확인할 수 없으므로) 남은 PID를 `controller-state.json`의 `lingering_after_turn`에 기록한다. 턴 이벤트 전에는 아무리 오래 걸려도 잠금을 회수하지 않고(두 번째 런처는 `Another controller is active`로 끝난다), 사용자가 런처를 중단(Ctrl+C)했을 때만 턴이 끝나지 않은 컨트롤러를 함께 끝낸다.
- GPU 학습은 `-Mode Detach`로 시작한다: 호출자의 핸들을 상속하지 않고 로그 파일만 연결하며(가능하면 job에서 breakaway), `-StartupSeconds`(기본 10초) 동안만 생존을 확인해 JSON(`pid`는 venv `python.exe` 런처이고 실제 학습 PID는 `active-run.json`)을 반환한다. 시작 직후 종료하면 exit 2와 stderr tail을 준다. 학습은 이 반환 뒤에도 살아 있다.
- 상태: `runs/delivery/controller-state.json`(런처·CLI PID, 명령줄, 이벤트·종료·잠금 해제 시각, `lingering_after_turn` 여부)과 `controller-<시각>.jsonl/.prompt.txt/.jsonl.stderr`.
- 확인: `-Mode Check`는 가짜 컨트롤러와 가짜 GPU 하위 프로세스로 위 동작 24개를 Windows PowerShell 5.1과 PowerShell 7에서 검사한다(Codex API·GPU·프로젝트 상태 미사용). 구 방식 재현에서 하위 프로세스가 파이프를 쥐면 런처는 20.4초 대기했고 새 방식은 0.3초에 반환했다. 실제 컨트롤러 턴에서의 확인은 별도다(UNVERIFIED).

```powershell
$py = (Resolve-Path vendor/IsaacLab/.venv/Scripts/python.exe).Path
& scripts/gui_learning.ps1 -Mode Detach -Program $py -StdoutLog "$run/train.stdout.log" -StderrLog "$run/train.stderr.log" `
    -ProgramArguments 'scripts/delivery_workflow.py','continue','--gui','--run',$run
```

Newton GUI는 표시되고 콘솔만 숨긴다. PID/run/evaluation 경로는 `runs/delivery/active-run.json`에 기록되며, 컨트롤러는 시작·첫 업데이트·GUI frame을 확인하고 반환한다. 500·10000까지 기다리지 않는다.

```powershell
. .\scripts\env.ps1
# 새 run: 공식 교사 정책에서 시작한다. --checkpoint는 공식 교사 정책만 받는다
python scripts/delivery_workflow.py train --gui --run runs/delivery/my-run --stage 1
# 같은 단계 이어 가기·롤백: 현재 delivery 정책은 continue/correct만 받고, 사용자 stop 뒤에는 --resume-user-stop
python scripts/delivery_workflow.py continue --gui --run <source-run>
python scripts/delivery_workflow.py correct --gui --run <source-run> --checkpoint <official-teacher-or-current-policy>
python scripts/delivery_workflow.py repair --run <run>      # 코드·물리 교체 handoff: 업데이트 경계에서 저장
python scripts/delivery_workflow.py stop --run <run>        # 사용자 stop
# 500 증거(현재 단계): 읽기 전용 완전성 확인, visual-review.json 작성, gate 기록(승급 불가)
python scripts/delivery_workflow.py verify --run <run>/model_<N>/current-stage
python scripts/delivery_workflow.py review --run <run>/model_<N>/current-stage
# 10000 증거(단계 1..현재 두 순회): 같은 순서, 통과하고 단계 < 9이면 승급
python scripts/delivery_workflow.py verify --run <run>/model_<N>/full-sweep
python scripts/delivery_workflow.py review --run <run>/model_<N>/full-sweep
python scripts/delivery_workflow.py promote --run <run>/model_<N>/full-sweep
# 승급 뒤: promote가 출력한 resume_run에서 새 단계를 시작한다(-Mode Detach로)
python scripts/delivery_workflow.py resume --gui --run <resume_run>
```

위는 현재 CLI 진입점이다. `<run>/model_<N>/<scope>`가 정식 동결 경로이며 `review`/`promote`는 그 증거 폴더(또는 증거 하나만 가진 `model_<N>` 폴더)를 받는다. 동결 pt의 독립 `evaluate --checkpoint <model_<N>.pt>`는 그 pt 옆의 정식 경로에 쓰므로 `verify`·`review`가 통과한다(GPU 잠금이 필요하므로 파이프라인이 도는 동안에는 쓰지 않는다). 지속 파이프라인의 증거 생성 방식과 파일 이름은 `scripts/delivery_workflow.py`와 `src/loadshift_q/training_gate.py`를 따른다. `promote`는 검토를 통과한 10000 `full-sweep` 증거에만, 단계 9 미만에서만 허용된다. 최종 구현 단계 9에서는 승급 없이 같은 단계의 학습이 계속되며 미구현 단계 10은 열리지 않는다.

## 증거 레이아웃과 완전성

실행 폴더 아래에 경계마다 `model_<N>.pt`와 `model_<N>/freeze.json`(동결 기록)이 있고, `model_<N>/current-stage/`(500)와 `model_<N>/full-sweep/`(10000)에 `evaluation.json`, trial별 mp4·timeseries·episodes가 쌓인다. 증거 디렉터리의 **마지막 쓰기**가 `READY.json`이며 파일 목록·크기·SHA-256을 담는다.

- `READY.json`이 있고 목록의 해시가 실제 파일과 일치하며 `freeze.json`·체크포인트 해시와 맞아야 **완료된 증거**다. `WRITING.json`, `*.partial-*`, `FAILED.json`, `INTERRUPTED.json`이 있거나 해시가 다르면 소비하지 않는다.
- `<run>/evidence-index.json`(`active-run.json`의 `evidence_index`/`latest_complete`)과 `state.json`(`evidence_pending`, `next_boundary`)이 최신 완료 증거와 대기 중인 증거를 가리킨다. 하트비트는 그래도 `READY.json` 해시를 직접 확인한다.
- 하트비트는 아직 쓰는 영상·pt를 읽지도 복사하지도 않는다. 가장 최근 완료된 500/10000 증거를 쓰고, 더 새로운 경계가 쓰는 중이면 기다리지 말고 이전 완료본으로 판단한다.
- 영상은 고정된 native framebuffer에서 1280x720으로 기록한다. 크기가 다른 프레임이나 빠진 프레임이 있는 녹화는 완료가 아니며 `READY.json`을 받지 못하고 `*.partial-*` 시도로 남아 다시 시도된다.
- 게시는 완료된 모든 500 경계를 대상으로 하며 학습 중에도 한다. pt를 먼저 `pending`으로 올린 뒤 영상을 올린다. 실패·미판정 증거도 보존한다. 경로와 `publication.json` 필드는 `AGENTS.md`를 따른다.

## 실패 교정과 하트비트

보행이 정상이고 도착 동작만 미학습이면 `continue --gui --run <source-run>`으로 **같은 난이도의 가중치·optimizer를 유지**해 보완한다. 보행이 퇴행하면 `correct --gui --run <source-run> --checkpoint <official-teacher-or-current-policy>`로 롤백한다. 500 이전 진단 pt와 실패·보류 리뷰도 교정·재개에 사용하며, 영상/수치는 진단 근거로 남긴다. 롤백에는 검토된 기본 보행/정상 정책을 우선 선택한다. 두 경우 모두 원본의 실제 단계별 완료 수·시드·episode·질량·원본 해시를 보존한다.

비정상 종료(프로세스 kill, 크래시, 전원)는 `state.json`에 항상 기록되는 **마지막 durable 체크포인트와 그 자체의 업데이트 수**로 복구한다. `continue`/`correct`는 실제로 알려진 마지막 단계별 완료 수·episode·seed·질량을 보존하되, durable 정책이 그보다 오래됐으면 그 차이(잃은 가중치 업데이트 수)와 복원 정책 수를 child 기록에 **롤백**으로 남기고 오래된 가중치를 현재 가중치처럼 표기하지 않는다. 카운터는 조용히 되돌리지 않는다. 롤백은 production에 실제로 적용될 때 교정으로 기록한다. 재시작은 같은 단계의 이전 경계 중 증거가 없거나 실패한 범위를 소스와 같은 단계 조상에서 찾아 다시 만든다(경계가 아닌 중단점에서 재시작해도). 이미 끝난 run에 보낸 `stop`도 사용자 정지로 기록되고, `continue`/`correct`/`resume`은 소스 run의 stop 요청을 사용자 정지로 본다(`--resume-user-stop` 없이는 시작하지 않는다).

**학습 중단 권한은 사용자에게만 있다.** 반복 낙상/이탈·목표 정체는 `correction_needed` 신호로 기록하며 학습 루프를 중단하지 않는다. 교정 횟수 제한은 없다.

GUI save-stop, 사용자 stop 파일, Ctrl+C는 `user_stopped=true`로 보존하고 명시적 사용자 재개 전에는 다시 시작하지 않는다. 사용자 중단을 명시적으로 재개할 때만 `--resume-user-stop`을 쓴다. 코드/물리 교체는 `repair --run <run>`으로 마지막 완료 업데이트를 저장해 `awaiting_correction`으로 넘기고 수정·영향 검사 후 재시작한다. 오류도 복구 요청이며 다음 하트비트가 처리한다.

30분 하트비트는 위 실행기로 한 번의 제한된 결정을 한다.

- 살아 있는 파이프라인에는 개입하지 않는다. 가장 최근 완료된 **500** 증거의 영상·전체 시계열을 검토해 도착 미학습·보행 퇴행·물리/관측 오류를 구분하고 유지 또는 교정한다. 검토만으로 stop하지 않으며 구체적 결함은 `repair` 핸드오프로 보낸다. 500 증거로는 승급하지 않는다.
- 가장 최근 완료된 **10000** 증거는 위에 더해 유지/교정/**승급**을 결정한다. 승급은 정식 경로 `model_<N>/full-sweep`에 `review`와 `promote`를 한 번만 실행하고, 파이프라인이 `awaiting_stage_change`로 핸드오프하면 `resume --gui --run <resume_run>`(Detach)으로 새 단계를 카운터 0부터 시작한다. 단계 9에서는 승급 없이 교육과정 완료로 보고하고 유지한다.
- 완료된 500 경계의 미게시 산출물을 게시한다. 실패하면 보존하고 다음 하트비트에서 재시도하며 학습의 수정·재시작은 계속한다.
- 변화가 없으면 조용히 대기한다. 예약 설정과 첫 실제 예약 실행 성공은 구분한다. 코드·물리·asset 교정은 GPU 종료 후에만 한다.

## 자원 선택

기존 평지(단계 1) 8192 환경 500 업데이트 관측: **NVIDIA 전체 VRAM 약 4.45GB**(root의 `nvidia-smi` 관측), **약 40.9k transitions/s**(`heartbeat-continue.stdout.log` 업데이트 1001..1500의 중앙값 40,922). 같은 로그의 Torch 예약 peak는 756MiB이므로 **Torch 수치로 전체 VRAM을 추정하지 않는다**(Warp 버퍼·CUDA 컨텍스트·GL은 별개다). 이 한 점으로 최대 효율을 주장하지 않는다.

사용자가 측정과 안전한 추천을 승인했다. `scripts/resource_probe.py`는 기존 `train --gui --smoke-updates --num-envs` 경로로 8192와 12288을 **같은 프로필·코드**로 순차 측정한다.

```powershell
. .\scripts\env.ps1
python scripts/resource_probe.py --plan         # 사전 검사와 정확한 명령, 실행 없음
python scripts/resource_probe.py                # 8192 → 12288, 각 20 업데이트, 출력 runs/probes/resource-<시각>/
python scripts/resource_probe.py --self-test    # 가짜 자식 프로세스만, GPU 학습 없음
```

- 측정: NVIDIA **전체** VRAM peak(`nvidia-smi`, 모든 프로세스 포함)와 Torch 예약 peak를 따로 보고하고 나머지(Warp·CUDA 컨텍스트·GL)는 `unattributed_delta_mib`로 둔다. RAM(작업 집합), GPU 온도·사용률·전력, GUI 응답(`WM_NULL` 왕복·무응답 판정·최장 정지), 업데이트 수와 업데이트 시간.
- 독점: 프로젝트 GPU 작업은 한 번에 하나다. 사전 검사와 probe 사이마다 GPU가 유휴(사용률 ≤ 25%, 이미 쓰는 VRAM ≤ 1536MiB)이고 외부 compute 프로세스가 없어야 하며, 다른 delivery workflow·probe가 돌거나 `gpu.lock`/`controller.lock`이 잡혀 있으면 거부한다. 어떤 샘플에서든 외부 compute PID가 보이면 그 probe는 비교 불가(non-comparable)로 표시하고 협조적 stop으로 끝내며 순서를 중단하고 추천하지 않는다. 외부 작업은 절대 종료하지 않는다.
- 사람 stop: probe의 사람 stop(GUI 저장·종료, 창 닫기, Ctrl+C, stop 요청)은 순서를 끝내고 다음 후보를 시작하지 않으며 추천하지 않는다. VRAM·온도·RAM 한계나 timeout은 기존 협조적 stop으로 끝낸다. 운영을 재시작하지 않는다.
- 해시와 드리프트: 프로필, `delivery_workflow.py`, `delivery.py`, `docking.py`, `training_gate.py`, `build_asset.py`, `terrain_lookup.py`, 생성 자산(`anymal_c_box.usda`)을 기록한다. 생성 자산은 `setup()`이 없거나 낡았으면 만들므로 첫 probe에서만 바뀔 수 있고(처음에 없었다면 `missing`으로 보고한다) 이후 probe는 첫 probe 뒤 해시와 같아야 한다. 코드·프로필·자산이 바뀌면 순서를 끝내고 부분 보고서·샘플·사유를 남기며 추천하지 않는다. 보고서와 샘플은 probe마다 즉시 저장하고 상태(`complete`, `refused`, `gate_failed`, `human_stopped`, `invalid_drift`, `non_comparable`, `probe_failed`, `error`)와 사유를 적는다.
- 포인터: smoke/probe run은 production `active-run.json`을 쓰지 않는다(workflow가 건너뛴다). 방어로 probe가 자기 폴더를 가리킨 포인터만 이전 바이트로 복원하고, 바뀌지 않았으면 쓰지 않으며, 더 새로운 production·외부 포인터는 그대로 둔다.
- 추천은 참고용이다. 기본 한계: 총 VRAM ≤ GPU의 85%·여유 ≥ 1024MiB, GPU 최고 ≤ 83°C, GUI 무응답 판정이 8192보다 늘지 않고 최장 정지가 4초 미만(8192가 이미 더 길면 그 이하), 처리량 이득 ≥ 5%. 선택은 root가 하며 **`configs/gui_learning.json`은 실제 측정이 정당화하고 root가 선택하기 전에는 바꾸지 않는다.** 다른 하이퍼파라미터는 고정이다. `num_envs` 변경은 프로필 해시를 바꾸므로 명시적 프로필 수정·repair handoff·같은 단계 재시작이 필요하다.
- **범위 한계:** 이 측정은 평지 단계 1 한정이다. 험지(단계 2..9)는 전역 collision geometry 재구성과 메모리가 따로 들므로 평지 결과로 험지 처리량·VRAM 여유를 주장하지 않고 9단계 전체의 최댓값도 추측하지 않는다(UNVERIFIED). 험지 측정은 해당 단계 잠금 해제 후 별도로 한다. 실제 GPU 측정 결과는 아직 없고 추천은 root의 실제 최종 측정을 기다린다. 고정 8192 프로필은 그대로다.

`resource-probe-*` 폴더는 벤치마크이며 교정·재시작의 원본이 되지 않는다.

## 범위와 과거 결과

- 로봇 52.1kg, 고정 상자 1kg, 독립 화물 기본 8kg. 전체 바닥+4벽 collider와 FREE 화물이며 pose는 에피소드 초기화 때만 쓴다.
- 공식 48입력 보행 가중치의 기존 열을 보존하고 도착 단계 입력 1열을 0으로 추가한다. 12관절 순서도 유지한다. 새 스키마 `delivery49-bellydock-v2`는 기존 운송 정책과 호환되지 않는다. 기존 무적재 보행 검토는 초기 보행 가중치의 근거로만 쓴다.
- 독립 GPU 환경과 각각의 배 접촉 상태를 사용한다. 평지는 native 부분 reset으로 화물을 다시 무작위 배치한다. 험지 훈련은 한 세계가 끝나도 바로 reset하지 않고 그 세계를 종료 상태(보상·전이 없음)로 두었다가 **모든 세계가 종료된 뒤** 새 seed의 실제 collision mesh로 batch 지도를 다시 만든다. 진행 중인 건강한 미션을 다른 세계의 실패 때문에 timeout으로 자르지 않고, 에피소드 수와 기록은 세계마다 한 번씩만 센다(도착·실패 이벤트 보상도 종료 스텝에 한 번만 준다). GUI에 보이는 세계가 끝나면 진행 중인 다른 세계로 바뀐다. 남은 상한은 전역 geometry 재구성 비용과 메모리이며 **측정하지 않았다**(UNVERIFIED). 목표 지면 높이 조회는 `loadshift_q.terrain_lookup.surface_heights`의 색인 일괄 질의로 env 수 × 전체 face 스캔을 줄였다(원래 질의와 같은 값, CPU 대조 검사). 평지와 증거 평가는 이 경로를 쓰지 않는다. 현재 단계 80%, 이전 열린 단계 20%를 유지한다.
- simulator velocity를 사용하는 B0 기반이며 Proposed 센서 이력 추정기 완성을 뜻하지 않는다. 정적 rock/rubble는 붕괴·진흙·자갈 물리가 아니다.
- 이전 무적재 보행 3/3, 이전 첫 500 운송 0/3, 정지 제어 수정 후 2/3은 **배 접촉 성공 근거가 아니다**. 새 실행 근거는 devlog의 새 번호를 따른다.
- 2026-09-30 이전 계약의 "매 500 두 순회 승급" 심사 결과는 과거 근거로 읽는다. 현재 계약은 500=현재 단계 증거, 10000=전 단계 두 순회 증거와 승급이다.

## 2026-09-30 고정 설정과 GUI 수정

`configs/gui_learning.json`: 8192 environments, rollout32, epochs4, minibatches4, LR .0001 fixed, clip .1, entropy .001, CPU threads8, nconmax64/njmax256. 새 checkpoint와 manifest에 값·SHA-256을 저장한다. 하트비트는 이 설정을 바꾸지 않으며 다른 LR은 CLI에서 거부한다. 사용자 지시 없이 재튜닝하지 않는다.

새 scene의 visual shape 로딩을 명시해 재사용 GL 창에서 로봇이 사라지는 원인을 제거했다. 평지는 scene을 매번 만들지 않는다. optimizer minibatch마다 native render/event 처리를 하고, 이전 환경 UI callback을 제거하며 observation live plot은 비활성화했다. GUI 미리보기는 네이티브 framebuffer에서 얻는다.

기본 보행 정책으로 퇴행한 정책을 교정하고 초기 탐색 표준편차 .15로 적용한다. 공식 보행 action과의 차이를 approach/brake에서만 벌점으로 준다. 굽힘/배 높이 보상은 잠재값의 변화량으로 바꿔 같은 자세에서 계속 받지 못한다. 평지 학습의25%는 목표까지 .1m에서 시작해 정지·굽힘·배 접촉을 연습하고 나머지는2m 미션을 수행한다(2026-10-01: 정지 반경이 .075m가 되어 이 시작점은 반경 .025m 바깥이므로 짧게 걸은 뒤 멈춘다). 증거 평가는 전부2m이며 성공 기준은 완화하지 않았다. 성공 여부는 경계 영상과 접촉 시계열로 판단한다.

컨트롤러는 시작 시 프로세스·첫 업데이트·GUI frame만 확인하고 반환한다. 이후 500·10000 경계 증거의 검토·수정·재시작·게시는 30분 하트비트가 수행한다.

## 2026-10-01 추가 운영 기준

GPU 배치 학습과 CPU 1환경 실시간 정책 미리보기를 분리한다. 화면의 표시 정책 버전과 주 학습 업데이트 수를 구분하며, 정식 판정은 500/10000 동결 정책의 전체 2m 영상·시계열로 한다. 상자는 로봇에 고정된 기존 관절을 유지하고 화물은 자유 물체다. 유리 면과 지지대는 표시를 개선한다.

2m 접근과 기존 .5초 지지 정지 완료의 제한은 `8 + 1.5 × level`초(`level=단계-1`)이다. 명령 속도는 `0.55 / (1 + 0.08 × level)` m/s이고 접근 시간 비용을 학습에 반영한다. 다리 굽힘·배 접촉·1초 안정 유지 기준은 별도로 유지한다. 속도 수치가 없거나 기한을 넘긴 정식 미션은 승급에 사용하지 않는다. 80/20은 배치 재생성 시 단계 추첨 확률이며 학습 시간이나 유효 샘플 비율이 아니다.

생성 위치는 실행 루트의 `artifact-paths.json`, 설명은 [산출물 경로](ARTIFACT_PATHS.md)를 따른다. GUI 미리보기 정책은 정식 산출물이 아니다.

- 2026-10-01 미리보기 정정: 20ms 표시 물리에서 NaN이 실제로 발생했다. 현재 CPU 미리보기는 학습과 같은5ms/4substeps이며 비유한 관측·위치는 새 세계로 복구한다. 이전25.87FPS 측정은 안정성 보장이 아니다.

## 실제GPU학습화면 최우선정정

사용자의명시적정정에따라CPU정책미리보기를비활성화했다. --gui는실제8192GPU배치의선택env(기본0)의같은로봇/상자/자유화물/지형/목표/접촉상태를표시한다. 별도물리/정책추론을표시하지않는다. rollout/PPO최적화/경계영상생성상태와완료업데이트/env번호를표시한다. 실제학습물리는변경하지않고renderer만연결한다. 앞서CPU모드/FPS설명은폐기된방식의기록이다.


## 목적지 명령 정체 교정 (2026-10-01)

방향을먼저맞추고전진하며제동반경근처에서속도를줄인다. 2m접근명령.55/(1+.08*level)는최대값이고, 뒤쪽먼목표는회전최대1.2rad/s·정렬오차.6rad이내가될때까지이동을멈춘다. .3m이내에서yaw명령을줄이고제동근처최소이동명령.04m/s를써서불연속.55→0명령을완화한다. 낮춤단계에도최대.04m/s의목표방향신호를기존49차원관측에유지해원밖으로밀렸을때보정할수있게한다. 성공반경·8초접근·지지정지·다리굽힘·10cm/1초·화물조건과고정PPO/5ms는변경하지않았다.

학습terminal자료의mission_distance는실제라운드초기거리다. .1m연습이2m주행정체를가리지않도록최근전체10회중8회가80%이상거리를남기고실패하면정체경고를기록한다. 하트비트는같은완료증거를중복검토하지않고새완료본/원인확인/실제수정만수행한다.


## 반복 문제에 주도적 개입 (사용자 정정)

하트비트/총괄은 단순한 성공·실패 판정자가 아니다. 반복 정체·낙상·보행 퇴행에는 코드 결함뿐 아니라 보상·학습전략·관측·제어·정책의 원인을 확인하고 실제 교정을 적용한다. 첫실행 확인 후 반환하고 다음 새 증거로 효과를 검토하며 반복 문제를 유지 보고로 방치하지 않는다. 고정프로필·물리·성공/승급 조건을 임의 완화하지 않는다.

2000 이후 교정: 접근 시간 벌점.5→2/s, gait_anchor.5→2. actual reward/config 경로에서 정지 상태의 velocity tracking+time subtotal +.5016/+.9936이−.9984/−.5064로 바뀌었다. 전체보상이나 미션성공을 CPU 검사로 증명한 것이 아니다. 2308까지의 원본을 저장한 뒤 공식 정책으로correct했고 actual stage count는2308, 교체시 custom policy restored count는0/lost_policy_updates2308로 기록했다. 씨드·episode·화물·단계와 PPO/5ms/49입력/10cm 기준을 유지한다.


## 도착 후 낮추기 학습 교정 (2026-10-02)

2500 정식2m 두 영상은lower에 진입했지만 배 간격36.6/41.1cm로 서 있었다. 2308 공식보행 전체정책 교체로 기존 굽힘을 잃었다. 실제2748 저장 후 별도0m GPU진단 두 번에서 실제굽힘을 확인한 학습정책772를correct로 재사용했다. 실제단계 카운터2748·seed/episode/질량은보존하며 정책복원772/lost_policy_updates1976을명시한다. 과거772run/수동심사요청을되살리지않는다.

평지25% 연습 초기거리.1m→0m로 도착상태낮추기를 직접 학습한다. 75%와 정식500/10000은전체2m다. GUI는0m낮추기연습과전체미션거리를구분한다. 진단3.37/4.30cm·1초유지는낮추기능력근거이며 전체2m성공/승급이아니다. 다음새3000증거에서2m접근·정지·실제관절굽힘·배높이·1초유지를확인한다. 공식보행전체정책으로반복리셋해검증된굽힘까지지우지않는다.


## 최약다리·자세 부족량 보상 교정 (2026-10-02, 4500 증거)

4500의 두 전체2m 미션은 배간격7.45/6.87cm까지 실제로 낮췄으나 최약HFE.598/.651·KFE1.525/1.571rad와roll11.119/10.170도로 기존굽힘/10도기준을통과하지못했고hold0이었다. 접근완료7.96/10.82초로 둘째는8초기한도넘었다. 각1200시계열과각25native영상표본0..23.96초를총괄이직접확인했다(연속재생아님). 승급하지않는다.

평균관절/높이잠재값의정체후보에대해 docking_progress에 최약HFE/KFE의정규화부족량과10도초과tilt의지속비용을추가했다. 가중치8에서해당비용은0→−8×[max(0,1−minHFE/.85)+max(0,1−minKFE/1.7)+max(0,tilt/10−1)]/s이다. 실제4592저장후동일정책/optimizer로continue·Detach재개했고첫update/nativeframe를확인했다. 신규정책롤백없음,stage-local카운터/seed/episode/화물·고정PPO/5ms/성공조건은보존했다. 실제효과는다음새완료증거에서확인한다.


## 반복 접근 지연 시간 비용 교정 (2026-10-02, 5000 증거)

5000 전체2m 두 미션은 배간격2.99/7.32cm·hold11.62/9.98초·굽힘/화물보존을 달성했지만 접근완료11.30/12.80초로8초기준실패했다. 각1200시계열과0..23.96초25native영상표본을 총괄이 직접확인했다(연속재생 아님).

repair로 실제5057 저장 후 접근/brake 시간비용2→4/s만 강화했다. lower/hold에는 적용하지 않고 같은정책·optimizer로continue/Detach재개했다. 첫5058/nativeframe확인. 신규정책롤백 없이 카운터·seed·episode·화물·고정PPO/5ms/명령/성공조건·25%0m연습을 유지한다. 효과는 다음새5500증거에서 확인하며 경계를 기다리지 않는다.


## 반복 선회 정체 오차 비용 강화 (2026-10-02, 5500 증거)

5500 두 전체2m미션은 늦은접근9.96초와뒤쪽목표선회정체2.0466m로실패했다. 첫미션의배5.17cm·굽힘·hold11.84초는보존한다. 각1200시계열·0..23.96초25native영상표본을총괄이직접확인했다(연속재생아님).

repair로5659저장후기존turn_error가중치−1→−4만강화했다. 제자리선회1.2rad/s정지오차비용−1.44→−5.76/s·명령일치0이며전진/제동/낮춤에미적용. 같은정책/optimizer를continue/Detach로재개해첫5660/nativeframe확인. 신규롤백없음,카운터/seed/episode/화물·고정PPO/5ms/성공조건·접근시간비용4/s유지. 효과는다음새완료증거에서확인하며경계를기다리지않는다.


## 접근 낙상·낮춤 자세 비용 교정 (2026-10-02, 6000 증거)

6000전체2m두미션은접근낙상47.61도와접근8.70초/낮춤pitch10.61도로실패했다. 둘째배5.65cm·최약HFE/KFE1.172/2.190은충족했으나hold0이었다. 총괄이286/1200전체시계열·7/25native영상표본으로전체시간대를확인했다(연속재생아님).

repair로실제6105저장후기존flat_orientation_l2가중치−5→−20만강화했다. 기존projected-gravity제곱항으로선회/접근/낮춤자세를학습하며자세를강제쓰지않는다. 같은정책/optimizercontinue·Detach재개,첫6106/actualGPUenv0nativeframe확인. 신규롤백없이카운터/seed/episode/화물·굽힘/turn_error−4/시간비용4·고정PPO/5ms/10도·10cm·1초성공계약유지. 효과는다음새완료증거에서확인하고경계를기다리지않는다.


## 반복 접근 지연 시간 비용 재교정 (2026-10-02, 6500 증거)

6500 두전체2m미션은 배6.16/6.12cm·hold8.94/6.10초·굽힘/화물보존을 달성했으나접근완료13.26/16.40초로8초기준실패했다. 각1200시계열과0..23.96초25native영상표본을총괄이직접확인했다(연속재생아님).

repair로실제6526저장후공유접근/brake시간비용4→8/s만강화했다. lower/hold/done비용0·낮춤능력을보존하며같은정책/optimizercontinue·Detach재개,첫6529/nativeGPUenv0frame확인. 신규롤백없이카운터·seed/episode/화물·기존lost2322계보·고정PPO/5ms/명령/성공조건유지. 실제효과는다음새완료증거에서확인하고경계를기다리지않는다.
