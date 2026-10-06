# LoadShift-Q

## 학습 운영

- **2026-10-03 지형 정정:** 현재 과정은 초기학습이다. 모든 1~9단계는 `mixed-natural-initial-v3` 복합 맵 하나를 생성한다. 6단계 산악 진입, 7~9단계 너덜·암반 능선·골이 포함된 산악 구간이다. 단일 종류 선택·정규 격자·대칭 피라미드 예시는 과거 기록이다. 새 승급 근거는 모든 trial의 새 terrain_contract와 새 완료500 증거로 확인하며, 과거 맵의 성공을 새 맵 성공으로 해석하지 않는다. 이후 실제상황 학습은 별도 현장·물성 검증이 필요하다. 2026-10-03 사용자가 2단계1988부터 새 거리 계약으로 재개를 승인했다. 이후 새 사용자 중단은 다시 명시적 재개까지 존중한다.

- 사용자만 학습을 중단할 수 있다. 사용자 stop/GUI close/save-stop/Ctrl+C는 명시적 재개 전까지 존중한다. 에이전트는 반복 실패·정체·게시 오류로 포기하거나 재개 승인을 기다리지 않는다. 문제를 수정하고 재시작한다. 교정 횟수 제한 없음.
- 학습은 하트비트와 독립적인 지속 파이프라인이다. 경계에서 끝나거나 판정을 기다리지 않는다. 카운터는 단계별 완료 PPO 업데이트이며, 승급만 새 단계0으로 시작한다. 교정/재개는 실제 완료 수·현재 정책·optimizer·seed·episode·8kg 화물·계보를 보존한다. 저장되지 않은 가중치는 롤백으로 기록한다.
- **사용자 정정(2026-10-02): 승급 심사는500n이다.** 매500 완료 업데이트의 정확한동결 model_N.pt로1→현재→1→현재 두 순회를 생성한다. 각 미션은 새seed/map/화물 상태이며 코너에서 출발해 수평직선거리 5~8m를 이동한다(`corner-5to8-v1`). full-sweep 안에 현재단계 두 미션도 있으므로 별도중복미션을 생성하지 않는다. 과거10000주기를 대체한다. 파이프라인은 증거만 생성하며 판단/승급하지 않는다.
- **2026-10-03 16:15 총괄 전환(사용자 지시 "학습 재개. 니가 이어서 해. 500n 마다 학습 유지/ 수정/ 승급 을 적대적으로 판단해. 조금이라도 개선의 방향이 보이는 쪽으로 진행해"):** Claude가 총괄이다. 매500n READY 알림을 받아 Claude가 전체 시계열과 영상 표본으로 직접 적대적으로 판단하고 교정을 적용한다. Codex 이벤트 컨트롤러와 오푸스카운터 자동 심사는 비활성이다(runs/delivery/review-dispatch.json enabled=false). 아래 Codex 운영 컨트롤러·오푸스카운터 항목은 이 지시 전 기록이다. 판정 영수증은 같은 review-events 형식으로 남긴다.
- 2026-10-03 사용자 정정: 30분 하트비트 대신 매500n full-sweep READY 완료 이벤트가 단일 Codex 운영 컨트롤러를 실행해 유지/교정/승급을 판단한다. 학습 감시나 주기적 모델 실행은 없다. 기존30분 자동화는 삭제했다. 예외로 terminal 실패 산출물은 복구 이벤트를 발생시키며500심사/승급으로 취급하지 않는다. 이벤트 큐/판정 영수증은 runs/delivery/review-events/에 있으며 같은 READY SHA는 중복 심사하지 않는다. 현재 데스크톱 채팅은 앱 writer 잠금으로 CLI 재개가 불가능하므로 별도 저장 채팅 없이 기존 운영 컨트롤러를 ephemeral로 실행한다. READY·freeze·pt·manifest SHA가 완전한 증거만 읽는다. 작성 중 파일은 읽거나 복사하지 않는다. 동일SHA/계약의완료리뷰는 반복하지 않는다.
- 총괄은 판정 전용이 아니다. 반복/치명적문제는 코드결함이 없어도 보상/학습전략/관측/제어/정책을 좁게 확인해 실제교정한다. 검증된굽힘을 공식보행전체리셋으로 지우지 않는다. 첫완료update/nativeframe 확인 뒤 반환하고 새증거에서 효과를 확인한다. 경계를 기다리지 않는다.
- **2026-10-03 지속 모드 활성화:** 사용자가 중단할 때까지 모든 이후500n 승급심사는 오푸스카운터다. runs/delivery/review-dispatch.json의 활성 인간 요청을 따라 Opus5.5/high 한 명의 읽기 전용 적대 검토와 Codex 독립 의견을 종합한다. 재개·교정·승급으로 단독 모드로 돌아가지 않는다. Opus 완료/정확 모델/동일 READY/종합판정 영수증이 없으면 pending_opus이며 단독 우회·승급을 금지한다. 인간의 모드 중단·단독 전환·학습 중단에만 종료한다.
- 기본 운영은 Codex 단독이다. 사용자가 `오푸스카운터`를 명시적으로 호출한 심사에만 `.agents/skills/opus-counter/SKILL.md`의 읽기 전용 Claude Opus5.5/high 에이전트 한 명을 허용한다. Opus는 실패 원인 제거 수정안을 제안하고 Codex가 자기 의견과 종합해 최종 유지/교정/승급 및 실제 조치를 책임진다. 단순500 도달·실패만으로 자동 호출하지 않는다.
- 별도검토에이전트·추가위임·다른채팅메시지·worktree·unrelated변경 금지. 총괄이 직접 확인한다. 사용자가 별도모델검토를 명시한 요청만 그 요청 범위에서 수행한다.

## GUI·물리·성공 기준

- GUI는 실제GPU 학습 배치의 선택env(기본0)와 동일상태다. CPU재생/저장정책데모를 학습GUI로 쓰지 않는다. actual env/완료PPO/rollout/PPO최적화/동결영상생성상태를 구분한다. ViewerPID=학습PID, same_training_state=true, separate_physics=false, policy_replay=false와 실제nativeframe을 확인한다.
- 고정PPO:12288/rollout32/epochs4/minibatches4/LR.0001fixed/clip.1/entropy.001/CPU8/nconmax64/njmax256. checkpoint/manifest의값·SHA를 확인한다. 물리5ms/control20ms·49입력 유지. GUI나이벤트컨트롤러가 임의로변경하지 않는다. 2026-10-03 사용자 HW 효율 지시로 8192→12288(측정: GPU SM 99%, 전이/초 +5.7%, VRAM 7.06/8.19GB; runs/delivery/migrations/20261003-profile-num-envs-12288.json). 프로필 변경은 사용자 지시가 있을 때만 continue/correct --profile-change로 계보에 기록하며, 이후 단계에서 VRAM이 7.6GB를 넘어 유지되면 되돌린다.
- 거친 지형 학습 배치는 끝난 월드를 같은 타일에서 즉시 다시 출발시키고(restart_finished_worlds), 모든 월드가 첫 에피소드를 끝내면 맵을 새로 만든다. 그때 진행 중인 에피소드는 시간초과로 잘라 부트스트랩하며 에피소드로 세지 않는다. 배치 타일은 배치 시드로 정한 시드로 작업 프로세스들이 병렬 생성한다.
- belly-near-ground-v2: 전체5~8m 접근+발3개이상.5초지지정지 완료≤(8+1.5*(단계-1))*(실제거리/2)초. 거리 증가에 맞춰 기존 2m 시간 예산을 비례 확장한다. 원반경.25m/다리굽힘/실제quaternion과pad오프셋에서계산한 배바닥중앙 지면간격≤.10m(오차−.005m 허용)/저속·10도이내자세/1초안정유지/화물보존을 영상과 전체시계열로 확인한다. 높이보상목표8cm. 실제접촉은 필수가아니다.
- 모든 단계 학습 batch의 25% 도착상태 0m 낮추기 연습은 정식5~8m 주행의 성공/건전성 근거가아니다. 전체mission_distance를 구분한다. 표본프레임검사와 연속재생을 구분하고 대표사진/수치만으로 통과시키지 않는다.
- 최종9단계미만에서 모든단계 두회가 영상/수치/무결성을 통과한500 full-sweep만review/promote한다. awaiting_stage_change는오류가아니다. promote출력resume_run에resume --gui를Detach로 한번실행하고소비기록·새단계0·계보를확인한다. continue/correct/train으로우회하지않는다. 9단계통과는교육과정완료보고+유지이며 stop하지않는다. 과거772/852수동심사는완료되어재실행하지않는다.

## 실행

- .agents/skills/loadshift-gui-learning/SKILL.md, docs/BELLY_DOCKING_WORKFLOW.md, docs/ARTIFACT_PATHS.md를 따른다. 외부작업은 scripts/gui_learning.ps1 -Mode Start/Artifact로gpt-6.1-sol/high/service_tier=default에 전달한다. 이미ControllerLauncher면 재귀실행하지 않는다. 한컨트롤러/한GPU작업만사용한다.
- 모든GPU작업은 -Mode Detach로 실행한다. 콘솔은숨기고 nativeGUI는표시한다. Start-Process/Start-Job의파이프상속방식을 쓰지 않는다. Detach의 stdout/stderr는 아래 규칙의 `launches/` 폴더에 둔다.
- `run.json.active_execution`과 `active-run.json`은 공유 `run_paths.py`로 해석한다. 상태·manifest·artifact-paths·GUI 정보는 실제 runtime 폴더에 있다. source_run/session_id로 계보를 연결한다.

## 산출물 경로 규칙

모든 출력은 아래 배치 하나만 쓴다. 원본은 `runs/`에, 게시본은 같은 상대 구조로 `artifacts/`에 둔다. 상세 설명과 현재 예시는 docs/ARTIFACT_PATHS.md에 있다. 경로는 문자열로 이어 붙이지 않고 `src/loadshift_q/run_paths.py`(`execution_path`·`run_root`·`boundary_root`·`resolve_path`)로 계산한다.

```text
runs/                                      원본, Git 제외
  delivery/                                운영 전용
    active-run.json  controller-state.json  curriculum-state.json  path-redirects.json  gpu.lock  controller.lock
    migrations/<yyyymmdd>-<주제>.json       경로 이동 일지
    <session_id>/                          현재 운영 세션 = 논리 run 하나(run.json)
      stage_<S>/model_<N>/                 500n 경계: model_N.pt, freeze.json, full-sweep/ (파이프라인만 쓴다)
      stage_<S>/manual-exam_<N>/           사용자가 요청한 수동 심사
      stage_<S>/<model_N|manual-exam_N>/diagnostics/<id>/   그 정책을 시험한 진단
      runtime/<execution-id>/              재시작 메타데이터(형제 폴더, 다른 execution 안에 만들지 않음)
      diagnostics/<id>/                    동결되지 않은 정책의 진단만
  archive/<session_id>/                    끝난 운영 세션의 원본
  experiments/<주제>/                      스모크·벤치마크·프로브·초기 실험
artifacts/                                 게시본, Git 추적, 원본과 바이트 동일
  training/<session_id>/
    archive-migration.json                 게시 경로 이동 기록
    stage_<S>/model_<N>/                   pt, freeze.json, publication.json, full-sweep/, operator-review/, diagnostics/<id>/
    stage_<S>/manual-exam_<N>/             수동 심사 게시본
  verification/<주제>-<yyyymmdd>/           코드·학습 변경과 재시작의 검증 기록
logs/                                      로그, Git 제외
  learning/<session_id>/<execution-id|진단 id>/               PPO 로그(파이프라인이 쓴다)
  learning/<session_id>/launches/<yyyymmdd-hhmmss>-<라벨>/   Detach stdout/stderr
  controllers/                             컨트롤러 prompt/stdout/stderr
  operator/                                운영자 작업 파일(커밋 메시지 초안, 점검 스크립트와 결과)
  rsl_rl/                                  rsl_rl 기본 학습기(scripts/train.py) 출력
  setup/, archive/                         설치 로그, 지난 일회성 로그
```

- 세션: session_id는 재시작·승급으로 바뀌지 않는다. 현재 세션은 20261001-143859다. 새 세션을 시작하면 이전 세션 원본을 `runs/archive/<session_id>/`로 옮긴다. 게시 폴더 이름은 언제나 session_id이며, 실행 id(continue-…, correct-…)로 게시 폴더를 만들지 않는다.
- 위치: 진단과 심사 프레임은 시험한 정책의 폴더 아래 둔다. 운영자 스크립트·커밋 초안·점검 결과는 `logs/operator/`에 두고 `runs/`·`artifacts/`에 섞지 않는다. 실험·프로브·진단·CPU 미리보기는 복구 대상도, 승급 증거도 아니다. 스모크·벤치마크 학습은 `--run runs/experiments/<주제>/`를 명시한다(`--run` 기본값 runs/delivery/<시각>은 새 운영 세션용이다). interrupt_N은 500 경계 이름으로 바꾸지 않는다. 저장소 루트에는 산출물을 만들지 않는다.
- 이동: 같은 볼륨에서 이름만 바꿔 옮기고 전후 크기·SHA를 대조한다. 옮긴 `runs/`·`logs/` 경로는 `runs/delivery/path-redirects.json`에 {from,to}로 남긴다. `artifacts/` 이동은 해당 세션의 `archive-migration.json`에 남긴다. 증거·계보 JSON의 원본 바이트는 경로가 바뀌어도 고쳐 쓰지 않는다. 학습 중인 프로세스가 쓰는 경로는 그 실행이 끝난 뒤 옮긴다. 옛 경로에 새 파일을 만들지 않는다.
- 게시: 완료된모든500의pt/성공·실패전체mp4/시계열/수치/리뷰를보관한다. pt먼저pending게시후READY영상완료추가게시. publication.json에원본run·단계·stage count·500/full-sweep·ptSHA·파일상대경로/크기/SHA·READY SHA·완료/pending을기록하고원본/보관해시를대조한다. 실패원본보존/게시실패재시도/중복게시금지.

## 기록·Git

- **Trainlog는실제로적용한학습변경만** .agents/skills/trainlog/SKILL.md로docs/trainlog/yymmdd.md에이전→이후/이유/적용run·stage count·정책기원·검증을기록한다. 단순시작/진행/심사/게시만으로쓰지않는다. 현재수정은거리감소보상.2→10(approach/brake만)이며재개후적용기록을남긴다.
- 구현·문서독립작업을완료하면 $devlog(C:/Users/SSAFY/.codex/skills/devlog/SKILL.md)로docs/devlog/yymmdd.md에STARR·전역다음번호로추가한다. 이전기록을수정/삭제하지않고정정은새항목이다. 사용자결정/Codex구현·실제GPU/모의검사·실물검증의근거수준을구분한다. 비밀정보/원시인증로그금지.
- 사용자는관련산출물의반복커밋·푸시를승인했다. 매Git변경직전git branch --show-current확인,현재checkout에서관련파일만명시stage. reset/강제push/다른작업변경금지. 한글헤더+빈줄+바디,UTF-8메시지파일/git commit -F로줄바꿈보존. push후로컬HEAD/원격브랜치SHA일치를확인한다.
- pt·영상은artifacts/training의허용경로만추적한다. 100MB초과파일은정확한해당경로에GitLFS적용·업로드확인. 원본바이트를보존하고배포기록JSON을autocrlf로변경하지않는다. 게시실패로학습을포기하지않는다.
- 변경/새결과가없으면조용히반환하고 실제교정/재시작/완료/복구장애/필요사용자결정만알린다.

## 2026-10-04 사용자 재개·공동 설계 정정

- 사용자가 첨부 연구를 포함해 Opus5.5 max와 공동 설계 후 구현하고 2단계 학습을 이어가도록 지시했다. Claude의 이전 총괄·감시 정지 기록 이후 이번 요청에서는 Codex가 실제 재개·500 READY 이벤트 운영을 담당한다. 공동 판정은 `docs/LEARNING_DESIGN_OPUS_20261004.md`와 `artifacts/verification/opus-learning-strategy-20261004/joint-design.json`을 따른다. 설계 참여 Opus의 실제 모델은 claude-opus-5-5/max로 검증됐다. 기존 지속500 오푸스카운터의high 범위는 유지하며, 이번max 요청을 모든후속심사의effort변경으로 해석하지 않는다.
- 최신 사용자 지시: **실시간 학습 GUI를 띄우지 않고 백그라운드 GPU로 학습한다.** train/continue/correct/resume을 Detach로 실행하되 `--gui`를 넣지 않는다. 매500 동결정책의 기존 full-sweep 영상은 숨겨진 실제GPU renderer로 생성한다. 이전 nativeGUI 표시·첫nativeframe 요구를 이 지시로 대체하고, 첫 실제 PPO 완료·GPU/PID·로드 보존·headless 상태를 확인한다.
- `phase-bridge-v1`: actor49/critic/PPO12288/8kg/물리/정식5~8m/맵·성공 기준은 유지한다. 훈련 reset은25%0m·12.5%near(.15/.3/.5m 균등)·62.5%full이다. near방위는mapseed에서world/kind별 전방위로 생성해batch마다고정하며,5종실제goal의mesh높이를측정·cache한다. 실제episode거리로기한을계산한다. near/0m는정식성공·지형승급근거에합산하지않는다. 체크포인트의version을continue/resume에서상속한다.
- 500 관리자는 읽기전용 near/lower stagnation·tilt·late-stop 분류와 성공 obs49/action12 교사후보를 참고한다. 이것은gate나학습보상이아니다. 신규critic/teacherloss/명령의미/actor관측 변경은 지금미적용이며,새500실패에서단일교정으로근거를검토한다. 사용자만중단하며운영실패에는repair저장→교정→재개를쓴다.

## 2026-10-04 하드웨어 조정과 Opus max 추가 승인

사용자는 RAM·VRAM·GPU 효율에 맞춘 실제 파라미터 조정과 학습 중 claude -p Opus5.5 max 활용을 승인했다. 같은 정책의 유한 하드웨어 실험은 runs/experiments/ 아래에만 두고 운영 정책·optimizer·count·seed·episode를 보존한다. 새500 READY는 event에 max effort를 고정하며, 이미 생성된 high 이벤트·진행 검토는 원래 조건을 유지한다.

review-dispatch.json의 operation_hold가 active/human-authorized-hardware-tuning인 동안 현재 READY 컨트롤러는 시작한 읽기 검토·게시를 완료할 수 있지만 GPU 재시작·학습 설정 수정을 추가로 실행하지 않는다. 현재 사용자 요청을 처리하는 총괄이 repair 저장→유한 순차 벤치마크→측정으로 선정한 profile-change→동일 단계 headless continue를 책임지고 hold를 해제한다. READY 큐와 지속 counter 승인은 유지한다.


## 2026-10-04 6000 코너 경계 교정 적용

6000 공동 심사의 최종 correct에 따라 최신6098 repair 정책을 보존하고 학습 배치만 `isolated-8m-gap1-v1`로 교정했다. 각8×8m mixed 타일의 메시·출발/목표는 보존하며23×23 피치8→9m/물리적 빈 간격0→1m로 분리한다. single 정식8×8m 시험은 기존 generator이며, 전방위 near·phase-bridge-v1·5589 lower 비용·PPO·49입력·8kg·성공 기준은 유지한다.6099 실제PPO/정확actor·critic·Adam로드/headless GPU를 확인했다.6500은402노출·7000은902노출·7500은1402노출로 반증하고, 원본 실패와 pending_visual을 보존한다. 경계 대기나 동일정책 중복심사는 하지 않는다. 근거는6000 operator-review/opus-counter/20261004-181651-1791105411790393400/synthesis.json과 docs/trainlog/261004.md #032다.

## 2026-10-04 영상 확인 병목 교정

500 READY 운영자는 `docs/VIDEO_REVIEW_WORKFLOW.md`의 CPU prepare/zoom·원본 전체 재생·전체 시계열 대조를 사용한다. 실제 본 모든 프레임 페이지ID·관찰 내용과 seek/drop 없는 전체 재생 영수증을 기록한다. 생성한 페이지·타이머·디코딩만으로 영상 확인 완료나 통과를 만들지 않는다. 확인 가능한 완료 증거를 표본 검사 후 매번 pending_visual로 남기는 관행을 교정하며, 판독 불가능한 범위·실제 도구 제한만 구체적으로 보류한다. 기존 완료 심사·Opus를 반복하지 않는다. 6000은 도구 검증만 추가했고 formal correct를 유지했다. 새6500은8클립4768프레임·104상세 페이지를 실제 확인하여 두 목표 통과·사전 하강 실패로 complete_failed다. 학습 GUI는 계속 headless이며 녹화 영상 확인 창과 구분한다.

## 2026-10-04 6500 제동 명령 교정 적용

6500의 실제 Opus5.5 max와 Codex 종합 correct에 따라 최신6614 repair 정책·critic·Adam·seed·episode를 보존하고 `goal_velocity`의0.05≤d<0.075m 구간 이동 명령만0.20→0.04m/s로 교정했다. 0.05m 미만0,0.075m 이상 명령·yaw·taper·lower override·성공 기준·보상·PPO·49입력·8kg·mixed 지형·gap1·phase-bridge를 유지한다. 405개 변경 전후 조합에서 원 밖270개·5cm 안45개가 비트 동일, 실제 headless GPU6615완료·actor/critic/Adam정확로드·추가 정책손실0을 확인했다. next_episode4363672에서 이어갔다.

7000은386노출로 안전과 조기 실패를 즉시 심사하며400/500노출 반증 권고보다 작음을 구분한다.7500은886노출이다. 새 치명적 반복 실패에는 노출량을 기다리지 않는다. 원 밖 근거리 고착의 적용 전 전체미션 terminal 기준선은21285/76213(27.93%,속도<0.05),goal0m 도착률92.62%,full62.02%다. 예전97/99% 기준선을 현재로 오인해 자동 롤백하지 않는다. 사전 굽힘·근거리 과속·near0.5 경계 실패는 별도 다음 단일 교정 후보이며 지금 함께 적용하지 않았다. 6500은complete_failed/승급금지다. 근거는6500 counter synthesis와 Trainlog033이며 READY 이벤트 운영을 다시 활성화했다. 향후 counter는 현재 Codex 초기안/종합안을 읽기 전에 자체 advisory를 마친다.

## 2026-10-05 7000 lower 굽힘 변화율 교정

7000 exact READY b0b96862d2c561545b1f70d8048a8264d3651930f41ec1d8c45c754211fa8c42는 수치3/4 성공이나 성공3건 모두lower에서1.24~1.38m/s 급강하가 재발해 승급 금지다. 실제 Opus5.5 max와 Codex 종합correct에 따라 최신7104 repair 정책·critic·Adam·seed·next_episode4593366을 보존하고 공유 DeliveryEnv.step의phase>=2 HFE/KFE 굽힘 방향 목표만1.5rad/s(20ms당0.03rad)로 제한했다. 기존 ActionManager 적용action 이력과native reset을 재사용한다. 접근·HAA·펴기·raw PPO action·보상·명령·PPO·49입력·8kg·물리·지형·phase-bridge를 유지한다.13CPU검사와 실제headless PPO7105·정확로드를 확인했다. 제어기 제약의 효과와 학습 개선은 구분하며 새500에서 확인한다.

6614 변경386노출 창의full도착81.94%,원 밖 근거리정체13.02%,goal0m96.36%는 개선 신호이며 인과 실험이나 정식성공확률은 아니다. 기존제동 교정·5589 비용·gap1을 유지한다.7500은새제한396노출·기존제동886노출,8000은새제한896노출이다. 첫새심사에서lower 진입2건 이상이>0.8m/s 또는지지<3누적>0.1s면 반증하며 반복치명적실패를 노출량 때문에 미루지 않는다. 초기속도비용4배안은 미적용이다. 새critics/teacherloss/근거리과속항/접근굽힘집계 변경도 미적용이다.

7000의78개 상세페이지3552프레임을 실제 확인했으나 연결브라우저가 없어iab/Chrome이Browser is not available로 실패했고 연속재생영수증은 없다. trial3초반의일부발은원본화면에서도잘린다. 이 구체적범위는pending_visual이며 통과로 바꾸지 않는다. 낮은목표지면기준높이만으로사전완전굽힘을단정한초기해석은 정정했다. 원본실패와과거리뷰는보존하며 동일READY의Opus/GPU심사를반복하지않는다. 근거는7000 counter synthesis와Trainlog034다.


## 2026-10-05 7500 접지 발 수평 이동 비용 교정

7500 exact READY feec6c5a2aeb7f179ccf9d1b8973030bf86d8c03186bbe77af7246ce5f3d2502는 수치4/4이나 네 미션의 말기 발 수평 이동0.122~0.198m가 반복됐다. Opus5.5 max와 Codex 종합correct에 따라 최신7589 repair actor·critic·Adam·seed·next_episode4848664를 보존하고, 공유 docking_progress의phase>=2에 normal force norm>1N인 발 링크xy속도의합(발당1m/s상한)×4.0 deficit만 추가했다. 기존weight8·7104굽힘제한·6614명령·5589비용·PPO·49입력·8kg·물리·지형·gap1·phase-bridge와전방위near는유지한다.14CPU검사와실제headlessPPO7590·정확로드를확인했다.새비용의물리효과는아직UNVERIFIED다.

8000은새비용411노출,기존제한896노출이다.8500은새비용911노출이다.발별이동·지지손실·hold재진입·화물·기울기를함께반증하며치명적반복실패는노출량을기다리지않는다.near0.50의현재edge-unsafe2352/5500(42.76%)를보존하며,방위재추출로어려운사례를버리는Opus안은전방위계약과충돌해미적용이다.접근과속항·yaw ramp·critic/teacher변경도미적용이다.

전체화면46·상세46페이지2010프레임은실제확인했지만browser부재로연속재생영수증은없고trial1초반발은원본에서일부잘린다.pending_visual·승급금지다.현재수치boolean의지지발수+본체정지는문서의원안발3개공간조건까지증명하지않는다.발중심원안조건차이는진단에남겼으며이번보상교정에서성공기준을고쳐쓰지않았다.근거는7500 counter synthesis와Trainlog035다.


## 2026-10-05 8000 접지 발 이동 비용 안전 롤백

8000 exact READY69d6002e673d93cdf028afe9de2742d63e106f0d89c4c864678af809f5b497ed는 수치3/4다. trial0은7.5cm 경계161전환·유효정지최장.40초로기한26.97초를넘겼다. 실제Opus5.5max는명령이탈이력B를제안했으나최신7589~8000창통계를읽지못했다. Codex가265175terminal을전수검산해near0.15 lower unsafe125/8598=1.4538%(이전39/7913=.49286%)의2.95배증가를확인했다.117/125는기울기10도초과다.7500에등록한종류별두배·충분사건안전롤백조건을우선해최신8083repair actor·critic·Adam·seed·next_episode5172521에서접지발xy비용4.0→0만철회했다.14CPU검사·실제headlessPPO8084·정확로드·새손실0을확인했다.

7104굽힘1.5rad/s·6614명령·5589비용·weight8·PPO12288·49입력·8kg·물리·지형·gap1·phase-bridge·전방위near·성공계약은유지한다. B의이탈후0.20재주입·lean L1·과속D·yaw ramp·critic/teacher는미적용이다. B는7000지속0.20고착반례와현재안전롤백우선때문에다음단일제어후보다. 정지릴레이와말기발0.179/0.190m는해결완료로바꾸지않는다.

8500은철회417노출,9000은917노출이다. near0.15 lower unsafe·goal0m99.5%·full도착2%p·하강속도/지지/화물을함께반증하며치명적반복실패는노출량을기다리지않는다.현재full90.94%·goal0m99.97%·near.15/.30/.50도착80.26/41.60/20.91%는훈련창값이고정식성공률이아니다.전체화면68·확대68페이지3050encoded프레임과3052시계열행을실제확인했으나브라우저없음으로연속재생영수증은0이다.pending_visual·승급금지와원안발3개공간조건차이를유지한다.근거는8000counter synthesis와Trainlog036이다.


## 2026-10-05 8500 하강 기울기 여유 비용 교정

8500 exact READY0d39d9cb44661231b9fc71709d024d05a4769f799ba8ec4cf12e650290702d38는 수치4/4이나 hold기울기7.23~9.37도·lower10도초과2건이 남았다.8083 비용 철회417노출의 전수273795terminal에서near0.15 lower unsafe53/10509=.5043%(이전1.4538%),full도착97.087%,goal0m99.9927%로 개선 신호를 확인했으며 인과·정식성공률은 아니다.53nearunsafe 모두10도 초과다. Opus5.5max와 Codex 종합correct로 최신8567repair actor·critic·Adam·seed·next_episode5498645를 보존하고 공유docking_progress deficit에0.5*(tilt/TILT_DEG)^2 한 항만 추가했다. 기존활성phase>=2·실패아님·weight8과 접근/brake·명령·7104굽힘제한·5589비용·발xy비용0·PPO·49입력·8kg·물리·mixed지형·gap1·phase-bridge·전방위near·성공계약은 유지한다.50CPU조합·15관련테스트PASS,실제headlessPPO8568·정확로드·새손실0을 확인했다. 효과는UNVERIFIED다.

9000은새비용433노출,9500은933노출이다. 최소400노출에서3/4hold최대기울기<=6도·3/4lower10도초과0·practice tiltunsafe30%감소를 기대한다.3/4hold>=7도이면서unsafe감소30%미만이면 단일항을 철회한다. goal0m99.5%,full기준97.087%에서2%p하락,종류별lowerunsafe두배·충분사건,정식lower실패2건·지지<3누적>.1초2건 등을 함께 반증하며 치명적반복실패는노출량을기다리지않는다.브레이크릴레이·late발이동·near0.50edge4645/9903(46.905%)는 해결완료가아니다.방위반사·명령B·과속항·critic/teacher·HW변경은 미적용이다.

전체화면40·확대40페이지1708encoded프레임과1708시계열행을 실제 확인했지만연결브라우저부재로연속재생영수증0이다.원안발3개 공간조항은0/4로 실패이며관측된자세에서의기하를모든가능관절자세의불가능성으로확대하지않았다.pending_visual·승급금지와원본실패를보존한다. 확대검사의기존goalfixture103오류는cfg.mission_distance누락이며변경전_command로재현됐다.근거는8500 counter synthesis와Trainlog037다.


## 2026-10-05 사용자 수치·영상·학습 계약 정렬

사용자의 “그럼 일치시켜야지. 수치 평가와 영상 평가를 왜 병행한다고 생각해?” 지시에 따라 공통 계약을 belly-near-ground-v3-foot-stop-3d로 교정했다. 본체7.5cm 안에서 반경25cm 원 안의 발3개가 실제 접지하고 발3D속도<.05m/s·본체3D속도<.05m/s·각속도<.2rad/s·10도 이내·전체 굽힘 전 상태를0.5초 연속 충족해야lower에 진입한다. 원 크기·기한·기존 하강/유지 기준은 유지한다. 굽힘 후 모든 발을 계속25cm 안에 넣는 조건은 추가하지 않았다.

수치gate는 개별발 시계열로 그 선행조건을 재계산하고, 영상HUD는 같은 발 위치/거리·접지/정지 수·qualified_stop_s를 표시한다. 카메라를 넓혔다. 학습은0.3m 안/lower 전의 공간 부족량과 조기 굽힘 유인에 정렬 항−4를 적용하고, 충돌하던 근거리gait_anchor를 해제했다. 멀리 보행·8567기울기 비용·7104굽힘 제한·PPO·49입력·8kg·지형·gap1·phase-bridge·전방위near는 유지한다. IK 교사 라벨이나 강제 관절 동작은 미적용이다.

초안8789→8790 이후 정지3D/순서를 보완해 최신8826actor·critic·Adam·seed·next_episode5658824에서8827을 완료했다.137관련검사·정확로드·headless GPU·추가정책손실0을 확인했다. 원래8789 source SHAe456208772b919c47c5860bee88cdfc66de62d51271230cab7f7ed8a0aec882d,정본8826sourceSHA4ed08ef24253ad6528ef142b468742093ad2620dc34f066b4eed29aa5fd3aa45를 보존한다. 실제USD의 기구학 후보는 찾았고native발좌표와FK오차<3.3e-7m지만 충돌/하중 동역학 성공은 아직미검증이다.

9000은정본174노출,9500은674노출이다. 과거v2의수치4/4·97/99%훈련성공률을 새공간/순서 조건의성공으로 오인하거나 신규교정의자동rollback 기준으로 쓰지 않는다. 새계약 첫기준선과발부족량/접지/정지달성·실제안전을 따로 본다. 기존증거·boolean·영상·Opus결과를 고치거나 동일READY심사를 반복하지 않는다. 실제영상확인완료와계약정렬을 구분하며 자료없음/가림/브라우저부재는 구체적보류다. 상세는docs/CONTRACT_ALIGNMENT_20261005.md·Trainlog038·artifacts/verification/contract-alignment-20261005를 따른다.


## 2026-10-05 인간 정정: 두 평가의 독립성과 불일치 종합 판단

최신 인간 지시는 수치/영상의고정AND도자동OR도아니다. 한쪽만통과하면반대평가의측정·기준·해석이잘못됐는지와통과평가가실제문제를놓쳤는지를모두검토해근거있는종합판정을한다. 원래두결과를보존하고실제목표충족/실제실패·평가오류·미확인범위를분리한다. 이지시는이전의“두게이트모두pass일때만승급”및“영상불일치이면무조건학습실패”해석을대체한다. HUD 숫자를읽는것을독립시각판정으로대체하지않는다. 상세는docs/GATE_ADJUDICATION.md다.

불일치때반대기준검토를생략하고학습만계속하거나즉시승급하지않는다. 측정/평가기준오류로원래fail이잘못됐고실제작업성공이확인되면그근거를adjudication에기록해최종판단한다. 실제미달이면학습을고치고미확인이면구체적으로근거를확보한다. 정책/영상/시계열/SHA/동결/모든단계두순회무결성·승급계보는별개로유지한다. 원본결과를지우지않으며실제사용자목표를숨겨완화하지않는다. 현재operation_hold active/human-authorized-gate-adjudication동안이미시작한9000은읽기검토/게시만끝내고GPU재시작·학습코드/설정수정을추가하지않는다. 현재인간요청을처리하는총괄이공통판정코드를수정/검증/적용하고hold를해제한다.


## 2026-10-05 인간의 원 안 대상 확정과9307 도킹 계약 교정

사용자가 직접 **본체·배는 원 안, 발3개는 밖에서도 접지·정지 가능**하다고 확정했다. 이전v3 발3개 각각의 원 소속 조건은 과도한 해석이므로 이 정정이 우선한다. belly-near-ground-v4-body-stop-3d는 본체7.5cm 안·3D속도<.05·각속도<.2·10도·완전 굽힘 전, 실제 접지·발3D속도<.05인 발3개를0.5s 연속 확인한다. 발 위치의 원 소속은 진단만이다. 배바닥 원25cm 안·간격−.005~.10m·굽힘·안정1s·화물은 유지한다.

9000 exact READY d99ae41ef81d5c4a491b5ae1b02782934ad5240546d30723fd0f7c29606ebc96의 실제 Opus5.5max와 Codex는correct로 종합했다.8클립 seek/drop0 전체 재생과 기존 실제 프레임 관찰·이번 말기 장면·전체 시계열을 대조해 원수치0/4·actual failure를 보존했다. 과거pending도 남겼고 Opus의약13% 표본을 연속재생으로 만들지 않았다. 발 원 소속만 뺀 반사실 재채점은 trial1/2/3의 정지 선행조건을8.48/9.58/9.74s에 충족시키지만, 실제 하강/성공은 아니며 trial0은.36s 제동 릴레이로 남는다.

최신9307 actor·critic·Adam·seed·next_episode5745203을 보존하고 공통 scalar/batch/수치/HUD 조건과 연결된 stance_deficit 비용만 교정했다. 기존premature·weight−4·7104제한·8567기울기 비용·명령·PPO·49입력·8kg·5ms/20ms·지형·gap1·phase-bridge·전방위near는 유지한다.17검사와 실제headlessGPU9308·정확 로드·학습 표시창0·신규 손실0을 확인했다. 기존rollback189는 보존한다. 부분 굽힘 비용 자체의 마스크안과 제동 램프는 미적용이다.

9500은193노출,10000은693노출이다. full/goal0m/near의qualified/lower/hold·화물·기울기·지지 손실을 같이 반증한다. 반복치명적 실패나 zero-lower 교착은 노출량을 기다리지 않는다. trial0 릴레이가 재현되면 다음 단일 제어 후보로 다룬다.9500의 실제 성공은UNVERIFIED이며9000 승급은 없다. 상세는9000 counter synthesis와Trainlog 최신 항목을 따른다.


## 2026-10-05 9500 운영 프롬프트의 강제유지 오류 정정

9500에서 Opus는correct를 자문했지만 Codex는 생성 프롬프트의 `영상 전체 확인 불가이면 maintain`을 인간 지시로 읽어 유지했다. 해당 문장은 기존 직접 인간 정정과 충돌하는 운영 템플릿의 낡은 조건이다. 영상 확인의 구체적 보류와 실제 실패 교정을 분리한다. 승인된 counter 완료 후 확인된 반복·치명적 실제 실패는 근거 있는 교정을 진행할 수 있고, 도구 부족만으로 유지에 묶지 않는다. 수치 원flag의 실패도 반대 측정/기준/해석 검토 대상으로, 실제목표와 근거에 따른adjudication을 한다. 실제 실패는 승급할 수 없다. 현재10000과 이후500n은 최신review-dispatch.evaluation_policy_override를 판정 전에 읽는다. 이전9500 영수증·실패·Opus는 고쳐 쓰거나 반복하지 않는다.


## 2026-10-06 10500 회전 테이퍼 비용 교정

10500 exact READY 8e4e57e1eea2cb7a0ef4289506269936824d282c44810ed344b3c3b5f72c53d0는 수치0/4·출발고착3건·부분하강1건의실제실패다. Opus5.5max와Codex종합correct로 최신10619repair actor·critic·Adam·seed·next_episode5994028을보존하고 공유turn_error만 .6~.9rad yaw-only방위의연속share로교정했다. 기존순수회전cmdXY<1e-6은share1로비트보존하며 weight-4·phase<2·d>.3이다. 5040CPU조합중4752테이퍼밖비트동일·31검사PASS·실제headlessPPO10620·정확로드·신규손실0을확인했다. 효과는UNVERIFIED다.

전방위near를사분면으로좁히는OpusG안은인간계약과충돌해기각했다. 직접phase2reset·평균정지·명령/teacher/critic/HW변경은미적용이다.10113hinge·7104굽힘·기존비용·PPO·49입력·8kg·mixed지형·gap1·phase-bridge·v4성공계약을유지한다. 이교정은이미비용이켜진trial0/2순수회전이나lower정체를해결했다고주장하지않는다.

11000은새381노출로400미만조기안전확인,11500은881노출이다.>=400테이퍼정체감소50%미만또는정식2초고착재발이면새share를기각/재검토한다.종류별충분사건unsafe2배·반복치명적실패는즉시대응한다.기존hinge는11000에서887노출반증을유지한다.74243terminal의qualified/lower/도착0은maprefreshbootstrap절단을포함한전체rollout노출0의증명이아니다.

전체/확대320페이지·7450시계열행을실제확인했지만브라우저부재로연속재생영수증0이며일부발가림은pending_visual이다.수치반대측정/기준/해석을재검산해실제미달adjudicated_fail로종합했고 원본과보류·승급금지를보존한다.근거는10500 counter synthesis와Trainlog042다.


## 2026-10-06 11000 안전 반증 우선 롤백

11000 exact READY b105b672441f36f36ad08db817f2baccb3ac5f6808822b3e27c4ab1acf886b0c는정식0/4·출발고착1건·24~34cm부분하강3건이다. 실제Opus5.5max와Codex종합correct로near.30unsafe136/3103→303/3144(2.198887배,양창30건이상)의등록된즉시안전조건을우선했다. 최신11123repairactor·critic·Adam·seed·next_episode6080744를보존하고10619turn_error연속share만원래순수회전boolean으로철회했다. weight−4·명령·다른보상·PPO·49입력·8kg·물리·지형·gap1·phase-bridge-v1·전방위near·v4성공기준은유지한다.37CPU검사와실제headlessPPO11124·정확로드·신규정책손실0을확인했다. 효과는UNVERIFIED다.

교정선정전에종류별안전반증대조를끝내지못해P1 goal0m전용lower시작을11121~11123에적용한순서오류를보존한다. P1source/metadata는철회했으며현재모든reset은기존phase0다. 중간3업데이트의배운정책과Adam을지우지않았고관련소스·manifest·로그를counter/intermediate-P1에보존했다. P1에서하강평균보상신호가생겼지만정식성공/회복증거는아니다.향후반증검산은선정/repair/소스수정전에완료한다.

11500은롤백377노출로400미만조기안전검토,12000은877노출이다. >=400에서near.30unsafe30%감소·full화물/unsafe및모든종류안전을확인하고반복치명적실패에는즉시대응한다. full출발고착·하강정체·std상승·near.50edge문제는미해결이다. P2std상한·P3명령·teacher/critic/HW는미적용이며P1은새근거에서다음단일후보다.10113hinge887노출반증은충족했고충분해결가설을기각했으나기존정상서기역유인을되살리는철회는보류했다.

전체/확대324페이지·7600시계열행을실제확인했지만브라우저부재로연속재생영수증0이며일부발가림은pending_visual이다. 수치/영상반대측정·기준·해석을재검산한actualfailure/adjudicated_fail·원결과·승급금지를보존한다. 완료episode887/887docking평균0과74065terminal의lower0은전체rollout0의증명이아니다. 근거는11000counter synthesis와Trainlog043다.


## 2026-10-06 인간 정정: 두 평가는 기준을 조율하는 도구다 (최우선)

사용자 원문: "수치 상으론 통과인데 영상에서 동작이 목적한 것과 다르게 나타나거나 영상은 통과했지만 수치가 [실패]하면 기준이 빡빡한 것이니 조율하라고." 이 규칙은 위의 모든 수치·영상 판정 규칙보다 우선한다. 같은 문제가 다시 생겨도 사용자 개입 없이 처리하도록 아래 장치를 매500n 심사에 강제한다.

| 경우 | 의미 | 조치 |
|---|---|---|
| 수치 통과, 영상에서 목적과 다른 동작 | 수치 기준이 느슨하다 | 결함을 잡는 조항을 gating으로 올린다(tighten) |
| 영상 통과, 수치 실패 | 수치 기준이 빡빡하다 | 막은 조항을 diagnostic으로 내리거나 25% 관용으로 완화한다(demote/lenient) |
| 둘 다 통과 | 정상 | 무결성을 확인하고 승급한다 |
| 둘 다 실패 | 실제 실패 | 학습 또는 제어를 교정한다 |

### 매500n 심사 절차 (생략 금지)

1. `python scripts/gate_calibration.py sheets --evidence <stage_S/model_N/full-sweep>`로 미션별 프레임 시트를 만든다.
2. 시트를 실제로 보고 `operator-review/visual-trials.json`에 미션마다 pass/fail·관찰·결함을 쓴다. "pending"은 허용하지 않는다. 연속 재생 도구가 없어도 프레임으로 판정한다.
3. `vendor/IsaacLab/.venv/Scripts/python.exe scripts/gate_calibration.py calibrate --evidence <...>`를 실행한다. 결과 `operator-review/calibration.json`의 `required_action`이 다음 조치를 정한다.
   - `promote`: 승급한다. `lenient`가 true이면 2026-10-02 사용자 관용(25%) 승급이다.
   - `criterion_change`: 기준을 고친다. 보상·전략·제어·관측 교정은 금지한다(`training_change_allowed=false`). demote는 `apply --status diagnostic`, tighten은 후보 조항을 `apply --status gating --video-trials <근거 미션>`으로 적용한다. 후보가 없으면 결함을 측정하는 새 조항을 `STOP_CLAUSES`와 criteria.json에 추가한다.
   - `recheck_video`: 수치가 낙상·화물 손실 같은 안전 실패를 기록했다. 영상을 다시 본다.
   - `user_decision`: 사용자가 정한 조항이 25% 관용을 넘어 영상 통과 미션을 막았다. 측정값과 함께 사용자에게 묻는다.
   - `train`: 두 평가 모두 실패다. 이때만 학습 교정을 한다.
4. `calibrate`는 같은 단계의 과거 모든 심사를 현재 기준으로 다시 판정한다. `promotion_candidates`에 있는 심사는 그 심사로 승급을 진행한다. `needs_visual`에 있는 심사는 영상 판정을 먼저 한다.
5. `calibrate`는 현재 기준 계약이 학습에 적용된 시점 앞뒤의 훈련 성공률을 비교한다. 성공률이 절반 아래로 떨어지면 `revert_last_criterion_change`, 0.05 미만에 머물면 `check_gating_clauses_in_training`이며, 이때 `train`은 `criterion_change`로 바뀐다.

### 강제 장치

- 판정 조항은 `src/loadshift_q/criteria.json`에만 있다. `docking.stop_trigger`(제어·정책 관측 `dock_phase`·하강 보상·수치 게이트 공통)는 gating 조항만 쓴다. 나머지는 진단이다.
- 에이전트는 영상 근거(`video_trials`) 없이 조항을 gating으로 올릴 수 없다. `load_criteria`가 이를 거부한다. 문서 문구만으로 기준을 강화하지 않는다.
- criteria.json은 `scripts/gate_calibration.py apply`로만 고친다. 바꾸면 계약 이름이 바뀌고, 이전 계약의 기록은 시계열로 다시 판정된다.
- `training_gate.gate_assessment`는 미션별 영상 판정이 없으면 `visual_required`, 불일치가 있으면 `criterion_calibration_required`를 반환하고 승급을 막는다.
- 원본 수치·영상 결과는 지우지 않는다. 판정 영수증에 calibration.json을 남긴다.
- 2026-10-02 사용자 지시: "승급할만 하다 싶으면 너무 엄격하게 보지 말고 승급시켜." 사용자 조항의 25% 관용으로 구현돼 있다.

2026-10-06 첫 적용: 8500 영상 4/4 통과·v4 수치 0/4(본체 3D 속도·각속도 조항이 정지를 0.34~0.44 s로 끊음)로 v4가 빡빡함을 확인해 해당 조항을 diagnostic으로 내렸다. 현재 계약 belly-near-ground-v5-video-calibrated-stop. 11000 재판정 결과 8500이 승급 후보다. 근거: artifacts/verification/video-calibration-20261006/.
