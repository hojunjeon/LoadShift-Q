# LoadShift-Q

## 학습 운영

- 사용자만 학습을 중단할 수 있다. 사용자 stop/GUI close/save-stop/Ctrl+C는 명시적 재개 전까지 존중한다. 에이전트는 반복 실패·정체·게시 오류로 포기하거나 재개 승인을 기다리지 않는다. 문제를 수정하고 재시작한다. 교정 횟수 제한 없음.
- 학습은 하트비트와 독립적인 지속 파이프라인이다. 경계에서 끝나거나 판정을 기다리지 않는다. 카운터는 단계별 완료 PPO 업데이트이며, 승급만 새 단계0으로 시작한다. 교정/재개는 실제 완료 수·현재 정책·optimizer·seed·episode·8kg 화물·계보를 보존한다. 저장되지 않은 가중치는 롤백으로 기록한다.
- **사용자 정정(2026-10-02): 승급 심사는500n이다.** 매500 완료 업데이트의 정확한동결 model_N.pt로1→현재→1→현재 두 순회를 생성한다. 각 미션은 새seed/map/화물 상태의 전체2m다. full-sweep 안에 현재단계 두 미션도 있으므로 별도중복미션을 생성하지 않는다. 과거10000주기를 대체한다. 파이프라인은 증거만 생성하며 판단/승급하지 않는다.
- 외부30분 하트비트가 최신완료500 full-sweep의 유지/교정/승급을 판단한다. READY·freeze·pt·manifest SHA가 완전한 증거만 읽는다. 작성 중 파일은 읽거나 복사하지 않는다. 동일SHA/계약의완료리뷰는 반복하지 않는다.
- 총괄은 판정 전용이 아니다. 반복/치명적문제는 코드결함이 없어도 보상/학습전략/관측/제어/정책을 좁게 확인해 실제교정한다. 검증된굽힘을 공식보행전체리셋으로 지우지 않는다. 첫완료update/nativeframe 확인 뒤 반환하고 새증거에서 효과를 확인한다. 경계를 기다리지 않는다.
- 별도검토에이전트·추가위임·다른채팅메시지·worktree·unrelated변경 금지. 총괄이 직접 확인한다. 사용자가 별도모델검토를 명시한 요청만 그 요청 범위에서 수행한다.

## GUI·물리·성공 기준

- GUI는 실제GPU8192 배치의 선택env(기본0)와 동일상태다. CPU재생/저장정책데모를 학습GUI로 쓰지 않는다. actual env/완료PPO/rollout/PPO최적화/동결영상생성상태를 구분한다. ViewerPID=학습PID, same_training_state=true, separate_physics=false, policy_replay=false와 실제nativeframe을 확인한다.
- 고정PPO:8192/rollout32/epochs4/minibatches4/LR.0001fixed/clip.1/entropy.001/CPU8/nconmax64/njmax256. checkpoint/manifest의값·SHA를 확인한다. 물리5ms/control20ms·49입력 유지. GUI나하트비트가 임의로변경하지 않는다.
- belly-near-ground-v2: 전체2m 접근+발3개이상.5초지지정지 완료≤8+1.5*(단계-1)초. 원반경.25m/다리굽힘/실제quaternion과pad오프셋에서계산한 배바닥중앙 지면간격≤.10m(오차−.005m 허용)/저속·10도이내자세/1초안정유지/화물보존을 영상과 전체시계열로 확인한다. 높이보상목표8cm. 실제접촉은 필수가아니다.
- 평지25%도착상태0m낮추기연습은 정식2m 주행의 성공/건전성 근거가아니다. 전체mission_distance를 구분한다. 표본프레임검사와 연속재생을 구분하고 대표사진/수치만으로 통과시키지 않는다.
- 최종9단계미만에서 모든단계 두회가 영상/수치/무결성을 통과한500 full-sweep만review/promote한다. awaiting_stage_change는오류가아니다. promote출력resume_run에resume --gui를Detach로 한번실행하고소비기록·새단계0·계보를확인한다. continue/correct/train으로우회하지않는다. 9단계통과는교육과정완료보고+유지이며 stop하지않는다. 과거772/852수동심사는완료되어재실행하지않는다.

## 실행·산출물 경로

- .agents/skills/loadshift-gui-learning/SKILL.md, docs/BELLY_DOCKING_WORKFLOW.md, docs/ARTIFACT_PATHS.md를 따른다. 외부작업은 scripts/gui_learning.ps1 -Mode Start/Heartbeat로gpt-6.1-sol/high/service_tier=default에 전달한다. 이미ControllerLauncher면 재귀실행하지 않는다. 한컨트롤러/한GPU작업만사용한다.
- 모든GPU작업은 -Mode Detach로 실행한다. 콘솔은숨기고 nativeGUI는표시한다. Start-Process/Start-Job의파이프상속방식을 쓰지 않는다.
- **한 run은 `runs/delivery/<session_id>/`이다.** 500n 산출물은 이 run의 `stage_<S>/model_<N>/`에 pt·freeze·full-sweep을 함께 저장한다. 재시작 정보는 `runtime/<execution-id>/`의 형제 폴더이며 다른 execution 안에 만들지 않는다. `run.json.active_execution`과 `active-run.json`을 공유 `run_paths.py`로 해석한다. 상태·manifest·artifact-paths·GUI 정보는 실제 runtime 폴더에 있다. source_run/session_id로 계보를 연결하고 resource-probe/CPUpreview/diagnostic는 복구 대상으로 쓰지 않는다.
- 진단은 run의 `diagnostics/`, PPO 로그는 `logs/learning/<session_id>/<execution-id>/`, 컨트롤러 prompt/stdout/stderr는 `logs/controllers/`에 저장한다. `runs/delivery/controller-state.json`·active-run.json·잠금은 전역 포인터로 유지한다. 이전 경로는 `runs/delivery/path-redirects.json`으로 해석하고 새 파일을 옛 중첩 경로에 만들지 않는다. 이전 증거·계보 JSON의 원본 바이트는 보존한다.
- **게시산출물은 artifacts/training/<session_id>/stage_<S>/model_<N>/** 이다. session_id는재시작/승급으로바뀌지않는다. 현재세션20261001-143859. 현재계보의기존500~6500게시본도이경로로모으고archive-migration.json에원래경로를보존한다. 원본runs증거는해시/계보근거로보존하며새학습출력은중첩하지않는다.
- 완료된모든500의pt/성공·실패전체mp4/시계열/수치/리뷰를보관한다. pt먼저pending게시후READY영상완료추가게시. interrupt_N을500경계로이름바꾸지않는다. publication.json에원본run·단계·stage count·500/full-sweep·ptSHA·파일상대경로/크기/SHA·READY SHA·완료/pending을기록하고원본/보관해시를대조한다. 실패원본보존/게시실패재시도/중복게시금지.

## 기록·Git

- **Trainlog는실제로적용한학습변경만** .agents/skills/trainlog/SKILL.md로docs/trainlog/yymmdd.md에이전→이후/이유/적용run·stage count·정책기원·검증을기록한다. 단순시작/진행/심사/게시만으로쓰지않는다. 현재수정은거리감소보상.2→10(approach/brake만)이며재개후적용기록을남긴다.
- 구현·문서독립작업을완료하면 $devlog(C:/Users/SSAFY/.codex/skills/devlog/SKILL.md)로docs/devlog/yymmdd.md에STARR·전역다음번호로추가한다. 이전기록을수정/삭제하지않고정정은새항목이다. 사용자결정/Codex구현·실제GPU/모의검사·실물검증의근거수준을구분한다. 비밀정보/원시인증로그금지.
- 사용자는관련산출물의반복커밋·푸시를승인했다. 매Git변경직전git branch --show-current확인,현재checkout에서관련파일만명시stage. reset/강제push/다른작업변경금지. 한글헤더+빈줄+바디,UTF-8메시지파일/git commit -F로줄바꿈보존. push후로컬HEAD/원격브랜치SHA일치를확인한다.
- pt·영상은artifacts/training의허용경로만추적한다. 100MB초과파일은정확한해당경로에GitLFS적용·업로드확인. 원본바이트를보존하고배포기록JSON을autocrlf로변경하지않는다. 게시실패로학습을포기하지않는다.
- 변경/새결과가없으면조용히반환하고 실제교정/재시작/완료/복구장애/필요사용자결정만알린다.
