# 현재 운송·도착 학습 계약

## 2026-10-03 사용자 정정

초기학습은 `mixed-natural-initial-v3`, 운송 미션은 `corner-5to8-v1`이다. 모든 1~9단계는 복합 맵 하나이며 기준 사면은 3/5/8/12/18/24/28/32/36도다. 6단계 산악 진입, 7~9단계는 너덜·암반 능선·골을 포함한다. 큰 사면과 능선·골에 작은 요철, 실제 충돌 메시의 바위·파편·암반 단차를 결합한다. 평지 baseline은 무적재 보행 비교용이다. 조사 근거는 [설계](REALISTIC_INITIAL_TERRAIN_PLAN.md), 과거 2m 이미지 예시는 [이미지](INITIAL_TRAINING_MAP_EXAMPLES.md)에 보존한다.

맵 크기는 8×8m다. 시작은 경계에서 0.8m 안쪽 네 코너 중 하나이며, 도착까지 수평직선거리 5~8m를 균등 추출한다. 실제 우회 주행 길이는 더 길 수 있다. 새 batch/정식심사의 seed마다 코너·거리·방향·지형을 다시 만든다. 출발·도착의 지지 공간만 국소 확보한다. 도착은 반경0.25m, 순수 노란색 72개 연결 선분(화면두께4px)의 열린 원으로 표시하며 충돌 물체가 아니다. 카메라 overview는 로봇과 도착을 함께 잡는다.

사용자는 2단계1988부터 재개를 명시했다. 원본 `interrupt_1988.pt`의 정책과 optimizer, 단계별 count1988, seed20260930, next_episode2226709, 화물8kg를 보존한다. `continue --gui --resume-user-stop --mission-upgrade --distance8`로 거리 계약을 변경한다. 승급 전 단계 count를0으로 만들지 않는다. 과거 2m 성공을 새 거리 성공으로 인정하지 않는다. 새 사용자 stop/창 닫기는 다시 명시적 재개까지 존중한다.

## 성공·학습 기준

전체5~8m 접근 → 원안 발3개 이상0.5초 지지정지 → 다리 굽힘 → 배바닥 중앙 지면10cm 이내 → 1초 안정유지·화물보존이다. 접근/지지정지 기한은 `(8+1.5*(단계-1))*(실제거리/2)`초다. 기존 2m 시간 예산을 거리와 비례시킨다. 낮추기/유지 시간은 접근 기한에 포함하지 않으며 전체 episode/녹화 길이는 접근 기한+8초를 올림한다. 기존 2m 증거에는 기존 시간을 사용한다.

원반경0.25m, 자세10도 이내, 저속, 실측 배근접을 확인한다. `belly-near-ground-v2`, 높이 보상목표8cm, 오차−0.005m 허용, 실제 배접촉은 선택이다. 마커 높이가 아니라 실제 quaternion·pad 오프셋·지면 높이를 쓴다.

12288/rollout32/epochs4/minibatches4/LR0.0001fixed/clip0.1/entropy0.001/CPU8/nconmax64/njmax256, 물리5ms/control20ms/49입력은 고정이다. GUI는 같은 실제 GPU batch의 env0이며 `same_training_state=true`, `separate_physics=false`, `policy_replay=false`, ViewerPID=학습PID를 확인한다. CPU 재생을 학습 GUI로 쓰지 않는다. 25% 0m 낮추기 연습은 유지하되 보이는 env0은 전체 거리 미션이다. 0m 연습은 운송 성공 근거가 아니다.

접근/제동 거리감소 보상10, 시간비용8/s, 기존 자세/지지/굽힘/teacher 가이드를 유지한다. 거리·맵 변화의 실제 정책 효과는 새 전체 미션 영상과 시계열로 검증하며 코드 변경만으로 개선을 주장하지 않는다.

## 500n 완료 이벤트 심사

학습은 판단과 독립적으로 계속한다. 완료 PPO500n마다 정확한 동결 model_N.pt로1→현재→1→현재의 한 full-sweep을 만든다. 각 미션은 새seed/map/화물과 전체5~8m다. 현재단계 두 미션도 이 안에 들어 있으므로 중복 심사를 만들지 않는다. 파이프라인은 판단/승급하지 않는다.

30분 하트비트를 폐기한다. full-sweep READY를 마지막으로 작성하고 완전한 freeze/pt/manifest/files SHA를 검증한 순간 이벤트를 넣는다. 이벤트가 기존 단일 Codex 운영 컨트롤러를 실행한다. 현재 데스크톱 대화의 직접 CLI 재개는 앱 writer 잠금으로 거부되므로 별도 저장 대화 없이 `codex exec --ephemeral`로 운영 컨트롤러를 실행한다. 이는 추가 리뷰어·위임이 아니다. 모델의 주기적 실행/학습 감시 루프는 없다. 상세는 [이벤트 심사](ARTIFACT_EVENT_REVIEW.md).

모든 단계 두 순회의 전체 시계열과 전체 영상을 확인한다. 표본프레임과 연속재생을 구분하고 대표 사진/0m 연습만으로 통과시키지 않는다. 판정은 maintain/correct/promote이며 이벤트ID와 정확한 READY SHA의 영수증을 남긴다. 같은 완료 리뷰는 반복하지 않는다. 영상 전체를 확인하지 못했다면 유지·검토보류로 기록하고 통과를 만들지 않는다.

반복/치명적 문제는 실제 교정한다. repair 저장→GPU 해제→수정/관련검사→same-stage continue(근거 있는 rollback만 correct)→첫 update/nativeframe→새 증거 효과 확인이다. 정책/optimizer/count/seed/episode/8kg를 보존한다. 학습 포기·교정 횟수 제한·실패 승인 대기는 없다.

무결성을 갖추고 stage-gate-v2(AGENTS.md: 큰 표본 훈련 성공률 + 보정된 정식 미션 75% 이상, 낙상·화물 손실 0, 현재 단계 2개 중 1개 이상)를 통과한500 full-sweep만 review/promote한다. 승급 후 awaiting_stage_change를 확인하고 반환 resume_run에 resume --gui/Detach를 한 번 실행하여 소비기록·새 단계0을 확인한다.9단계 통과는 완료보고+유지이며 stop하지 않는다. 과거772/852 수동심사는 재실행하지 않는다.

## 경로·게시

한 logical run은 `runs/delivery/<session_id>/`,500n은 `stage_S/model_N/{model_N.pt,freeze.json,full-sweep/}`다. 재시작 메타데이터는 `runtime/<execution-id>/` 형제 폴더다. run.json.active_execution/active-run과 과거 이동 경로는 run_paths.py로 해석한다. 원본 증거의 바이트/경로 문자열은 재작성하지 않는다.

진단은 시험한 정책 폴더 아래, PPO 로그는 logs/learning/<session_id>/<execution-id>, Detach 로그는 logs/learning/<session_id>/launches/, 운영자 파일은 logs/operator/, 컨트롤러 로그는 logs/controllers/다. 모든 GPU 작업은 gui_learning.ps1 -Mode Detach로 콘솔 숨김/nativeGUI 표시·파일 stdio를 사용한다.

게시본은 artifacts/training/<session_id>/stage_S/model_N/이다. 완료500의 pt를 pending 선게시하고 READY 영상/시계열/수치/리뷰를 추가 게시한다. 실패도 보존하고 해시를 대조한다. 실제 적용 학습 변경은 Trainlog, 구현은 devlog에 남긴다. 관련 파일만 branch 확인 후 명시 stage·UTF8 한글 commit·push·원격 SHA를 확인한다.


## GUI 표시 교정

학습 배치의529개 타일은 물리 병렬화를 위한 것이며 GUI에는 선택env의8×8m 타일 하나만 표시한다. 원본 USD 충돌 메시의 좌표/삼각형/displayColor를 그대로 추출하고 renderer에서 전체 static terrain 배치만 숨긴다. 흙·바위·파편·단차 색을 유지하며 선택env가 바뀌면 표시 맵도 바뀐다. 물리/PPO/미션 맵 계약은 유지한다. 공유 창 재바인딩 시 표시·복원·활성화를 수행하고 viewer-status.window의실제 HWND/PID/os_visible/minimized로 검증한다. 닫힌환경의유리renderer참조도해제한다. 렌더 PNG만으로 OS GUI가 열려 있다고 주장하지 않는다.


## 2026-10-03 명시적 오푸스카운터 교정

오푸스카운터는 명시적 호출 때만 사용하는 추가 적대 검토다. 기본500 이벤트 운영은 Codex 단독이며, 이번 완료2000 추가심사에서 Opus5.5/high와 Codex 모두교정을판정했다. 접근중전체굽힘cost−4(phase<2/거리>0.3)와방위0.6~0.9rad의연속xy명령전환을적용했다. 종료world는기본서기를뜻하는raw0액션대신마지막유한목표를유지한다. PPO/49입력/8kg/지형/실패seed/성공기준은유지한다. 보상·control효과는새2500 full-sweep으로검증한다. 발좌표/타일경계거리/목표기준간격별칭과녹화미션의국소지면간격을함께보존한다.


2026-10-03 사용자 추가 정정: 이번만 적용하던 오푸스카운터를 인간 중단 전까지 모든 이후500n 승급심사로 지속 활성화했다. 현재 유효한 지속 호출이 기본 단독 규칙보다 우선한다. Opus5.5/high 적대 검토와 Codex 독립 의견을 대조해 판단하고 실패 원인 제거안을 실제 교정한다. 상세는 ARTIFACT_EVENT_REVIEW.md 및 opus-counter/SKILL.md.


## 2026-10-04 6000 코너 경계 교정

정식6000은2/4 실패로 correct/pending_visual이다. 실제 Opus5.5 max 의견과 Codex 검산으로 학습 타일 배치를 `isolated-8m-gap1-v1`로 바꿨다. 각 mixed8×8m 메시·출발점·목표 높이를 보존하며23×23 배치 피치를8→9m, 타일 간 물리적 빈 간격을0→1m로 둔다. 단일 정식8×8m 생성은 기존 native generator를 쓴다. 유한 간격 뒤에는 다른 섬이 존재한다.

repair6098의 actor·critic·Adam·seed·next_episode·8kg를 보존해 headless Detach continue를 한번 실행했고6099완료를 확인했다. `phase-bridge-v1`의 전방위 near 연습과 기존5589 lower 보상은 유지한다. 6500은402노출 안전 확인,7000은902노출,7500은1402노출 반증이며 경계를 기다리지 않는다. 원본 실패·기존 lower 반증·연속재생 미완료 상태를 보존한다. 상세는6000 counter synthesis와 Trainlog032를 따른다.

## 2026-10-04 6500 원 안/밖 제동 명령 구분

새6500은 전체 영상 확인을 끝냈고2/4 실패로 complete_failed/correct다. 두 실패는 원을 지나친 뒤 lower 이전에 굽힌 채0.12~0.22m에서 고착했다. 한 Opus5.5 max advisory와 Codex 검산 후 단일 명령 교정을 적용했다.5~7.5cm 구간의xy만0.20→0.04m/s,5cm 미만0,7.5cm 이상은 이전과 비트 동일이다. BRAKE_RADIUS·success 기준·lower override·보상·PPO·지형·phase-bridge는 유지한다. 최신6614 정책/Adam에서 headless continue하여6615를 확인했다. 효과는 새500 증거에서 확인한다.

7000은386노출 안전 심사,7500은886노출 반증이다. 실패 때문에 다음 경계까지 운영 교정을 미루지 않는다. 기존 lower 비용을 피해 phase 전에 굽히는 현상은 전체 하강 구간으로 평가하며 다음 단일 후보로 남겼다. 현재 훈련창의 full/goal0m 도착률62.02/92.62%를 기준선으로 쓰고 과거 다른 배치의92/99%와 혼동하지 않는다. 원본 실패·현재 수치 성공boolean과 전체 동작의 위반을 함께 보존한다. 영상 확인 방식은 VIDEO_REVIEW_WORKFLOW.md, 실제 조치는 Trainlog033과6500 counter synthesis를 따른다.


## 2026-10-05 성공 조건 정렬

현재 공통 계약은 belly-near-ground-v3-foot-stop-3d다. 이전 v2 설명·기록은 역사이며 새 성공 조건은 [정렬 문서](CONTRACT_ALIGNMENT_20261005.md)를 따른다. 발별 원 안 위치·실제접지·3D정지0.5초와정지 후굽힘을 학습/수치/영상에 공통 적용했다. 8826정책/Adam에서8827부터 정본을 적용하며 기존PPO/49입력/8kg/맵을 유지한다. 과거boolean을 새조건 성공으로 해석하지 않는다.


## 최신 인간 정정: 독립 평가와 불일치 복핵

수치·영상은고정AND도자동OR도아니다. 한쪽만통과하면반대측정/기준/해석과통과평가의놓친실패를검토하고원결과를보존한근거기반adjudication으로최종판정한다. HUD가독립영상평가를대체하지않는다. 이지시는이전의모두pass조건/단순영상미확인veto해석을대체한다. 실제자료/정책/동결/SHA무결성은유지한다. 상세는[GATE_ADJUDICATION.md](../GATE_ADJUDICATION.md)를따른다.


Latest direct human definition2026-10-05: body/belly inside the destination circle; at least3 individually contacting stationary feet may be outside. Use belly-near-ground-v4-body-stop-3d and docs/CONTRACT_BODY_STOP_20261005.md. This supersedes the v3 individual-foot circle requirement. Keep body7.5cm/3D motion/angular/tilt/before-fold/0.5s and near-ground1s hold. Individual foot-circle counts are diagnostics, not a stop prerequisite or reward. Preserve old failures and use both independent assessments/adjudication.9307 preserved-policy application/9308 startup are verified; success effect awaits fresh500.
