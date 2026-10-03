# 현재 운송·도착 학습 계약

## 2026-10-03 초기학습 지형 정정

현재 초기학습은 `mixed-natural-initial-v2`다. 1~9단계마다 하나의 복합 맵을 생성하며 기준 사면은 3/5/8/12/18/24/28/32/36도다. 6단계 산악 진입, 7~9단계 너덜·암반 능선·골을 포함하는 산악 구간이다. 큰 사면·곡선 능선·침식 골을 작은 요철과 분리하고, 바위·암석 파편·암반 단차를 실제 충돌 메시로 결합한다. 상부 작은 파편·하부 큰 바위의 배치를 사용하고 실제 2m 미션 경로에도 단차를 둔다.

출발과 도착의 지지 공간은 국소적으로 확보한다. 1단계도 generated mesh·실측 목표 지면 높이·모든 환경 종료 후 새 맵을 사용한다. 무적재 baseline만 평지다. 고정 PPO·5ms/20ms·49입력·8kg·25% 도착상태 연습·도킹 성공 기준·단계별 카운터는 유지한다.

운영은 사용자 요청으로 2단계1988에서 저장·중단돼 있다. 이번에는 코드와 CPU 예시에 수정했으며 운영 학습의 재개 권한은 부여되지 않았다. 새 지형의 실제 GPU 정책 성공·8192 메모리와 처리량은 미검증이다. 명시적 재개 뒤 실제 첫 업데이트/nativeframe과 적용점을 확인하고 Trainlog를 남긴다. 과거 영상과 계보는 원본으로 보존하고 새 계약의 승급 근거로 재해석하지 않는다.

지형 조사·설계는 [수정 계획](REALISTIC_INITIAL_TERRAIN_PLAN.md), 최종 이미지·측정값은 [맵 예시](INITIAL_TRAINING_MAP_EXAMPLES.md)를 따른다.

## 2026-10-03 초기학습 지형 정정

지형은 `mixed-natural-initial-v2`로 바뀐다. 모든 단계가 하나의 연속 복합 맵이며, 기준 사면은 3/5/8/12/18/24/28/32/36도다. 6단계부터 곡선 능선·골을 추가하고 7~9단계는 산악 구간으로 구성한다. 바위 군집·기울어진 암석 파편·불규칙 암반 단차를 같은 지면에 둔다. 2m 미션에도 암반 단차가 포함된다. 평지 baseline은 무적재 보행 비교용으로만 남는다.

출발·도착 지지 공간은 국소적으로 확보하고, 큰 사면을 평탄화하지 않는다. 모든 단계 학습 batch는 전체 환경 종료 뒤 새 맵으로 교체한다. 고정 PPO·5ms 물리·20ms 제어·49입력·8kg·25% 도착상태 연습·도킹 기준·단계별 완료 카운터는 유지한다. 이전 영상과 계보는 원본 그대로 보존한다.

현재 운영은 사용자 요청으로 2단계1988에서 저장·중단됐다. 생성기와 CPU 예시에는 수정이 반영됐지만 운영 학습은 재개하지 않았다. 실제 적용 효과·8192 GPU 메모리 및 처리량·정책 성공은 미검증이다. 명시적 재개 뒤 첫 완료 업데이트와 동일 PID native frame을 확인하고 실제 적용 Trainlog를 남긴다. 새 지형의 승급은 새 계약으로 생성된 완료500 full-sweep으로만 판단한다.

조사·구성값·한계는 [수정 계획](REALISTIC_INITIAL_TERRAIN_PLAN.md), 이미지와 측정값은 [맵 예시](INITIAL_TRAINING_MAP_EXAMPLES.md)를 따른다.

## 2026-10-02 정정

학습은독립적으로지속한다. 단계별완료PPO500n마다동결pt로1→현재→1→현재를생성한다. 각미션새seed/map/화물/전체2m. 현재단계두미션이포함돼중복생성하지않는다. 파이프라인은판단/승급하지않으며30분하트비트가최신완료500full-sweep을유지/교정/승급한다. 이전10000주기는폐기다.

검토는READY/freeze/pt/원본SHA확인후전체시계열과영상으로한다. 표본/연속재생을구분하며0m연습/사진/수치만으로통과시키지않는다. 문제반복/치명적이면작은보상·전략·명령·정책교정을실제로적용한다. 저장/repair→GPU해제→수정/관련검사→same-stagecontinue/필요시correct→첫update/nativeframe→새증거효과확인이다. 학습포기/교정횟수제한/실패승인대기없음. 사용자중단은명시적재개까지존중한다.

## 성공 동작

목적지까지전체2m걷기→원안발3개이상.5초지지정지→다리굽힘→배바닥중앙지면10cm이내→1초안정유지·화물보존. 접근/지지정지완료기한8+1.5*(단계-1)초이며낮추기/1초유지는기한에포함하지않는다. 원반경.25m,자세<=10도,낮은선속도/각속도와실측배근접을확인한다. belly-near-ground-v2,높이보상목표8cm,오차−.005m허용. 실제접촉필수아님. 마커높이아닌실제rootquaternion/pad오프셋/goal_ground사용.

## 고정 학습·최소 교정

8192/rollout32/epochs4/minibatches4/LR.0001fixed/clip.1/entropy.001/CPU8/nconmax64/njmax256,5ms/control20ms/49입력유지. 실제GPUenv0GUI이며CPU재생아님. 모든 단계 학습 batch의 25% 0m 도착상태 낮추기 연습/75% 전체 2m로 굽힘을 보존한다(2단계부터 평지 재현 batch에만 남아 약 5%로 줄었던 연습을 2026-10-03 모든 batch로 넓혔다). 험지 도착 패드 윗면은 패드 아래 가장 높은 지형점과 같다. 정식미션은항상2m다.

이번교정은접근/제동의실제거리감소보상가중치.2→10이다. 2m이동의명목총기여.4→20점(다른보상제외)으로강화해방향있는진행을즉시가르친다. lower이후이보상은0으로배로기어이동하는유인을주지않는다. 기존시간비용8/s·자세/지지/굽힘·teacher가이드와정책/optimizer를유지한다. 이는학습효과보장이아니며다음새7000증거에서8초접근·정지·낮춤을확인한다.

## 승급·산출물

모든이전단계두회가통과한500full-sweep만review/promote한다. 반환resume_run의awaiting_stage_change후resume --gui/Detach를한번실행해소비기록·새단계0확인.9단계통과는완료보고+유지,stop없음. 과거772/852수동심사완료,재실행없음.

한 logical run은 `runs/delivery/<session_id>/`이고, 500n 산출물은 `stage_S/model_N/`에 pt·freeze·full-sweep을 함께 저장한다. 재시작 상태는 이 run의 `runtime/<execution-id>/` 형제 폴더다. `run.json.active_execution`과 전역 active-run을 공유 run_paths helper로 해석하며 이전 경로는 path-redirects.json으로 찾는다. 원본 증거 JSON을 경로 변경 때문에 다시 쓰지 않는다. 진단은 시험한 정책 폴더의 `diagnostics/<id>/`, PPO 로그는 `logs/learning/<session_id>/<execution-id>/`, Detach 로그는 `logs/learning/<session_id>/launches/`, 컨트롤러 로그는 `logs/controllers/`, 운영자 파일은 `logs/operator/`에 둔다. 전체 배치는 AGENTS.md의 산출물 경로 규칙을 따른다.

게시본은 `artifacts/training/<session_id>/stage_S/model_N/`에 모은다. 재시작의 source_run/session_id와 actual/policyrollback/seed/episode/질량을 보존한다. 세부경로는 [ARTIFACT_PATHS](ARTIFACT_PATHS.md). 실제 적용 변경만 Trainlog, 구현은 devlog. pt pending 선게시 후 READY 영상 추가게시, 원본 해시/한글 커밋/원격 SHA를 확인한다.
