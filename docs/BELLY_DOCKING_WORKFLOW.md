# 현재 운송·도착 학습 계약

## 2026-10-02 정정

학습은독립적으로지속한다. 단계별완료PPO500n마다동결pt로1→현재→1→현재를생성한다. 각미션새seed/map/화물/전체2m. 현재단계두미션이포함돼중복생성하지않는다. 파이프라인은판단/승급하지않으며30분하트비트가최신완료500full-sweep을유지/교정/승급한다. 이전10000주기는폐기다.

검토는READY/freeze/pt/원본SHA확인후전체시계열과영상으로한다. 표본/연속재생을구분하며0m연습/사진/수치만으로통과시키지않는다. 문제반복/치명적이면작은보상·전략·명령·정책교정을실제로적용한다. 저장/repair→GPU해제→수정/관련검사→same-stagecontinue/필요시correct→첫update/nativeframe→새증거효과확인이다. 학습포기/교정횟수제한/실패승인대기없음. 사용자중단은명시적재개까지존중한다.

## 성공 동작

목적지까지전체2m걷기→원안발3개이상.5초지지정지→다리굽힘→배바닥중앙지면10cm이내→1초안정유지·화물보존. 접근/지지정지완료기한8+1.5*(단계-1)초이며낮추기/1초유지는기한에포함하지않는다. 원반경.25m,자세<=10도,낮은선속도/각속도와실측배근접을확인한다. belly-near-ground-v2,높이보상목표8cm,오차−.005m허용. 실제접촉필수아님. 마커높이아닌실제rootquaternion/pad오프셋/goal_ground사용.

## 고정 학습·최소 교정

8192/rollout32/epochs4/minibatches4/LR.0001fixed/clip.1/entropy.001/CPU8/nconmax64/njmax256,5ms/control20ms/49입력유지. 실제GPUenv0GUI이며CPU재생아님. 평지25%0m도착상태낮추기연습/75%전체2m로굽힘을보존한다. 정식미션은항상2m다.

이번교정은접근/제동의실제거리감소보상가중치.2→10이다. 2m이동의명목총기여.4→20점(다른보상제외)으로강화해방향있는진행을즉시가르친다. lower이후이보상은0으로배로기어이동하는유인을주지않는다. 기존시간비용8/s·자세/지지/굽힘·teacher가이드와정책/optimizer를유지한다. 이는학습효과보장이아니며다음새7000증거에서8초접근·정지·낮춤을확인한다.

## 승급·산출물

모든이전단계두회가통과한500full-sweep만review/promote한다. 반환resume_run의awaiting_stage_change후resume --gui/Detach를한번실행해소비기록·새단계0확인.9단계통과는완료보고+유지,stop없음. 과거772/852수동심사완료,재실행없음.

실행은runs/delivery의형제폴더,게시본은artifacts/training/<session_id>/stage_S/model_N에모은다. 재시작의source_run/session_id와actual/policyrollback/seed/episode/질량을보존한다. 세부경로는[ARTIFACT_PATHS](ARTIFACT_PATHS.md). 실제적용변경만Trainlog,구현은devlog. ptpending선게시후READY영상추가게시,원본해시/한글커밋/원격SHA를확인한다.
