# LoadShift-Q 7000 부모 판단 자료

2026-10-02 현행 승인 계약과 실제 실행을 대조했다. **7000 정식 full-sweep 0/2 실패, stage1 유지 권고, 승급 적용 없음.** 부모가 판단·방향을 맡고 이 Codex 세션이 지시된 작업을 수행한다. 보상·파라미터·학습 코드 변경은 적용하지 않았다.

## 실행과 충돌 방지

- 실제 repo: `C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q`, branch `codex/belly-docking-curriculum`.
- logical run: `runs/delivery/20261001-143859/`; 실제 execution: `runtime/continue-s1-u6993-1790919537675772500/`.
- 학습 PID21180, 부모venv launcher PID21280는 동일 작업의 프로세스 계보다. 별도 학습/평가 작업을 시작하지 않았다. 기존 controller는 turn.completed 뒤 정상 종료됐다.
- 7000 full-sweep READY 완료 후 같은 PID가 학습을 재개했다. 현황은 `status-audit.json`의 관찰 시각·카운터를 따른다. 다음 경계는7500이다.
- 자동 보상/코드/승급 판단이 부모 역할과 충돌하지 않도록 native automation `loadshift-q`를 ACTIVE→PAUSED로 바꾸고 원본byte 백업·SHA를 남겼다. GPU 학습은 계속 실행 중이다. `controller-pause.json` 참조. 부모 지시 없이 자동 제어를 재활성화하지 않는다.
- 7000 checkpoint SHA `d05b0b89a2a6482683b601987313c4c9e6050a158b1ac1d4613f116f3d6ff233`. actor/critic/optimizer 존재, iter7000, LR.0001, seed20260930, episode1631560,8kg, recovery19 보존. actual7000과 누적lost2354를 뺀 동결 정책 유효 업데이트4646을 구분한다. lost는 기존2322와 최근 미저장32의 합이다.
- 12개 source SHA·profile SHA·asset SHA가 실제 manifest와 일치한다. 고정8192/rollout32/epochs4/minibatches4/LR.0001fixed/clip.1/entropy.001/CPU8/nconmax64/njmax256, physics.005/control.02/49inputs 유지. quiet duty.5 유지.

## 7000 정식2m 평가

동일 frozen7000으로 새 시드16131165/1804557059, 각24초/1200행/600 native1280×720 raw+labeled video frame을 생성했다. 공식verify가complete=true, 공식review gate가passed=false다. READY/freeze/pt/evaluation/59원본파일의size/SHA를 검증했다. 영상은 각각25native프레임0..23.96초를 실제로 확인했으며 **연속 재생 인증이 아니다**. 수치 실패를 근거로 통과시키지 않았다.

| 지표 | trial0 | trial1 |
|---|---:|---:|
| 전체2m 성공 | 실패 | 실패 |
| 설정 초기 목표 방향(yaw0에서 재구성) | +157.829° | +126.767° |
| 방향 구간(abs) |135–180°|90–135°|
| 최초지지정지 완료 |11.56s|11.74s|
| stage1 기한 |8s|8s|
| 초기4s 목표거리 감소 |.646m|.311m|
| 초기8s 목표거리 감소 |1.353m|1.316m|
| 8s 목표거리 |.646m|.684m|
| 최종 복부간격 |4.745cm|5.241cm|
| 최종hold |11.20s|0s|
| docking verified |true|false|
| 전체 최대max(absroll,abspitch)|14.113°|14.997°|
| 최종roll |9.909°|11.647°|
| 낙상/화물손실 |없음/없음|없음/없음|

trial1은11.74~24초에계속lower다. 다리굽힘·저속·발4개·복부간격은확보해도roll이10도를넘어hold시작못한다. trial0은hold를확보했지만최종roll여유.091도뿐이다. 두미션 모두접근기한실패다. 서로다른seed인6500의13.26/16.40초보다짧지만보상변경의인과효과나통계개선을인증하지않는다.

실제 초기yaw/heading error·명령 벡터·정확한turn duration은현재시계열에없어실측UNVERIFIED다. 초기 방향 숫자는identity초기자세/reset무작위화없음/grid/goal좌표를소스로확인해재구성한설정값이다. 영상의몸체회전을명령추종의정확한시간값으로대체하지않았다. 접촉시점·최소자세·phase세부값은 `audit7000-report.md`/`audit7000-summary.json` 참조.

영상시간대는 `7000-trial-{0,1}-part-{0,1}.jpg`,원본은 `../full-sweep/trial-{0,1}/mission-labeled.mp4`다. 각영상/시계열SHA는정식evaluation과frame review manifest에연결했다.

## 6500 대비와학습aggregate한계

6500당시current-stage원본은새full-sweep승급자료가아니다. 당시전체2m두미션모두늦은접근이지만hold8.94/6.10s를확보했다. 첫4초이동거리와목표거리감소를분리하면돌아다니며목표방향을잡지못한것이주병목이다. yaw명령미측정이원인확정의한계다.

정확6500SHA와일치하는당시source를복원해대조했다. mission_speed의4→8/s와delivery의goal_progress weight.2→10/phase<2조건이검증된학습보상차이다. 순수turn(angle>.6rad),최저접근명령.20m/s,stop반경.05m은6500에도이미있었다. 고정PPO·물리·성공기준은동일하다. quiet UI/pacing와실행경로/500sweep변경은학습보상차이와분리한다.

6500동결학습창의2m종료표본configuredinitialrouteheading별성공/표본은abs0–45°473/1915,45–90°21/1849,90–135°0/1894,135–180°0/1837이다. 0m표본은별도4357개/성공4222개다. 이것은정식평가성공률이나생존군포함통계가아니다.

6993→7000학습창은7updates×32steps×.02=4.48sim초다. 0m1716개/성공1661,2m36개/모두접근중unsafecontact종료지만2m생존군은창이짧아아직종료하지않았다. 종료비율이rollouttransition비율을뜻하지않는다. 부모지시대로이비율만으로연습비율을바꾸지않고보상을추가증폭하지않는다.

## 승인된동작과완료조건

최신권위는 `AGENTS.md`, `docs/BELLY_DOCKING_WORKFLOW.md`, `src/loadshift_q/docking.py:7`, `src/loadshift_q/mission_speed.py:48`, `src/loadshift_q/training_gate.py:613`이다. 과거10000승급/실접촉필수/3×100등문서규칙은현재계약이아니다.

1. 자유6DOF화물8kg로전체2m이동한다. 목적지circle반경.25m이며stage별기한안에거리<.075m/수평속도<.05m/s/max(absroll,abspitch)≤10°/발3개이상으로.5s정지한다. 명령은거리<.05m에서0이다. 기한은8+1.5(stage−1)s이며낮추기/hold시간을포함하지않는다.
2. HFE최약절댓값≥.85rad/KFE≥1.7rad로다리를굽힌다. 실제rootquaternion/pad-offset으로계산한belly-bottom-centre가목표원안이며clearance−.005~.10m다. 보상목표.08m이고실제접촉은필수가아니다.
3. 자세≤10°/발3개이상/3Dlinear속도<.05m/s/angular속도<.2rad/s/화물보존/낙상없음을1s연속유지한다. 전episode최대24s이내여야한다. cargo상대위치허용은absX≤.31m/absY≤.23m/Z.20~.55m이며unsafe접촉·tilt45°초과·과도한bellyforce>1800N등실패를제외한다.
4. 매stage-local500n의정확동결모델로1→현재→1→현재의full-sweep을한번생성한다. 모든미션은새seed/map/cargo의전체2m이며현재stage중복평가없다. READY/SHA/모든영상/전체시계열/고정수치/실제동작을검토한full-sweep만한stage승급한다. 부모가승급지시하면promote→awaiting_stage_change→반환resume_run에resume--gui/Detach→handoff소비와새stage0을검증한다.
5. stage9의18미션전부통과하면정적교육과정완료보고후유지한다. stop하지않는다. 각stage두랜덤family미션이므로모든family통계검증이나센서기반적재추정연구전체완료를뜻하지않는다. 현재정책은B0transfer다.

| Stage |랜덤family|severity(cm)|접근+지지정지기한|
|---|---|---:|---:|
|1|flat|0|8s|
|2|slope/blocks/rocks|2|9.5s|
|3|slope/blocks/rocks|5|11s|
|4|위+stairs/rubble|9|12.5s|
|5|동일|14|14s|
|6|동일|18|15.5s|
|7|동일|22|17s|
|8|동일|26|18.5s|
|9|동일|30|20s|

`severity`는생성입력값이며직접모든실측높이를뜻하지않는다. 추가native보간을적용한경사·blocks±noise·rockspeak·stairs한단·rubble높이/개수·착지판의정확표와파일경로는 `stage-contract.md`에있다. 실제stage정의는 `scripts/delivery_workflow.py:135`의make_cfg다.

## 다음지시선택을위한권고

**권고A:행동을바꾸기전계측추가.** 실제rootquaternion/yaw,localgoalheadingerror,commanded/actualbodyvelocity,phase별turn/translation진행과2m/0m+heading별rollout점유·성과를기록한다. 이코드변경은부모지시를받은뒤repair저장/GPU잠금해제→최신policy/optimizer/count/seed/episode/8kg보존→관련회귀검증→Detach동일stagecontinue→첫완료update/동일PIDnativeframe검증순서로적용한다. 예상효과는회전제어/명령추종/XYdrift와lower자세정착원인을분리하는것이다. 위험은추가CPU전송/JSON크기·평가wall-clock증가이며49입력/보상/PPO/성공기준은바꾸지않는설계다. 아직구현하지않았다.

**대안B:현재코드그대로7500까지학습.** 변경회귀위험은없으나같은계측공백과낮춤자세실패가다음경계에도남을수있다. 현재학습은이상태로계속돌고있다. 학습초기화/coldreset/시간·자세·반경기준완화는권고하지않는다.

부모의최신역할분담지시에따라학습코드/보상/파라미터/승급수정방향을기다린다. 이번에적용한것은중복제어방지와완료평가의실패기록·보관뿐이다.
