# LoadShift-Q 현행 stage 계약 감사

감사 시각: 2026-10-02 06:00:13 UTC. 읽기 전용으로 실제 저장소/생산 환경의 editable native 소스까지 대조했다. 학습 코드·보상·파라미터·실행·잠금·승급 기록은 수정하지 않았다. 표는 현행 생성식의 정의이며 실제 상위 단계 학습 통과나 지형 주파 가능성을 증명하지 않는다.

실제 repo: `C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q`.

## 1. Production stage 1..9

사용자 stage는 내부 level+1이다. `configs/gui_learning.json`은 PPO 프로필이며 stage 지형 수치를 정의하지 않는다. 실제 stage 지형 정의는 `scripts/delivery_workflow.py:135 make_cfg`, 특히 198~223행이다. native 패키지는 `vendor/IsaacLab/.venv/Lib/site-packages/__editable___isaaclab_17_0_2_finder.py`의 MAPPING으로 아래 vendor 소스를 직접 읽는다.

- s = stage별 severity, d = min(s/0.2, 1). 지형 generator의 difficulty_range는 (d,d)다.
- slope 설정은 [s·v/2, 2s·v], v∈[0.7,1.2]. native 보간 후 slope 파라미터는 s·v·(0.5+1.5d). 아래 각도는 atan(slope 파라미터)의 도 환산이며 경로 전체의 실측 최대 경사가 아니다. native 피라미드는 height_max=int(slope·8/2/0.002), 정규화한 X·Y ramp의 곱으로 높이를 만들고 중앙 platform에서 clip한다. 위치/방향별 실제 기울기, 0.10m 수평·0.002m 수직 격자 양자화와 collision mesh는 별도 확인 대상이다.
- blocks 설정은 [s/2,s]지만 native가 h=s(0.5+0.5d)를 구한 뒤 각 cell을 [-h,+h]로 무작위 이동한다. 따라서 아래는 **상하 높이 noise**다. 이웃 cell 간 단차는 최대 2h에 이를 수 있다.
- rocks는 전체 field의 최고 z를 s로 scale한다. 개별 돌이 모두 s 높이라는 뜻은 아니며 지질 실측·움직이는 자갈 모델도 아니다.
- stairs 설정은 [s/2,s·u], u∈[0.8,1.2]. native 보간 후 step=s[0.5+(u−0.5)d]. 아래는 계단 한 단 높이이며 전체 피라미드의 최고 높이가 아니다.
- rubble의 nominal height=h, count=25+int(20d). 상자들은 기울기·XY 크기도 있으므로 nominal height가 전체 지면 최고점과 같다는 보장은 없다.

| 사용자 stage (level) | 랜덤 family | s(m) / d | slope 파라미터 환산 각도 | blocks noise(cm) | rocks field peak(cm) | stairs step(cm) | rubble 명목 높이(cm) / 개수 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 (0) | flat | 0.00 / 0.00 | 0° | — | — | — | — |
| 2 (1) | slope/blocks/rocks | 0.02 / 0.10 | 0.52–0.89° | ±1.100 | 2.0 | — | — |
| 3 (2) | slope/blocks/rocks | 0.05 / 0.25 | 1.75–3.01° | ±3.125 | 5.0 | — | — |
| 4 (3) | slope/blocks/rocks/stairs/rubble | 0.09 / 0.45 | 4.23–7.23° | ±6.525 | 9.0 | 5.715–7.335 | 6.525 / 34 |
| 5 (4) | slope/blocks/rocks/stairs/rubble | 0.14 / 0.70 | 8.64–14.60° | ±11.900 | 14.0 | 9.940–13.860 | 11.900 / 39 |
| 6 (5) | slope/blocks/rocks/stairs/rubble | 0.18 / 0.90 | 13.12–21.78° | ±17.100 | 18.0 | 13.860–20.340 | 17.100 / 43 |
| 7 (6) | slope/blocks/rocks/stairs/rubble | 0.22 / 1.00 | 17.12–27.83° | ±22.000 | 22.0 | 17.600–26.400 | 22.000 / 45 |
| 8 (7) | slope/blocks/rocks/stairs/rubble | 0.26 / 1.00 | 20.00–31.96° | ±26.000 | 26.0 | 20.800–31.200 | 26.000 / 45 |
| 9 (8) | slope/blocks/rocks/stairs/rubble | 0.30 / 1.00 | 22.78–35.75° | ±30.000 | 30.0 | 24.000–36.000 | 30.000 / 45 |

stage2~3는 세 family를 균등 선택하며 stage4~9는 다섯 family를 균등 선택한다. 각 episode/batch에는 선택한 하나의 family를 사용한다. 내부 validation_family 지정은 family를 강제할 수 있으나 기본 production 전체 sweep은 랜덤 선택이다.

공통 geometry: tile 8×8m, blocks grid width 0.45m/platform width 1m, stairs step width 0.26~0.36m/platform 0.9~1.2m, slope platform 0.9~1.2m. rubble는 d에 따라 XY 크기 (0.25,0.18)→(0.4,0.25)m, 최대 기울기 10→15도이며 stage7~9에서 d=1이므로 크기/개수는 상단값이다.

`landing_terrain:84`는 목적지에 1×1m, 두께 0.04m의 수평 착지 상자를 추가한다. 중심 z=목적지 주변 ±0.5m와 겹치는 원 지형 triangle 최고점+0.025m라서 착지면 top=그 최고점+0.045m다. 원 경로는 유지하며 최종 낮추기는 이 추가 착지면에서 수행한다. 경로 전체의 주파 가능성을 계산하거나 보증하는 코드가 아니다.

Native 근거:
- `vendor/IsaacLab/source/isaaclab/isaaclab/terrains/height_field/hf_terrains.py:113`: slope linear interpolation.
- `vendor/IsaacLab/source/isaaclab/isaaclab/terrains/trimesh/mesh_terrains.py:77`: stairs interpolation; `:286,349`: blocks h 및 ±h noise; `:776~787`: rubble count/height/size/tilt interpolation.
- `scripts/delivery_workflow.py:77~98`: rock scale와 착지면.
- `scripts/terrain_cargo_reference_check.py:13~35`: 고정 convex rock proxy.

## 2. 공통 임무와 stage별 시간

정식 전체 sweep의 모든 미션은 새 seed, 새 map/화물 초기 상태의 **2m, 8kg** 운송이다. 미션 최대 길이는 모든 stage에서 24s(1200 control steps ×0.02s)다. 각 stage의 approach budget은 출발부터 최초 발 3개 이상·0.5s 지지정지 완료까지다. 이후 다리 굽힘과 1s 유지 시간은 이 budget에서 제외되지만 episode 24s 제한은 남는다.

| Stage | approach/support-stop deadline | 원거리 최대 전진 명령 | 해당 stage full-sweep 미션 수 |
|---|---:|---:|---:|
| 1 | 8.0 s | 0.5500 m/s | 2 |
| 2 | 9.5 s | 0.5093 m/s | 4 |
| 3 | 11.0 s | 0.4741 m/s | 6 |
| 4 | 12.5 s | 0.4435 m/s | 8 |
| 5 | 14.0 s | 0.4167 m/s | 10 |
| 6 | 15.5 s | 0.3929 m/s | 12 |
| 7 | 17.0 s | 0.3716 m/s | 14 |
| 8 | 18.5 s | 0.3526 m/s | 16 |
| 9 | 20.0 s | 0.3354 m/s | 18 |

속도 공식은 0.55/(1+0.08·level), deadline은 8+1.5·level. 위 전진 명령은 실제 속도 보장이 아니며 거리·방향 오차에 따라 제동/정지/회전으로 바뀐다. `src/loadshift_q/mission_speed.py:24~49`.

성공 조건은 `docs/BELLY_DOCKING_WORKFLOW.md` 및 `src/loadshift_q/docking.py`가 정의한다.

| 항목 | 현행 값/조건 |
|---|---|
| 목적지 원 | 중심/실제 belly bottom 모두 반경 0.25m 안 |
| 지지정지 진입 | base 거리 <0.075m, XY speed <0.05m/s, roll/pitch 절댓값 ≤10°, 발 ≥3개, 0.5s |
| lower의 굽힘 | 모든 fold joint의 최소 절댓값 HFE≥0.85rad, KFE≥1.7rad |
| 실제 배바닥 간격 | −0.005≤clearance≤0.10m; reward 높이 목표 0.08m |
| 안정 유지 | 다리 굽힘/원/간격/자세 충족, 발 ≥3개, 전체 linear speed <0.05m/s, angular speed <0.2rad/s, 연속 ≥1s |
| 접촉 | 실제 배 접촉은 선택. 접촉 발생 시 touchdown≤0.15m/s, force≤1800N; 허용되지 않은 몸체 접촉은 실패 |
| 치명 실패 | cargo loss, tilt>45°, 금지 몸체 접촉/과한 접촉 등 |
| 시간 판정 | 최초 지지정지 완료가 해당 stage deadline 이내여야 arrival/success; 늦은 낮추기 유지도 시간 실패 |
| 화물 | 독립 passive 6-DoF free 8kg; reset 상대 XY x∈[−0.04,+0.04], y∈[−0.02,+0.02]m, z=0.34m |
| cargo-loss bounds | robot 상대 abs(x)>0.31m 또는 abs(y)>0.23m 또는 z<0.20m 또는 z>0.55m |
| 정식 증거 | 동일 동결 pt, fresh seed, 2m, 영상 전체와 전체 시계열/manifest/READY/hash 일치 |

물리5ms/control20ms, 관측49(48 legacy+phase). 고정 PPO=8192env/rollout32/epochs4/minibatches4/LR0.0001 fixed/clip0.1/entropy0.001/CPU8/nconmax64/njmax256. `configs/gui_learning.json`, `src/loadshift_q/isaac/delivery.py:183~250`, `scripts/delivery_workflow.py:634~648`. quiet duty0.5는 실행 pacing이며 성공/승급 기준을 바꾸지 않는다.

## 3. seed/map 신선함과 학습 분포

- `training_gate.py:70 scenario_seed`: SHA256("LoadShift-Q:{split}:{master}:{episode}")의 앞 4 bytes를 little endian으로 읽고 %2^31. train/evaluation split 분리.
- `training_gate.py:74 evidence_seeds`: scope/frozen checkpoint SHA/master/count/trial index로 중복 없는 별도 평가 master seed를 만든다. `evaluate:790`의 각 미션이 이 seed와 episode0로 시작하며 `EpisodeEnv.open:421`에서 evaluation split의 실제 scenario seed를 계산한다. 기록에는 실제 scenario seed를 남긴다.
- rough stage는 geometry를 episode 중 유지하고 **batch의 모든 world가 종료된 후** 새 episode counter의 seed로 collision mesh 전체를 다시 만든다. 일부 world가 끝나면 terminal absorbing 상태로 기다리며 진행 중 미션을 자르지 않는다. `EpisodeEnv.absorb:551~583`. use_cache=False, curriculum=False, geometry SHA 저장.
- stage2 이상 학습의 80%는 요청한 stage, 20%는 이전 stage 중 하나를 균등 선택하는 batch 단위 복습이다(`make_cfg:143~154`). 평가에는 이 복습 draw가 없다.
- stage1은 평지 native world별 reset이다. plane geometry가 같아도 목적지 방향과 화물 XY를 새로 추출한다. 25%만 0m 낮추기 연습이고 75%는 2m이다. stage2 이상에서 flat으로 복습 draw한 배치에도 같은 비율이 적용된다. **정식 평가의 cfg.evaluation=True는 0m 연습을 비활성화한다.** `goals.py`, `delivery.py:431~453`.
- `terrain_lookup.py:surface_heights`는 실제 mesh에서 목표 XY 아래 최대 surface z를 조회하여 goal_ground를 설정한다. 부유 marker 높이를 성공 기준으로 쓰지 않는다. tolerance DEN_MIN=1e−10, BARY_MIN=−1e−5, BARY_SUM_MAX=1.00001이며 tile_size는 조회속도용이다. `delivery_workflow.py:595~603`.
- 구현 정의와 실제 fresh geometry 수행 증거는 구분한다. 상위 stage 장기 학습 처리량·안정성·가능성은 이 감사에서 실행하지 않았다.

## 4. 현재 unlock 및 static curriculum 최종 조건

`runs/delivery/curriculum-state.json` 현재 unlocked_level=0, requested_by=user: **stage1만 unlock**되어 있다.

현행 schedule은 매 stage-local 500n의 exact model_N.pt에 full-sweep **한 개**. `exam_schedule(level)`은 각 순회에 level0..현재를 한 번씩, 두 순회이므로 stageS의 총 분모는 2S다. stage1은2미션, stage9는18미션이다. 현재 stage가 sweep에 이미 포함되므로 별도 current-stage 두 미션은 생성하지 않는다.

승급 조건 파일과 수치:
1. `training_gate.py:322 verify_frozen_evidence`: READY/file hashes, freeze SHA, checkpoint SHA/count/level 일치.
2. `training_gate.py:559 numerical_gate`: 모든 trial success, no fall/cargo loss, measured docking/hold≥1s, clearance band, touchdown≤0.15, 파일 SHA/finite values.
3. `training_gate.py:580 combined_gate`: evaluation SHA와 visual-review의 exact pt/evaluation SHA 일치, reviewer/evidence 존재, verdict=pass.
4. `training_gate.py:613 promotion_gate`: 500의 양수배수 full-sweep(authorized historical manual exams exception), round/level 순서 exact, seed 서로 다름, 실제 recording.complete, 모든 stage의 on-time approach.
5. `delivery_workflow.py:1330 review_gate`: 위 gate+checkpoint embedded schema/count/level 대조. 실제 영상/전체 시계열 검토는 독립 reviewer의 책임이며 숫자만으로 완료시키지 않는다.
6. stage<9일 때만 promote. `delivery_workflow.py:1516~1536`은 certified sweep을 기록하고 현재 stage에서 한 단계만 pending handoff. resume --gui/Detach 한 번으로 소비하고 `curriculum_committed:514`가 unlock을 commit한다. 새 stage 카운터만0으로 리셋하며 가중치/optimizer/seed/episode/8kg/계보는 유지한다.
7. **stage9의18미션 모두 위 증거/동작/시간 통과 + 영상/전체 시계열 검토를 완료**하면 정적9단계 curriculum 완료 보고 후 현재 pipeline 유지. stage9 promote는 `delivery_workflow.py:1519`에서 거부한다. 자동 stop이나 stage10은 없다. 최종 `gate.json`과 evidence review가 완료 근거이며 unlocked_level=8이라는 상태만으로 완료를 주장하지 않는다.

최종 증거 위치: `runs/delivery/<session_id>/stage_9/model_<500n>/model_<N>.pt`, sibling `freeze.json`, `full-sweep/{READY.json,evaluation.json,visual-review.json,gate.json,trial-0..17/...}`. 현재 session_id=20261001-143859. 게시본은 `artifacts/training/<session_id>/stage_9/model_<N>/`.

**현재 gate는 family별 표본수를 강제하지 않는다.** stage9 sweep은 각 stage 랜덤 family2회이므로 모든 family를2번 통과하는 시험이 아니고 95%의 모집단 성능 인증도 아니다. 원래 Proposed 추정기/동적 재난/통계 최종 Test 완성과 구분한다.

## 5. 역사적 planned 문서와 production 차이

| 항목 | 과거/planned | 현행 production |
|---|---|---|
| stage 번호/의미 | CURRICULUM_DESIGN L0~L8: 자세유지/빈상자/2~8kg/3m~재난 | 내부level0..8=정적 지형 난이도, 모든 정식미션2m·8kg |
| 승급 표본 | 3×100, 성공률95%/family90%, 이전level20회 | stage1..현재 각2회, 모두 통과 |
| 승급 경계 | 10000/500 current-stage 분리 | 매500 full-sweep 한개 |
| 배 도착 | 실접촉 필수 문구 잔존 | belly-near-ground-v2, −0.5~10cm, 접촉 선택 |
| 실행 권한 | IMPLEMENTATION_STATUS의 과거 user-stop 활성 문구 | 현재 실제 state/control와 명시적 사용자 요청으로 판단 |
| 상위 범위 | 동적장애물/재난/감지/Proposed 추정기/연구비교 | static family만; 현재 manifest는 simulator base velocity 기반 B0 transfer |

권위 있는 운영 문서는 `AGENTS.md`와 `docs/BELLY_DOCKING_WORKFLOW.md`의 2026-10-02 정정이다. `PROJECT_BRIEF.md`는 원래 연구 목표를 보존한 기획 입력이며 현재 curriculum 통과를 연구 전체 완료로 승계시키지 않는다. CURRICULUM_DESIGN/IMPLEMENTATION_STATUS의 옛10000/stop/접촉 문구는 최신 권한·계약 근거로 사용하지 않는다.

## 6. 감사 소스 SHA256

| 파일 | SHA256 |
|---|---|
| scripts/delivery_workflow.py | a25dd369dc654273fb39409c0192724dfd3f1797208c37ed74dbe2aac32adda2 |
| src/loadshift_q/training_gate.py | b05068252d00b76504d28942c67c4b7d99315e9826191d2893723f81d44fd8c0 |
| src/loadshift_q/docking.py | a3b4b8e55ab8b4eaf3ca58b29c5b2eb5ec19b59cd46911762321f68af0564a5e |
| src/loadshift_q/mission_speed.py | 9e4a447289495813e0f6321748d991b9f8fa3a2fa1a2d2ab1f723b68d5d77ae5 |
| native hf_terrains.py | f15733686fd406731a519bd558e338e6a6628ddbd0d74e55f3a639b8398213aa |
| native mesh_terrains.py | 28e1b00be6b7db3a9c4a9e3f40500cade0ea565d3d4a3566348024e6075b5a77 |

부모 판단대로 연습 비율·보상은 변경하지 않고, 7000 READY 완료 후 6500 비교를 우선한다.
