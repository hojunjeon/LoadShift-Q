# 상자 운송과 500 경계 학습 (과거 계약·실행 근거 보존)

> **이 문서는 과거 계약과 실행 근거를 보존한다. 현재 성공·승급 규칙이 아니다.** 최신 계약은 [GUI 학습과 배 접촉 도착 심사](BELLY_DOCKING_WORKFLOW.md)와 `AGENTS.md`를 따른다. 아래 본문은 2026-09-30 구현 시점의 48입력·도착 정지·누적 500 경계 정지·3-trial/3×100 계약이며, 2026-10-01 사용자 계약(중단 없는 지속 파이프라인)으로 대체되었다. 본문의 주장과 수치는 당시 근거로 그대로 보존하며, 본문의 "현재"·"최신"·"새 경로"는 모두 작성 당시(2026-09-30) 기준이다. 이 문서의 어떤 결과도 배 접촉 도착의 학습 성공 근거가 아니다.

## 현재 계약과 달라진 점

| 항목 | 이 문서의 과거 계약 | 현재 계약 |
|---|---|---|
| 학습 진행 | 누적 500에서 저장·평가 후 **정지**, 통과해야 `resume`으로 다음 구간 | 중단 없는 하나의 GUI 파이프라인. 500·10000 경계에서 끝나거나 하트비트·승인을 기다리지 않음 |
| 카운터 | 누적 완료 업데이트(500·1000·1500) | **단계별(stage-local)** 완료 업데이트만 센다. 전체 누적 카운터 없음, 승급하면 새 단계 0. 과거 실행은 모두 단계 1이므로 그 누적 수는 단계 1의 단계별 카운터와 같다 |
| 500 경계 | 기본 3개 새 시나리오, 공동 gate 통과 시 다음 구간 | 정확한 동결 `model_<N>.pt`와 그 정책의 현재 단계 새 시드 전체 2m 미션 2개. 하트비트의 유지/교정에만 쓰고 승급에는 쓰지 않음 |
| 10000 경계 | 없음. 승급은 100개×3묶음 validation | 위에 더해 같은 pt로 단계 1..현재를 두 번씩 평가한 증거. 가장 최근 *완료된* 10000 증거만 유지/교정/승급에 쓰임 |
| 판정 주체 | 실행기의 gate와 자동 중단 | 파이프라인은 pass/fail 판정도 승급도 하지 않는다. 외부 30분 하트비트가 판정한다 |
| 교정·중단 | 같은 경계의 자동 복구 최대 2회, 반복 낙상·정체 시 자동 중단 | 교정 횟수 제한 없음. 반복 낙상·정체는 `correction_needed` 신호로만 기록하고 중단하지 않음. 중단 권한은 사용자에게만 있고 2026-10-01 현재 사용자 stop이 활성이다 |
| 성공 정의 | 목표 원 안 속도 <0.05m/s 연속 1초(도착 정지), 48입력 | 원 안 발 3개 이상 지지 정지 → 다리 굽힘 → 원 안 실제 배 패드 접촉 → 화물 보존 1초 안정 유지, 49입력 |
| 환경·지형 | 단일 환경, terrain difficulty 0..4 | 고정 프로필 8192 환경(GUI 1개 표시, 증거 평가는 단일 환경), 정적 지형 9단계(level 0..8) |
| 증거 형식 | `evaluation.json`의 영상·시계열·checkpoint 해시와 `visual-review.json` | `model_<N>/freeze.json`, `current-stage/`·`full-sweep/` 폴더(각각 `evaluation.json`·`visual-review.json` 포함)와 마지막 쓰기 `READY.json`(파일 해시 manifest)이 있어야 완료 |
| CLI | `resume`: 통과한 경계에서 다음 500까지. `correct --learning-rate`로 학습률 조정 | `resume`: 승급 뒤 다음 단계 시작. `continue`·`repair` 추가. `correct`는 `--checkpoint` 필요. 학습률은 `configs/gui_learning.json`에 고정 |
| 승급 경로 | 500 gate 통과 뒤 `resume`으로 다음 500까지 | 통과한 10000 `full-sweep`(`<run>/model_<N>/full-sweep`)에 `review`·`promote` 후 파이프라인이 `awaiting_stage_change`로 핸드오프하면 `resume --gui --run <resume_run>`(Detach)으로 새 단계를 0부터 시작. 핸드오프는 한 번만 소비된다. `train --checkpoint`는 공식 교사 정책만 받는다 |
| 마지막 단계 | 없음 | 단계 9의 통과한 10000 증거는 교육과정 완료 보고와 유지다. `promote`도 stop도 하지 않는다 |

현재 명령, 증거 레이아웃, 하트비트 판정 범위는 [BELLY_DOCKING_WORKFLOW.md](BELLY_DOCKING_WORKFLOW.md)를 따른다.

---

아래는 과거 계약의 기록이다. 2026-09-30 사용자 요청을 구현한 당시의 실행 경로이며, 기존 rail 진단 환경과 체크포인트는 보존한다.

## 실행 (과거 계약의 명령, 현재와 의미가 다름)

아래 주석의 "누적 500에서 저장·평가 후 정지", "통과한 model_500에서 정확히 누적 1000까지", `--learning-rate` 조정은 과거 계약의 의미다. 현재 CLI 의미는 위 표를 따른다.

```powershell
. .\scripts\env.ps1

# 검증된 공식 보행 모델에서 상자 적재 운송 학습. 누적 500에서 저장·평가 후 정지
python scripts/checkpoint_workflow.py train --gui
# 같은 새 경로를 직접 실행하고 run 경로를 지정
python scripts/delivery_workflow.py train --gui --run runs/delivery/my-run

# 현재 업데이트를 마친 뒤 중간 checkpoint 저장·정지
python scripts/delivery_workflow.py stop --run runs/delivery/my-run

# visual-review.json의 실제 영상 검토 근거와 수치를 함께 검사
python scripts/delivery_workflow.py review --run runs/delivery/my-run
# 통과한 model_500에서 정확히 누적 1000까지. 실패·pending이면 거부
python scripts/delivery_workflow.py resume --gui --run runs/delivery/my-run

# 실패한 run의 누적 카운터를 유지하며, 승인된 정책으로 롤백·학습률 조정
python scripts/delivery_workflow.py correct --run runs/delivery/my-run --checkpoint assets/pretrained/anymal-c-flat-official.pt --learning-rate 0.0001

# 과거 rail 진단 환경은 명시적으로 선택
python scripts/checkpoint_workflow.py train --legacy --gui --iterations 50
```

GUI에는 목표까지 거리, 명령/실제 속도 화살표 범례, 화물·벽 설명, 누적 업데이트를 표시한다. `overview / follow / cargo / free` 버튼으로 시점을 바꾼다. `free`에서는 카메라를 덮어쓰지 않는다. native 학습 pause와 **Save and stop after current PPO update** 버튼을 사용할 수 있다. Space는 렌더링 일시정지이므로 학습 정지와 구분한다. 영상에는 같은 범례와 자세·화물 좌표를 시각에 맞춰 표시한다.

(과거 계약, 현재는 8192 환경 고정 프로필) 새 경로는 **단일 환경**이다. 매 에피소드의 실제 scene/model을 재생성해 새로운 충돌 geometry를 보장하고, PPO 가중치·optimizer와 이전 종료 전이를 보존한다. 다중 환경의 개별 scene 재생성은 아직 구현하지 않았다. 기본 8환경이었던 이전 GUI와 다르며 처리량을 위한 변경으로 새 맵 계약을 생략하지 않는다.

## 물리와 시작 정책 (과거 계약: 도착 정지 정의, 48입력)

- 로봇에 1kg 상자를 fixed joint로 연결한다. 바닥과 4면의 별도 충돌 프리미티브가 공동을 유지한다. 화물은 독립 `RigidObject`의 6 자유도 강체이며 레일이나 구동기가 없다. 기본 8kg, 12cm 큐브다.
- Newton OpenGL은 RGB 형상 렌더링을 사용한다. 투명 충돌벽과 청록색 테두리로 내부를 볼 수 있게 표현한다. 굴절·반사를 갖춘 유리 렌더링은 아니다. 물리 벽은 테두리와 별도로 전체 면적에 존재한다.
- cargo pose는 **에피소드 초기화 때만** 지정한다. 진행 중에는 중력·접촉·로봇 가감속에 의해 움직인다. X/Y 초기 위치도 새 seed로 바뀐다.
- 노란 원은 목표 구역이다. 기본 목표는 출발점에서 전방 2m, 반경 0.25m 안에서 속도 0.05m/s 미만을 **연속 1초** 유지해야 도착이다. 제어는 0.15m 안쪽에서 정지 명령을 내어 경계 흔들림에 여유를 두고, 조향은 수평 yaw만 사용한다. 험지 목표 마커의 높이는 실제 mesh에서 구한다. 몸체 지면 접촉·화물 이탈·시간 초과를 별도로 기록한다. 평가에서는 종료 순간의 로봇을 자동 리셋하지 않아 실패 자세를 영상에 보존한다.
- 공식 [ANYmal C flat RSL-RL 정책](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.0/Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-Anymal-C-v0/checkpoint.pt)의 48입력·12행동을 사용한다. PhysX의 HAA/HFE/KFE 순서와 Newton의 관절 열거 순서를 맞췄다. 구버전 저장 키만 변환하며 가중치를 임의로 자르거나 채우지 않는다. 시작 optimizer와 프로젝트 업데이트 카운터는 새로 생성한다.
- 현재는 **기본 보행을 이식한 B0 운송 기반**이다. 48입력 중 simulator base linear velocity가 포함된다. 센서 이력 추정기와 Proposed 조건부 actor를 완성한 결과가 아니며 관측을 바꿀 때 새 스키마·이식 검증이 필요하다.
- 시작 정책의 무적재 영상+수치 gate가 없거나 실패하면 적재 학습을 시작하지 않는다. `baseline-reference.json`이 정확한 검증 run을 가리킨다.

## 저장·평가·개입 (과거 계약: 누적 500 정지, 3-trial gate, 최대 2회 복구)

```text
검증된 기본 보행 → 누적 500 완료 → model_500.pt 동결
  → 새 평가 시나리오의 영상 + 완전한 시계열
  → Codex 영상 검토와 수치 공동 gate
      통과: model_500에서 1000까지
      실패/불확실/근거 누락: 정지 → 원인 분석 → 승인된 정책으로 복구 → 재평가
```

파일 이름·저장 `iter`·`infos.completed_updates`가 같은 **완료 업데이트 수**를 사용한다. 중간 정지는 `interrupt_123.pt`처럼 구분한다. optimizer를 보존해 다음 업데이트부터 진행하며 매 resume마다 새로 500을 더하지 않는다. `--smoke-updates`는 짧은 개발 검사이며 500 완료로 보고하지 않는다.

각 경계에는 기본 3개의 새 시나리오를 실행하고 모든 성공·실패 영상을 저장한다. 이 작은 gate는 다음 **학습 구간**의 회귀 검사다. 난이도 승급 인증은 아니다. 영상·checkpoint·시계열 해시와 평가 문서 해시를 묶고, 영상 누락·수치 실패·변경된 증거·pending/fail/uncertain 리뷰는 통과하지 않는다. 영상 검토는 `visual-review.json`에 reviewer, verdict, trial·시각별 evidence를 남긴 뒤 `review`로 계산한다. 프레임 표본 검사와 실제 연속 재생을 구분해 기록한다.

직접 stop 요청, Ctrl+C, NaN/런타임 오류에는 마지막 정상 업데이트 상태를 보존하는 중간 저장 경로가 있다. 최근 10개 에피소드 중 반복 낙상/이탈 8건 또는 10개 모두 목표 진행 미달이면 자동 중단한다. 임의 checkpoint로 gate를 우회하는 재개를 허용하지 않는다. `correct`는 실제 통과 근거가 있는 원본 보행/이전 정책으로만 롤백한다.

기존 30분 하트비트는 영상·시계열 검토, 공동 gate, 통과 후 다음 500 경계, 실패 원인 분석과 제한된 롤백·학습률 수정까지 맡도록 갱신했다. 같은 경계의 자동 복구는 최대 2회다. 실행 중 physics/asset/code 변경이나 통과 기준 완화는 하지 않는다. **예약 설정 갱신과 실제 예약 실행 성공은 별개**다.

## 난이도와 새 맵 (과거 계약: terrain difficulty 0..4, 100개×3묶음 승급)

현재 실행기의 terrain difficulty는 0(평지), 1(낮은 험지), 2(중간), 3(계단 포함), 4(정적 돌·잔해 혼합)다. 기존 연구 설계의 L0–L8 과제 단계와 번호가 동일하지 않다. 지형 난이도 0도 운송 미션이며 기립 단계의 L0를 통과했다고 보고하지 않는다.

경사·블록·돌·계단을 seed로 생성한다. 같은 난이도라도 family·형상 파라미터·배치·cargo 초기 상태가 매 에피소드 바뀐다. 평지는 새 평면 모양이 필요하지 않다. train/evaluation seed는 서로 다른 해시 namespace를 사용하고 동일 ID는 재현한다. 학습은 현재 난이도 80%, 이미 열린 이전 난이도 20%로 샘플링한다.

난이도는 기본 0만 열린다. `evaluate --validation`은 새 100개×3묶음을 생성한다. `promote`는 영상+수치 gate, 각 묶음 ≥100개·family별 ≥20개, 이전 난이도의 동일 checkpoint 유지 평가가 있어야 한 단계만 연다. 현재 구현은 모든 trial 성공을 요구해 초기 95% 제안보다 엄격하다. 이전 난이도 자료는 evaluation의 `retention` 배열에 실제 `report`·`review`를 넣고 해시를 다시 묶어 검토한다. 자동으로 통과 기록을 만들어 주지 않는다.

고난도 지각·동적 장애물·재난(L7/L8 목표 포함)은 아직 구현되지 않아 **잠금 상태**다. 정적 rock/rubble는 단단한 형상 proxy이며 실제 붕괴·자갈·진흙 물리를 의미하지 않는다.

## 실행 근거: 2026-09-30 (과거 계약, 배 접촉 성공 근거 아님)

아래 결과는 과거 도착 정지 계약에서 얻은 것이다. 수치와 경로는 당시 기록 그대로 보존하며, 배 접촉 도착의 성공이나 현재 파이프라인의 증거로 읽지 않는다. 본문의 "누적" 완료 수는 당시 단계 1뿐이었으므로 단계 1의 단계별 카운터와 같다. 다만 당시 기록의 "500회·12,000 transition"처럼 업데이트 크기가 현재 고정 프로필의 한 업데이트(8192 환경 × 32 전이 = 262144 전이)와 같다고 보지 않는다.

- 공식 정책의 첫 이식은 목적지 이동에 실패했다. 관절 순서 정정 후 무적재 2m 미션 **3/3 도착·정지**, 최대 tilt 약 2.56°를 확인했다. `runs/delivery/baseline-order-fixed/`의 영상·전체 시계열·48개 시간 표본 프레임을 검토하고 기본 정책 gate를 통과시켰다.
- 상자/자유 화물 GUI 학습 2업데이트와 `interrupt_2.pt` 저장을 확인했다. 평지 적재 평가 **2/3 도착·정지**, 이탈/낙상 0건, 나머지 1건은 시간 내 정착 미완료로 실패했다. 화물 XYZ 상대 위치의 변화도 실제 GPU 시계열에 기록됐다. `runs/delivery/box-evaluation/`.
- 실제 첫 500 경계는 **500회·12,000 transition 완료**, `model_500.pt`의 iter/완료 카운터 500을 확인했다. frozen 평가 3회 모두 몸체 접촉으로 실패하여 gate=false로 정지했다. `runs/delivery/first-500/`의 실패 영상도 보존한다.
- gate 통과 원본 정책으로 롤백·학습률 조정, 카운터 **500→502**의 짧은 복구 확인을 수행했다. 현재 보상은 빠른 전진보다 도착 정착과 실패 비용을 강화했다. GUI 씬 교체 시 native GL 창/컨텍스트 누적 문제를 한 viewer 재사용으로 수정했고 3개 씬 교체에서 재발하지 않았다. 수정 보상으로 다음 500구간의 장시간 성공을 확인한 결과는 아니다.
- 최신 `runs/delivery/goal-control-check/` 적재 평가에서는 **2/3 도착·정지**, 1회는 몸체 접촉으로 실패했다. gate는 통과하지 않는다. `stop-check`는 실제 1회 업데이트 후 안전 중간 저장·정지를 확인했다. 첫 500의 실패 checkpoint로 `resume`하면 exit 2로 거부되는 것도 확인했다.
- `reset-geometry-check-v2`에서 실제 GPU의 짧은 3개 에피소드 재시작과 서로 다른 충돌 geometry 해시, 이전 종료 시간 0.08s 보존을 확인했다. 실제 험지 주파 성능 검증은 아니다.
- CPU 경계·해시/영상 gate·seed 분리·정체 규칙 검사를 포함해 22개 검사 통과. 고난도 주행·3×100 승급·첫 예약 자동 교정 실행은 아직 검증하지 않았다.
