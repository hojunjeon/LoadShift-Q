# GUI 학습과 배 접촉 도착 심사

## 사용자 계약 — 2026-09-30

사용자 단계 **1..9**는 내부 지형 level **0..8**에 대응한다. 평지인 단계 1부터 시작한다. 단계 2..9는 경사·블록·돌, 후반에는 계단·정적 rubble를 새 seed로 생성하고 높이·경사를 증가시킨다. 지형 severity는 .02/.05/.09/.14/.18/.22/.26/.30이다. 도착에는 1m 정적 평면 패치를 지형 위에 두어 안정적인 배 접촉이 가능하게 한다. 고난도 지각·동적 장애물·재난은 이 정적 단계와 별개이며 아직 잠금 상태다.

누적 **500, 1000, 1500… 완료 PPO 업데이트**마다 정확히 같은 이름의 `model_500.pt` 등을 저장한다. 물리 timestep·에피소드 횟수와 구분한다. 한 업데이트는 고정 프로필의 8192 환경 × 32개 제어 전이(262144개)를 사용한다. GUI에는 1개 환경을 표시하고 심사는 단일 환경으로 수행한다. 중간 정지는 `interrupt_123.pt`로 구분한다.

그 pt를 동결해 **1→2→…→현재→1→2→…→현재**를 순서대로 심사한다. 단계 5에서는 10개 미션이다. 매 미션마다 새 평가 seed, 해당 난이도의 랜덤 맵·화물 초기 위치를 쓰며, 두 순회 사이에 가중치를 학습하지 않는다. 평지는 평면이고 화물 상태가 달라진다. 평가 시드는 학습과 별도 namespace다.

**전 미션의 영상과 수치가 통과해야 한 단계 승급한다.** 기존 3-trial/3×100 계약은 이 사용자 결정으로 대체한다. 두 번은 빠른 운영 심사이며 통계적 일반화 인증이 아니다. 최종 성능 검증은 별도의 많은 시드 평가로 남긴다.

## 성공 동작과 측정

`approach → brake → lower → hold → done`

- 기본 전방 2m 노란 원으로 보행한다.
- 안쪽 15cm에서 수평 속도 <.05m/s, roll/pitch ≤10°, 발 3개 이상 지지로 .5초 정지해야 `lower`가 열린다.
- **PPO가 다리를 굽혀** 낮춘다. 관절·몸통 pose를 강제로 쓰는 도착 연출은 없다. 굽힘 보상은 기본 HFE/KFE 위치의 3.6배를 목표로 하며 성공은 각 다리 |HFE|≥.85rad, |KFE|≥1.7rad를 요구한다.
- 도착 보너스/실패 비용은 각 ±200의 이벤트 값이다. native RewardManager의 dt 곱셈을 보정해, 성공 대신 굽힘 보상을 계속 받는 방향을 줄인다. 실제 학습 효과는 경계 영상으로 검토한다.
- 반경 25cm 안에서 **배 충돌 패드의 실제 지면 접촉**을 요구한다. Newton shape sensor가 배 패드와 ground의 normal force와 힘 가중 평균 접촉점을 측정한다. 패드는 base 아래의 30×18×2cm 충돌 형상이며 별도 질량·구동기가 없다.
- 접촉 >1N, 접촉 직전 선속도 ≤.15m/s, 접촉 힘 ≤1800N, 전신 선속도 <.05m/s, 각속도 <.2rad/s, 자세 ≤10°를 **1초 연속 유지**한다. `src/loadshift_q/docking.py`의 값은 시뮬레이션 조정값이며 실물 안전성 검증이 아니다.
- 이동 중 몸통 접촉, 원 밖 접촉, 정지/굽힘 없이 배부터 부딪히기, 충격 초과, 화물 이탈, 24초 시간 초과는 실패다. 평가 전체 기울기 >45°도 실패다. 정상 배 접촉과 `unsafe_body_contact`를 구분한다.

`visual-review.json`에 모든 미션·시각별로 목적지 이동, 발 지지, 정지, 다리 굽힘, 접촉·유지, 화물 보존을 검토한 근거를 남긴다. 실제 연속 재생과 시간 전체의 프레임 표본 검사를 구분하고 시점이 부족하면 `uncertain`으로 둔다. 대표 성공 장면이나 평균 보상으로 승인하지 않는다.

## GUI 스킬과 실행

스킬: [.agents/skills/loadshift-gui-learning/SKILL.md](../.agents/skills/loadshift-gui-learning/SKILL.md).

```powershell
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Install
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Start
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode Heartbeat
powershell -ExecutionPolicy Bypass -File scripts/gui_learning.ps1 -Mode DryRun
```

컨트롤러는 **gpt-6.1-sol / high / service_tier=default**를 명시하고 데스크톱 bundled CLI를 우선 쓴다. 일반 PATH CLI가 요청 모델을 지원하지 않으면 다른 모델로 바꾸지 않고 오류를 보고한다. 스킬은 현재 대화의 모델을 바꾸지 못하며 하트비트 도구도 모델 필드를 받지 않아, 하트비트가 위 실행기로 실질 평가·교정 작업을 전달한다.

컨트롤러 잠금과 GPU 잠금을 별도로 잡는다. 긴 학습·평가는 `Start-Process -WindowStyle Hidden`으로 콘솔을 숨기고 Newton GUI를 표시한다. PID/run/evaluation 경로를 `runs/delivery/active-run.json`에 기록하고, 컨트롤러는 500 완료까지 기다리지 않는다.

```powershell
. .\scripts\env.ps1
python scripts/delivery_workflow.py train --gui --run runs/delivery/my-run --stage 1
python scripts/delivery_workflow.py stop --run runs/delivery/my-run
python scripts/delivery_workflow.py evaluate --gui --run runs/delivery/my-evaluation --checkpoint runs/delivery/my-run/model_500.pt
python scripts/delivery_workflow.py review --run runs/delivery/my-evaluation
python scripts/delivery_workflow.py promote --run runs/delivery/my-evaluation
python scripts/delivery_workflow.py resume --gui --run runs/delivery/my-evaluation
```

통과한 동일 pt만 `resume`을 허용하며 승급 후 새 단계에서 다음 절대 경계까지 학습한다. 예시의 단계 5에서 6으로 승급할 수 있다. 최종 구현 단계 9에서는 같은 단계의 다음 경계 학습은 가능하며 미구현 단계 10은 열리지 않는다.

## 실패 교정과 하트비트

보행이 정상이고 도착 동작만 미학습이면 `continue --gui --run <source-run> `로 **같은 난이도의 가중치·optimizer를 유지**해 보완한다. 보행이 퇴행하면 `correct --gui --run <source-run> --checkpoint <official-teacher-or-current-policy> `로 롤백한다. 500 이전 진단 pt와 실패·보류 리뷰도 교정·재개에 사용하며, 영상/수치는 진단 근거로 남긴다. 롤백에는 검토된 기본 보행/정상 정책을 우선 선택한다.

**2026-09-30 사용자 변경: 학습 중단 권한은 사용자에게만 있다.** 반복 낙상/이탈 8/10·목표 정체는 `correction_needed` 신호로 기록하며 학습 루프를 중단하지 않는다. 교정 횟수 제한은 없다. 승급에는 기존 두 순회 영상·수치 기준을 유지하고 실패하면 같은 단계에서 수정 후 재시작한다.

GUI save-stop, 사용자 stop 파일, Ctrl+C는 `user_stopped=true`로 보존하고 명시적 사용자 재개 전에는 다시 시작하지 않는다. 코드/물리 교체는 `repair --run <run>`으로 마지막 완료 업데이트를 저장해 `awaiting_correction`으로 넘기고 수정 후 재시작한다. 오류도 복구 요청이며 다음 하트비트가 처리한다. `continue`는 심사 실패 확정·500 배수·최대 2회 조건 없이 현재 저장 정책을 이어간다. `correct`는 원본의 실제 완료 수·시드·episode·질량·단계를 보존해 롤백한다. 사용자 중단을 명시적으로 재개할 때만 `--resume-user-stop`을 사용한다.

기존 30분 하트비트는 위 실행기로 영상·전체 시계열을 검토하고 도착 미학습·보행 퇴행·물리/관측 오류를 구분해 교정한다. 변화가 없으면 조용히 대기한다. 예약 설정과 첫 실제 예약 실행 성공은 구분한다. 코드·물리·asset 교정은 GPU 종료 후에만 한다.

## 범위와 과거 결과

- 로봇 52.1kg, 고정 상자 1kg, 독립 화물 기본 8kg. 전체 바닥+4벽 collider와 FREE 화물이며 pose는 에피소드 초기화 때만 쓴다.
- 공식 48입력 보행 가중치의 기존 열을 보존하고 도착 단계 입력 1열을 0으로 추가한다. 12관절 순서도 유지한다. 새 스키마 `delivery49-bellydock-v2`는 기존 운송 정책과 호환되지 않는다. 기존 무적재 보행 검토는 초기 보행 가중치의 근거로만 쓴다.
- 독립 GPU 환경과 각각의 배 접촉 상태를 사용한다. 평지는 native 부분 reset으로 화물을 다시 무작위 배치한다. 험지는 매 batch reset에 실제 collision mesh를 새 seed로 재생성하고, 미완료 환경은 실패가 아닌 명시적 timeout truncation으로 처리한다. 전체 batch 재구성 비용이 크며 고난도 처리량은 UNVERIFIED다. 현재 단계 80%, 이전 열린 단계 20%를 유지한다.
- simulator velocity를 사용하는 B0 기반이며 Proposed 센서 이력 추정기 완성을 뜻하지 않는다. 정적 rock/rubble는 붕괴·진흙·자갈 물리가 아니다.
- 이전 무적재 보행 3/3, 이전 첫 500 운송 0/3, 정지 제어 수정 후 2/3은 **배 접촉 성공 근거가 아니다**. 새 실행 근거는 devlog의 새 번호를 따른다.

## 2026-09-30 고정 설정과 GUI 수정

`configs/gui_learning.json`: 8192 environments, rollout32, epochs4, minibatches4, LR .0001 fixed, clip .1, entropy .001, CPU threads8, nconmax64/njmax256. 새 checkpoint와 manifest에 값·SHA-256을 저장한다. 하트비트는 이 설정을 바꾸지 않으며 다른 LR은 CLI에서 거부한다. 사용자 지시 없이 재튜닝하지 않는다.

새 scene의 visual shape 로딩을 명시해 재사용 GL 창에서 로봇이 사라지는 원인을 제거했다. 평지는 scene을 매번 만들지 않는다. optimizer minibatch마다 native render/event 처리를 하고, 이전 환경 UI callback을 제거하며 observation live plot은 비활성화했다. GUI 미리보기는 네이티브 framebuffer에서 얻는다.

기본 보행 정책으로 퇴행한 정책을 교정하고 초기 탐색 표준편차 .15로 적용한다. 공식 보행 action과의 차이를 approach/brake에서만 벌점으로 준다. 굽힘/배 높이 보상은 잠재값의 변화량으로 바꿔 같은 자세에서 계속 받지 못한다. 평지 학습의25%는 목표까지 .1m에서 시작해 정지·굽힘·배 접촉을 연습하고 나머지는2m 미션을 수행한다. 심사는 전부2m이며 성공 기준은 완화하지 않았다. 성공 여부는 다음500 경계 영상과 접촉 시계열로 판단한다.

시작 시 프로세스·첫 업데이트·GUI frame만 확인하고 반환한다. 이후500 경계 평가·수정·재시작·게시를 기존30분 하트비트가 수행한다.
