# 수치·영상·학습 조건 정렬

2026-10-05 사용자의 일치 지시에 따라 공통 계약을 `belly-near-ground-v3-foot-stop-3d`로 적용했다. 기존v2는 본체 위치와 총 지지 발 수만 확인해 문서의 원 안 발3개를 증명하지 못했다. 과거 성공 boolean·영상·정책은 원본 그대로 보존하며 새 계약 통과로 해석하지 않는다.

| 순서 | 공통 조건 | 수치·영상에서 대조할 자료 |
|---|---|---|
| 접근 | 코너 출발, 정식5~8m | 거리·seed·단계·원본 영상 |
| 지지정지 | 본체7.5cm 안, 반경25cm 원 안에서 실제 접지한 발3개 이상, 발3D속도<0.05m/s, 본체3D속도<0.05m/s·각속도<0.2rad/s·기울기≤10도, 전체 굽힘 전,0.5초 연속 | 발별 위치·목표 거리·foot_contacts·foot_speeds_mps·settled_feet_in_goal·qualified_stop_s |
| 굽힘·하강 | 지지정지 이후lower 진입, 기존HFE≥0.85/KFE≥1.7, 실제 배바닥 지면간격−0.005~0.10m | phase·관절 최소각·배바닥 위치/간격 |
| 유지 | 기존 본체/배바닥 원 안·총지지발≥3·본체 저속/저각속도·10도 이내·1초 유지·화물 보존·접촉 안전 | hold_s·선/각속도·기울기·접촉·cargo_lost |

원 안 발3개는 굽힘 **전** 지지정지 조건이다. 이후 모든 발을 계속25cm 원 안에 넣으라는 새 조건은 추가하지 않았다. 정지 자세를 만드는 부분 굽힘/발 재배치는 허용하되, 기존 전체 굽힘 기준을 이미 만족한 자세를 ‘정지 후 굽힘’으로 인증하지 않는다. 보조 개선 지표와 공통 성공 조건을 구분한다.

`docking.py`는 같은 실제 GPU 상태의 발 중심·발별 접지·3D속도로 상태 전환을 계산한다. 접지는 기존 normal-force norm>1N이다. `training_gate.py`는 boolean만 믿지 않고50Hz 시계열에서 첫lower 이전0.5초를 다시 계산한다. 자료 없음·원 밖·접지 없음·움직이는 발·하강 중 본체·이미 전체 굽힘은 통과하지 않는다. 라벨 영상은 같은 측정값의 원 안/접지/정지 발 수·발별 거리·접지 여부·검증된 시간을 표시한다. 원본 영상은 보존하고 카메라 범위를 넓혔다. 가림·영상/수치 불일치·미완료 재생은 그대로 보류한다.

학습에는0.3m 안·lower 이전에 세 발의 원 밖 거리 부족량과 조기 전체 굽힘 유인을 줄이는 정렬 항을 −4 가중치로 연결했다. 넓은 보행 자세로 끌어당기던 gait_anchor는 이 근거리 정지 구간에서 해제하고 멀리 걷는 구간에서 유지한다. 실패를 악화시켰던 접지 발 이동 비용은0 그대로다. 강제 관절 동작·IK 교사 라벨·새teacher loss는 적용하지 않았다.

실제USD 관절 프레임/한계에서0.35~0.55m 본체 높이의 원 안 네 발 기구학 후보를 찾았다. 실제8500 관절 관측·발 좌표와 FK를 대조한 최대 오차는3.3e−7m다. 처음 사용한 관측9:21 구간은 틀렸으며 실제관절12:24 구간으로 정정했다. 이 후보는 자기 충돌·토크·8kg 하중 동역학을 검증한 동작이나 학습 성공 증거가 아니다.

초안8789→8790 이후8826을 다시repair 저장해3D정지/순서를 보완했다. 정본은8827부터다. 두 재개 모두 최신actor·critic·Adam·seed·episode·과거 손실 계보를 보존했다. PPO12288/32/4/4/LR1e−4fixed/clip.1/entropy.001·actor49·8kg·5ms/20ms·지형·gap1·phase-bridge·전방위near·8567기울기 비용·7104굽힘 제한은 유지한다. 실시간 학습GUI는 띄우지 않는다.

137개 관련CPU검사와 실제8827PPO·정확로드·headless GPU를 확인했다. 새 동작 학습은 아직미검증이다.9000은정본174노출,9500은674노출이다. 첫새계약 기준선을 새증거에서 만들고, 과거v2의97/99% 성공률로 새 공간조건을 평가하거나 자동rollback하지 않는다. 물리적 실패·화물·접촉·기울기는 계속 반증한다. 영상 기준 정렬과 실제 전체 영상 확인 완료는 별개다. 브라우저 부재 같은 구체적 장애를 통과로 바꾸지 않는다.


## 최신 인간 정정: 독립 평가와 불일치 복핵

수치·영상은고정AND도자동OR도아니다. 한쪽만통과하면반대측정/기준/해석과통과평가의놓친실패를검토하고원결과를보존한근거기반adjudication으로최종판정한다. HUD가독립영상평가를대체하지않는다. 이지시는이전의모두pass조건/단순영상미확인veto해석을대체한다. 실제자료/정책/동결/SHA무결성은유지한다. 상세는[GATE_ADJUDICATION.md](../GATE_ADJUDICATION.md)를따른다.


Latest direct human definition2026-10-05: body/belly inside the destination circle; at least3 individually contacting stationary feet may be outside. Use belly-near-ground-v4-body-stop-3d and docs/CONTRACT_BODY_STOP_20261005.md. This supersedes the v3 individual-foot circle requirement. Keep body7.5cm/3D motion/angular/tilt/before-fold/0.5s and near-ground1s hold. Individual foot-circle counts are diagnostics, not a stop prerequisite or reward. Preserve old failures and use both independent assessments/adjudication.9307 preserved-policy application/9308 startup are verified; success effect awaits fresh500.
