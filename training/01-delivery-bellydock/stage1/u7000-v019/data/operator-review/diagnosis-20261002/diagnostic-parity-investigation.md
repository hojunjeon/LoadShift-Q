# Frozen7000 원본 평가와 새 진단의 재현성

original-0/1은 formal 7000의 동적 궤적을 재현하지 못했다. 각 1200행의 시간·goal은 완전히 같지만 position 최대 성분 차이는 0.383729 / 0.539158 m, distance 최대 차이는 0.336841 / 0.533378 m다. 새 original-0은 24초 동안 supported stop을 기록하지 않았고, 새 original-1은 13.42초에 정지했다. 이 차이를 telemetry·reward·방향 변경의 효과로 해석해서는 안 된다.

모든 분석은 case READY aggregate, 각 파일 size/SHA, 원본 평가 59개 파일, checkpoint SHA 검증 후 수행했다. 세부 수치는 [diagnostic-parity-investigation.json](diagnostic-parity-investigation.json), 두 원본 사례의 최초 10행과 모든 공통 필드 1200행 비교는 [heading summary](heading-diagnostic-analysis/summary.json)에 있다. 승인된 평가 기준은 변경하지 않았다.

| original-0 최초 오차 초과 시각 | 1e-6 | 1e-3 | 1e-2 |
|---|---:|---:|---:|
| position m | 0.24 s | 0.80 s | 1.36 s |
| distance m | 0.44 s | 0.82 s | 1.44 s |
| roll deg | 0.12 s | 0.48 s | 0.52 s |
| pitch deg | 0.14 s | 0.50 s | 0.74 s |
| cargo relative m | 0.22 s | 0.80 s | 1.44 s |

original-0의 처음 5행(0.02~0.10초) position·distance·roll·pitch·cargo 값은 정확히 같다. 최초 position 차이는 0.12초의 3.72529e-9 m다. original-0과 같은 새 baseline 프로세스의 +90 사례도 처음 75 step의 command [0,0,1.2]가 같지만 0.12초부터 미세한 자세 차이가 발생한다. 따라서 이후 1.52초에 달라지는 goal command만으로 최초 차이를 설명할 수 없다. GPU 접촉 수치·초기 cache·계측 동기화·실행 순서 영향은 원인이 검증되지 않은 후보다.

현재 source에서 승인된 telemetry 치환만 메모리에서 역적용했다. 복원한 전체 delivery.py 바이트 SHA는 frozen 7000의 bf95614f32c9c5d5023ddcaae0e3f7ea6f5af20e19c3208005e577e51a331f88와 정확히 일치한다. 현재 진단 baseline SHA는 0eecaddfa14fa299f64593195892b32b2a02d982b8cead745a6691362645bf5b다. DeliveryCfg와 보상·명령·측정 등 33개 보호 AST는 같다. 변경된 메서드는 DeliveryEnv.__init__, _reset_idx, step, snapshots, snapshot이며 새 _navigation은 계측용이다. 보호 AST 일치는 물리적 부작용이 없다는 실측 증명은 아니다.

actor는 deterministic output을 반환하는 비순환 MLP이고 observation normalizer는 실제 Identity다. 이는 정책의 LSTM hidden state와 stochastic action sampling 설명을 배제한다. **SEA actuator에는 별도 LSTM state가 존재한다.** 이번 heading 실험은 해당 hidden/cell을 해시로 남기지 않았으므로 액추에이터 초기 state의 bitwise 동일성을 주장할 수 없다. 새 lower pair는 물리·actuator·goal/phase 각각의 SHA를 저장해 이 부분을 보강한다.

preview_frame에는 물리 step 호출이 없다. 원본 camera는 lower 이전에 7초마다 overview/follow/cargo를 바꾸고, 진단은 lower 이전 overview를 유지한다. 최초 차이는 0.12초로 7초 camera 전환보다 빠르다. 후반 camera 전환은 최초 차이의 시점 설명이 될 수 없지만 render 및 추가 조회의 동기화 효과는 이 비교에서 분리되지 않았다. snapshot의 COM 조회는 오래된 FK cache를 갱신할 수 있다는 별도 정적 감사 근거가 있다. 이 경로가 이번 차이를 만들었다는 증거는 없다.

원본에는 quaternion/yaw가 없어 해당 원본 수치 비교는 불가능하다. 동일 seed·초기 물리 SHA·행 수를 deterministic replay의 증거로 사용하지 않는다. 기존 formal 7000 목표 판정과 이번 진단 관측을 각각 보존하고, 변화의 원인 또는 학습 효과를 주장하기 전에 동일 runner·계측·render 경로의 새 baseline 반복이 필요하다.
