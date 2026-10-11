# Frozen7000 heading diagnostics: completed evidence

모든 사례의 READY filelist aggregate와 각 파일의 크기·SHA를 검증한 뒤 분석했다. 미완료 trace는 읽지 않았다. 초기 방향을 바꾼 사례는 동일한 물리 초기 상태의 단일 seed 비교다. 모집단 성능이나 원인에 대한 통계적 결론은 내리지 않는다.

**원본 formal 7000 평가의 동적 궤적은 재현되지 않았다.** original-0/1의 seed·goal·시간축 일치가 궤적 일치를 보장하지 않는다. 아래 진단은 새 실행에서 직접 관찰한 결과이며, 원본 평가와의 차이를 코드 변경의 효과로 해석할 수 없다.

| case | first 8s rows | initial error deg | 8s distance m | turn-only s | translation s | 8s error deg | supported stop s |
|---|---:|---:|---:|---:|---:|---:|---:|
| heading-plus90 | 400 | 90.000 | 0.450525 | 1.86 | 6.14 | -20.715 | none |
| heading-minus90 | 400 | -90.000 | 0.102633 | 1.78 | 6.22 | -47.007 | none |
| heading-180 | 400 | -180.000 | 1.729100 | 8.00 | 0.00 | -57.361 | none |
| aligned-0 | 400 | 0.000 | 0.059397 | 0.00 | 7.98 | -83.788 | 7.98 |
| original-0 | 400 | 157.829 | 0.319871 | 3.76 | 4.24 | -22.403 | none |
| original-1 | 400 | 126.767 | 1.154082 | 3.08 | 4.92 | -6.545 | 13.42 |

| original case vs formal | paired rows | max position error m | max distance error m | max roll error deg | phase mismatches | trajectory reproduced |
|---|---:|---:|---:|---:|---:|---|
| original-0 | 1200 | 0.383729 | 0.336841 | 7.087544 | 664 | False |
| original-1 | 1200 | 0.539158 | 0.533378 | 10.225272 | 138 | False |

원본 비교 JSON에는 1e-6 / 1e-3 / 1e-2를 처음 넘는 position·distance·roll·pitch·cargo 시각, 최초 10행 값, 모든 공통 필드 1200행 오차를 기록했다. 원본에는 quaternion/yaw가 없어 해당 수치 parity는 검증할 수 없다. 수치 비교 허용오차는 분석 표시용이며 승인된 목표·평가 기준을 바꾸지 않는다.

| long case | final roll / pitch deg | belly cm | hold s | tilt-only blocked s | final settled cargo Y m | left/right normal Z N | LH_HAA target/actual rad |
|---|---:|---:|---:|---:|---:|---:|---:|
| aligned-0 | 11.373 / -4.920 | 5.362 | 0.00 | 14.72 | -0.100005 | 213.37/208.40 | -1.0087/-0.7209 |
| original-1 | 11.202 / -4.662 | 6.070 | 0.00 | 9.28 | -0.100006 | 214.88/208.46 | -0.9998/-0.7210 |

각 case JSON에는 predecessor-state 정렬, actor 입력49·raw 명령9:12·Identity exact 검사, 독립 49채널 재구성, yaw·각속도 응답, 0.6rad gate 전환, 0.075m 진입→supported stop 간격, lower 좌우 접촉·관절·cargo·action clipping·cached reward 기여가 포함된다.
좌우 하중은 실제 접촉 normal의 world Z 합이다. 정적 payload 분배를 직접 측정한 값은 아니다. 선언 USD hard limit 밖 target과 실제 joint가 경계 부근에 머무는 관측은 구속 가능성의 강한 근거이나 solver saturation flag를 측정하지는 않았다.
lower-blind 조건 발생0은 이번 완료 표본의 관측이다. 일반적인 명령 결함이 없다는 증명은 아니다. READY SHA를 사례마다 보존하며 진단은 승급 평가를 대체하지 않는다.

진단 EpisodeEnv와 기존 evaluate에는 teacher가 할당되지 않아 weight2인 gait_anchor 캐시는 0이다. production Trainer는 teacher_actions를 공급하므로 진단 cached reward를 학습 total reward의 실측으로 해석하면 안 된다. teacher anchor와 회전의 충돌은 source 기반 가설이며 학습 cache 검증이 별도로 필요하다.

미완료 사례: 없음
