# 6500 완료 증거 읽기 전용 감사

6500은 당시 `current-stage` 완료 평가다. 당시 `sweep_interval=10000`이며 승급용 `full-sweep`이 아니다. 두 미션 모두 2m 이동과 실제 다리 접기·낮은 안정 자세를 수행했지만 지지 정지 완료가 8초보다 늦었다. 유지/원인 분석 근거이며 새 계약의 승급 통과 자료로 사용할 수 없다.

원본: `C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/runs/delivery/20261001-143859/stage_1/model_6500/`

게시본: `C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/training/20261001-143859/stage_1/model_6500/`

## 무결성 및 계보

- READY 명세의 59개 원본 파일과 publication 명세의 70개 게시 파일 모두 크기·SHA 일치. READY aggregate, evaluation canonical hash, freeze, pt, 프로필, 동결 학습 window도 검증했다.
- frozen pt SHA: `9f3fe1c3b91cd66295f49f3bb2ea3fe057b3d9007bd8cc7ddb2efcef8319e946`.
- READY SHA: `0db25ba3eece961e4c990562292651d145a5db6cb7c741718f0b328d3f4a4c7d`.
- evaluation canonical SHA: `de16a50bdc73b61d93a0894525821724c489397e008eba26ddbe122c90e35dec`. JSON 파일 바이트 SHA는 별개다.
- torch/CUDA 없이 zip/pickletools로 체크포인트를 읽었다. 저장된 iter와 infos.completed_updates는 6500, next_episode는 1509429다. rollback actual6451/restored4129/lost2322. `6500−2322=4178`은 보존 정책의 유효 업데이트 추정이며 별도 저장된 iter가 아니다.
- 원본 READY/freezing/evaluation을 변경하지 않았다. 실행 프로세스·GPU·학습·제어·Git 설정도 변경하지 않았다. 7000 평가 자료는 읽지 않았다.

## 전체 시계열 결과

각 1200행, 0.02초 간격, 24초 전체 자료를 분석했다. 이번 감사에서 새 영상 연속 재생을 하지 않았으며 기존 visual-review 역시 25개 영상 프레임 표본 검토로 명시돼 있다. 통과를 재인증하지 않는다.

| 지표 | trial 0 / seed1289149408 | trial 1 / seed1856274138 |
|---|---:|---:|
| supported-stop 완료 | 13.26초 | 16.40초 |
| BRAKE 최초 진입 | 12.78초 | 15.92초 |
| .25m 최초 진입 | 9.90초 | 13.98초 |
| 8초 시점 목표 거리 | .865m | 2.098m |
| 지지 정지 전 이동 경로 | 3.053m | 3.879m |
| 최종 belly clearance | 6.1625cm | 6.1194cm |
| 최종 안정 hold | 8.94초 | 6.10초 |
| 낙상/화물 손실 | 없음/없음 | 없음/없음 |

trial0의 첫 4초는 약 .977m를 이동해도 목표 거리 감소가 .010m에 그쳤다. trial1은 첫 4초 목표 거리 2.000→2.389m로 오히려 멀어졌고, 8초에도 출발보다 멀었다. 단순 정지 대기가 아니라 이동하면서 목표 방향을 충분히 잡지 못한 구간이다. 시계열에 yaw와 명령 벡터가 없어 정확한 yaw 오차 원인은 확정할 수 없다.

마지막 .25→.075m 진입에도 2.88/1.94초가 추가됐다. 반면 BRAKE 진입부터 LOWER까지 .48초 기록 차이(첫 조건부 표본부터 누적 .5초)로 정지 유지 자체는 즉시 충족했다. 1차 병목은 목표 방향 정렬/이동 경로, 2차는 근접 접근 감속이다. crouch 능력을 지우거나 정지·성공 반경/시간 기준을 느슨하게 할 근거는 없다.

## 동결 학습 종료 표본과 최신 보상 구분

6451..6500 동결 학습 window SHA `07281ef3f8ec4b10bcf65a68ccc50d239a4680845cc1e3d3345b70a44bdc99c8`, 종료 표본 11852개다.

| 미션 거리 | 종료 표본 | 성공 | unsafe body contact | docking verified | on-time stop |
|---|---:|---:|---:|---:|---:|
| 0m 연습 | 4357 | 4222 | 12 | 4235 | 4234 |
| 2m 전체 | 7495 | 494 | 6 | 2031 | 494 |

종료 표본은 생존 세계와 고정 PPO transition 분포를 대표하지 않는다. 현재 stage1의 .25는 `_reset_idx`에서 새 에피소드별 0m 추첨 확률이다. 모든 8192세계는 PPO rollout32/control.02s로 수집되므로 짧은 7-update window는 4.48시뮬레이션초다. 24초 생존 full mission은 그 window에서 종료 표본이 될 수 없다. 빠른 연습 종료 비중으로 학습 transition 비중이나 전체 실패율을 단정하면 안 된다.

현재 코드는 거리 progress weight10(phase<2), approach 비용8/s, turn_error−4, gait_anchor2, docking_progress8, supported_stop5, flat_orientation−20, arrival/failure±200이며 frozen PPO 프로필은 동일하다. 6500 이후 적용 기록은 비용4→8/s와 progress.2→10이다. 6500 실패로 최신 보상 효과를 입증할 수 없다.

정확히 frozen SHA와 일치하는 역사 `mission_speed.py`는 Git96c994a에 있다. 후방 목표에서 angle>.6 순수 회전 명령, 최소 접근 명령 .20m/s, STOP_COMMAND_RADIUS.05m은 이미 6500 당시에도 존재했다. 최신 파일의 이 항목들과 의미상 차이는 approach 비용4→8/s다. 같은 명령을 다시 적용하는 것은 새 실험 가설이 아니다.

## 부모 결정을 위한 최소 가설과 위험

1. 완료된 다음 평가에서도 초반 목표로부터 멀어짐이 반복되면 순수 회전 중 실제 yaw 추종과 XY drift, teacher anchor와 명령 전달/관측을 함께 확인할 가설이 가장 좁다. 수치로 원인을 분리하지 않은 추가 보상 강화는 보행/낮추기 회귀 위험이 있다.
2. 마지막 .25m 이후 시간을 따로 비교하면 근접 접근 명령과 실제 속도의 불일치를 판별할 수 있다. 최저 명령 .20m/s와 stop radius.05m은 이미 적용되어 있어 재적용으로 원인 제거를 주장할 수 없다.
3. practice 세계 비율 조정은 실제 rollout/phase 점유 통계가 있어야 판단할 수 있다. 짧은 종료 표본만 보고 비율을 바꾸면 검증된 낮추기 학습을 잃거나 원인을 가릴 수 있다.

다음 7000 READY 원본의 해시·코드/설정·전시계열·영상 검증은 이 Codex 세션이 수행하고 부모에게 증거를 보고한다. 부모가 변경·승급 방향을 결정하면 이 세션이 지시에 따라 적용한다. 이번 감사의 권고는 stage1 유지이며 변경이나 승급을 적용하지 않았다.

상세 계산: `audit6500-summary.json`. 재현용 순수 읽기 스크립트: `audit6500.py`.
