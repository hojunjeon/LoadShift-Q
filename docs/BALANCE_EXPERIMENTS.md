# 단계별 지형과 적재 균형 실험

사용자 결정: 평지와 험지를 단계별로 구성하고, 물건을 적재한 상태에서 중심을 유지하는 실험을 진행한다. 험지는 실험마다 새로 무작위 생성한다.

이 실행기는 **Newton/MJWarp의 실제 GPU 물리**에서 정지 균형의 기준 실험을 수행한다. 다리 12개의 기본 관절 자세를 PD 제어로 유지한다. 보행·운송 정책이나 적재 상태 추정기를 학습한 결과가 아니다.

## 단계

| 순서 | 단계 이름 | 지형 | 적재 상황 | 실험 목적 |
|---|---|---|---|---|
| 1 | `flat-empty` | 평면 | 고정 tray만 존재 | 기본 자세 유지 확인 |
| 2 | `flat-fixed` | 평면 | 질량과 앞뒤 위치를 샘플링한 고정 화물 | 정적 하중·CoM 이동 영향 |
| 3 | `flat-sliding` | 평면 | X축 수동 레일의 이동 화물 | 이동 하중과 반력에 대한 자세 유지 |
| 4 | `rough-mild-fixed` | 새 랜덤 지형, 원시 높이 표본 ±1.5cm | 고정 화물 | 가벼운 요철과 정적 하중의 결합 |
| 5 | `rough-mild-sliding` | 새 랜덤 지형, 원시 높이 표본 ±1.5cm | 이동 화물 | 가벼운 요철과 동적 CoM 변화 |
| 6 | `rough-hard-fixed` | 새 랜덤 지형, 원시 높이 표본 ±3cm | 고정 화물 | 큰 요철과 정적 하중 |
| 7 | `rough-hard-sliding` | 새 랜덤 지형, 원시 높이 표본 ±3cm | 이동 화물 | 큰 요철과 동적 하중의 결합 |

험지는 Isaac Lab의 `HfRandomUniformTerrainCfg`와 `TerrainGeneratorCfg`를 사용한다. 6×6m, 최종 격자 간격 10cm, 원시 높이 표본 간격 40cm, 높이 양자화 1mm다. 스플라인 보간 때문에 최종 높이가 원시 표본 범위를 조금 넘을 수 있으므로 실제 충돌 지형의 좌표를 저장한다. 현재 단계는 랜덤 요철이며, 별도의 경사·계단 실험은 구현 범위에 포함하지 않는다.

## 실험마다 새 맵을 생성하는 규칙

- 실행할 때 `--seed`를 생략하면 새 master seed를 생성한다.
- `split`, master seed, 단계, trial 번호에서 서로 다른 terrain seed와 payload seed를 산출한다.
- 모든 험지 trial에서 지형 캐시를 끄고 새 환경을 생성한다. 하나의 고정 atlas에서 시작 위치만 바꾸는 방식이 아니다.
- `terrain.npz`에는 시뮬레이터에 생성된 실제 충돌 mesh의 정점·면을 저장한다. SHA256을 대조해 같은 실험 묶음에서 험지 geometry가 중복되면 실행을 실패시킨다.
- `--seed`를 지정하면 같은 시나리오를 재생성할 수 있다. 소프트웨어·자산 버전도 같아야 한다. 다른 제어기를 공정하게 비교할 때는 동일한 시나리오를 재사용한다.
- `--split train`과 `--split test`는 seed 산출 경로를 분리한다. 이것만으로 학습·평가 지형×하중 조합 분리까지 구현되었다고 주장하지 않는다.
- 에피소드 도중 지면은 바꾸지 않는다. 지도 전체를 움직이거나 재생성하면 물리 외란이 추가되므로 **trial 경계에서** 새 맵을 만든다.

## 적재물과 제어 조건

질량비는 이동 화물을 제외한 로봇+고정 tray 질량 대비 0.05–0.30에서, 초기 X축 위치는 ±0.12m에서 샘플링한다. tray 질량은 원본 로봇 질량의 3%다. 고정 화물은 fixed joint로, 이동 화물은 ±0.15m 한계의 prismatic joint로 연결한다. 모델의 질량·CoM 값을 시간마다 덮어쓰거나 물체를 순간이동시키지 않는다.

이동 화물에는 수동 마찰·감쇠·끝단 완충력이 작용한다. 2초 시점부터 0.4초 동안 ±1.5m/s²에 해당하는 `mass × acceleration` 레일 방향 힘을 추가해 진단 외란을 준다. 이는 검증용 외력이며 정책이 구동하는 화물 액추에이터가 아니다. 그 전에 유지 실패가 발생하면 `pulse_reached=false`로 기록한다.

물리 dt=5ms, 다리 목표 갱신=20ms다. host actuator 경로를 사용하여 레일 힘을 매 물리 step 계산한다. GPU physics를 CPU physics로 대체하지 않는다. Newton의 전체 decimation CUDA graph에 레일 힘을 한 번만 넣으면 힘 갱신이 50Hz가 되므로, native GPU rail actuator 통합 전까지 host 경로를 사용한다.

기본 PD 계수는 `kp=80 Nm/rad`, `kd=5 Nm·s/rad`다. `--kp`, `--kd`로 조정할 수 있으며 비교 묶음에서는 동일하게 유지한다. 모터의 토크·속도 한계는 공식 simple actuator 설정을 사용한다. 이 계수는 시뮬레이션 기준값이며 실물 제어·안전 기준이 아니다.

## 기록과 판정

| 기록 | 의미 |
|---|---|
| roll/pitch RMS | 시작 후 1초의 정착 구간을 제외한 몸체 기울기 |
| 전체 CoM의 XYZ | 각 강체의 실제 질량·CoM 좌표를 합산한 시스템 CoM |
| support margin | 수직 지지력 5N 초과인 발들의 위치로 만든 볼록 지지 다각형의 경계선에 대한 CoM 수평 투영점의 최소 부호 거리 |
| rail position/excursion | 움직이는 화물의 실제 레일 위치와 관측 구간의 이동 폭 |
| leg torque RMS | 다리 구동기에 적용된 토크의 RMS |
| 종료 시각·사유 | 지정 시간 완료 또는 유지 실패 |

support margin은 **준정적 수평 투영 진단**이다. 발 링크 위치를 사용하는 근사이며 실제 접촉 패치·지형 법선·동적 운동량까지 포함한 안정성 보증이 아니다. 접촉 발이 3개 미만이면 margin은 `null`이다.

현재 유지 실패(`fall`)의 조작적 기준은 **몸체 roll/pitch 절댓값 45° 초과 또는 지형 origin 대비 base 높이 0.25m 미만**이다. 영상으로 낙상을 판정한 결과와 구분한다. 낮은 자세로 내려앉은 경우도 이 기준에서는 실패다. 같은 trial의 자동 리셋은 꺼서 종료 직전 상태가 지워지지 않게 한다.

NaN/Inf나 레일 위치의 15.5cm 초과는 수치·제약 오류로 실행을 중단한다. 정상적인 유지 실패를 코드 오류로 숨기지 않고 결과에 포함한다. 실패한 실험을 0도 RMS로 집계하지 않는다. 전체 지정 시간 완료는 **정지 균형 기준의 관측 결과**이며 운송 성공률이 아니다.

## 실행

저장소 루트에서 전용 환경을 활성화한다.

```powershell
. .\scripts\env.ps1
python scripts/balance_experiment.py --trials 3 --duration 10
```

위 명령은 7단계×3회, trial당 최대 10초를 순차 실행한다. 실행마다 새 master seed와 험지 맵을 생성한다. GPU에서 여러 trial을 동시에 실행하지 않는다.

```powershell
# 단계 지정
python scripts/balance_experiment.py --stages flat-fixed flat-sliding --trials 3 --duration 10

# seed 재생, 새 출력 폴더 필요
python scripts/balance_experiment.py --seed 861593646 --trials 3 --duration 10 --output runs/experiments/balance/replay

# PD 계수 변경은 별도 실험으로 기록
python scripts/balance_experiment.py --kp 100 --kd 6 --trials 3 --duration 10
```

출력은 `runs/experiments/balance/<실행>/`에 저장한다.

```text
manifest.json           전체 단계·seed·제어 조건·실행 상태
results.json            모든 trial 결과
REPORT.md               단계별 시간 완료·실패·RMS 요약
terrain-gallery.png     실제 생성된 험지들의 높이 그림
<stage>-<trial>/
  scenario.json         지형·하중·장비·제어 파라미터와 지형 해시
  robot.usda            실제 로드한 로봇·적재 장치 합성 자산
  terrain.npz           실제 험지 충돌 mesh
  timeseries.csv        물리 상태 시계열
  result.json           유지 결과와 진단 지표
  runtime.log           실제 GPU 실행 로그
```

처음 실행에서는 자산 다운로드·CUDA kernel 준비 시간이 추가된다. 단위 테스트는 `python -m pytest -q`로 수행한다. CPU 테스트 통과를 GPU 균형 유지로 바꾸어 해석하지 않는다.

## 후속 학습 실험

이 실행기는 기본 자세 PD의 기준 측정이다. 후속 작업은 정지 균형 정책 → 평지 이동 → 랜덤 험지 이동 순서로 정책을 확보하고, 동일 시나리오에서 B1-D·B1-H·Oracle·제안 정책을 비교하는 것이다. 추정기·actor 연결과 이력 버퍼의 완성은 아직 별도 작업이다. 이번 파일 변경과 측정 결과로 적재 적응 보행의 완성을 주장하지 않는다.

## 2026년 9월 30일 실제 실행 결과

실행: `python scripts/balance_experiment.py --trials 3 --duration 10 --output runs/experiments/balance/standing-baseline-20260930`. master seed는 `861593646`, RTX 4070 Laptop GPU, Newton/MJWarp, kp=80, kd=5였다. 단계마다 3개 trial을 수행했다.

| 단계 | 10초 기준 완료 | 기준 미달 | 평균 roll RMS ° | 평균 pitch RMS ° |
|---|---:|---:|---:|---:|
| 평지·빈 tray | 3/3 | 0 | 0.012 | 0.540 |
| 평지·고정 화물 | 3/3 | 0 | 0.012 | 1.376 |
| 평지·이동 화물 | 3/3 | 0 | 0.011 | 2.095 |
| 작은 요철·고정 화물 | 3/3 | 0 | 2.453 | 1.909 |
| 작은 요철·이동 화물 | 3/3 | 0 | 0.417 | 0.707 |
| 큰 요철·고정 화물 | 2/3 | 1 | 4.559 | 1.909 |
| 큰 요철·이동 화물 | 2/3 | 1 | 2.913 | 2.392 |

**observed:** 21개 trial 중 19개가 10초 유지 기준을 완료했다. `rough-hard-fixed-000`은 8.56초, `rough-hard-sliding-001`은 8.90초에 기준 미달로 종료됐다. 모든 이동 화물 trial은 2초 외력 구간까지 도달했고 실제 레일 이동 폭은 약 0.138–0.212m였다. 지형·하중이 trial마다 다르므로 위 집계로 고정 화물과 이동 화물의 인과적 성능 차이를 판단하지 않는다. 3회만의 결과를 일반화된 성공률로 제시하지 않는다.

**observed:** 험지 충돌 geometry 12개 모두 SHA256이 달랐다. `rough-mild-fixed-000`과 `001`의 terrain seed로 CPU에서 같은 native generator를 다시 실행했을 때, 실제 GPU 실험에 사용한 충돌 mesh의 해시와 각각 정확히 일치했다. 이는 지형 생성의 재현성 검사이며 시뮬레이션 궤적의 bitwise 재현성 검사는 아니다.

원시 결과: [manifest](../runs/experiments/balance/standing-baseline-20260930/manifest.json), [trial 결과](../runs/experiments/balance/standing-baseline-20260930/results.json), [실행 보고서](../runs/experiments/balance/standing-baseline-20260930/REPORT.md). 원시 데이터는 `runs/`에 있어 Git 추적에서 제외된다. 실험 조건·요약은 이 문서에 남겼다.

![실제 생성한 랜덤 험지 12개](../runs/experiments/balance/standing-baseline-20260930/terrain-gallery.png)
