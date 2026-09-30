# LoadShift-Q 설계 선택과 근거

확인일: 2026-09-30, Asia/Seoul. 코드 대조 기준: `main`의 `b5343533f702f544afc0694f9c77391d21efa834`.

ChatGPT **LoadShift-Q** 프로젝트의 세 대화와 보존된 설계 원문을 확인하여, 무엇을 선택했고 왜 선택했는지 정리했다. 현재 선택은 **Isaac Lab 3.0 EA kit-less + Newton/MJWarp + ANYmal C + RSL-RL PPO + 센서 이력 기반 적재 추정기**다. 기존 보행 환경을 활용하면서 로컬 장비에서 실행 가능한 규모를 측정하는 것이 선택의 핵심이다.

사용자가 정한 요구, ChatGPT의 설계 판단, Codex가 현재 파일에서 확인한 구현은 서로 구분한다. 지원 문서가 존재한다는 사실은 커스텀 적재물 시뮬레이션이나 학습의 성공을 뜻하지 않는다.

## 1. 원자료와 적용 순서

| 근거 | 자료 | 이번 확인 범위와 용도 |
|---|---|---|
| C1 | [피지컬AI 사이드프로젝트 주제 추천](https://chatgpt.com/g/g-p-6abb19ce73c881918a574d3006f67485/c/6abaed6d-47a8-83ee-9474-6caf24efe1aa) | 네이티브 대화 읽기로 사용자의 적재 운송 요구와 초기 연구·MVP 제안을 확인 |
| C2 | [상세설계서 작성](https://chatgpt.com/g/g-p-6abb19ce73c881918a574d3006f67485/c/6abc1f36-0c54-83ee-ace9-de62b9ef2cbc) | 네이티브 대화 읽기와 [앞부분](chatgpt/part-1.md)·[이어쓰기](chatgpt/part-2.md)로 초기 설계의 위치를 확인 |
| C3 | [LoadShift Q 상세설계](https://chatgpt.com/g/g-p-6abb19ce73c881918a574d3006f67485/c/6abc263b-2754-83e8-b02e-91fef6536fbb) | 네이티브 대화 읽기와 인증된 브라우저로 초기 상세설계, 장비 가정 정정, 시뮬레이터 재선정, 사용자의 1순위 구현 지시를 확인 |
| L1 | [프로젝트 기획 원문](../PROJECT_BRIEF.md) | 사용자 요구와 미확정 제안의 구분. 입력 revision은 `147b6d05-9805-4ab5-8fe8-f0cd76856eda` |
| L2 | [초기 Pro 상세설계](DETAILED_DESIGN.md), [원문](chatgpt/pro-original.md), [전달·보존 기록](chatgpt/provenance.json) | 물리 모델·상태 정의·정보 경계·비교 실험의 상세 근거. **최종 기술 스택을 나타내는 문서는 아님** |
| L3 | [현재 설계](DESIGN.md), [README](../README.md), [구현 상태](IMPLEMENTATION_STATUS.md) | 클론된 저장소가 채택한 기술 스택과 아직 필요한 실행 검증 |

적용 순서는 **후속 사용자 결정 → 그 결정에 따른 최신 설계 → 이전 문서 중 유지된 연구·물리 원칙**이다. 초기 원문은 변경하지 않고 이 문서에서 현재 적용 여부를 표시한다. C2와 C3 초기 답변 일부는 네이티브 읽기에서 잘림 표시가 있어 보존된 원문 및 브라우저에서 표시된 본문을 함께 사용했다.

## 2. 요구와 변경 이력

사용자가 선택한 문제는 로봇 등에 실은 무거운 짐이 이동하는 동안 무게중심 변화에 대응하여 험지를 걷는 것이다. 특정 로봇·프레임워크·추정기 구조는 최초 요구 자체에 포함된 확정 사실이 아니었다. [C1, L1]

| 단계 | 당시 선택 또는 제안 | 이후 판단과 현재 적용 |
|---|---|---|
| 주제 선정 | Unitree/ANYmal, 1축 이동 적재물, 기존 보행 정책에 residual 보정 제안 | 1축 물리 모델 유지. 로봇은 ANYmal C로 좁혔고 residual 대신 직접 조건부 정책을 채택 |
| 첫 상세설계 | Go2 우선, Isaac Lab/Isaac Sim 기반 | 초기 후보. 현재 로봇 선택은 ANYmal C |
| 초기 Pro 설계 | Isaac Lab 2.3.2 + Isaac Sim 5.1 + PhysX, Python 3.11 | 버전 고정과 디버깅 변수 축소가 이유였으나, 후속 로컬 실행 조건과 기술 재선정으로 대체됨 |
| 후속 환경 답변 | Isaac Lab 3.0 EA + Isaac Sim 6.1 + PhysX, L40S 서버 가정 | 사용자가 L40S의 출처를 지적했고 ChatGPT가 별도 문맥을 잘못 연결했다고 정정. 현재 실행 자원으로 적용하지 않음 |
| 중간 변경 | 8GB VRAM을 이유로 standalone MuJoCo + SB3로 변경 | 사용자가 선택 기준을 재검토하도록 요청. VRAM만으로 프레임워크 전체를 교체한 판단이 철회됨 |
| 최종 재선정 | Isaac Lab kit-less + Newton/MJWarp + RSL-RL PPO | 요구 기능, 재사용 범위, 로컬 실행 제약, EA 안정성 위험을 함께 비교한 1순위. 사용자가 이 구성으로 다시 구현하도록 지시 |

Core Ultra 9 185H / RAM 64GB / VRAM 8GB는 C3와 현재 README에 기록된 **설계 기준 장비 프로파일**이다. 이번 문서 작성에서 장비를 실측하지 않았으며 GPU 모델·CUDA·실제 처리량은 확정하지 않았다. 원격 GPU 서버는 현재 운용 범위에 포함하지 않는다. 과거 서버 접근 검사는 이 로컬 학습 설계의 실행 근거가 아니다.

## 3. 시뮬레이터 선정 근거

선정 기준은 ANYmal C 험지 보행, 실제 이동 강체와 프리즘 관절, 필요한 센서, PPO, 무작위화·커리큘럼·실험 관리의 재사용, 로컬 실행 가능성이다. 아래 비교는 **ChatGPT의 정성적 설계 판단**이며 측정된 성능 순위가 아니다. 대화의 별점은 벤치마크 수치로 옮기지 않았다. [C3]

| 후보 | 활용 가능한 부분 | 추가 비용 또는 제약 | 현재 판단 |
|---|---|---|---|
| Full Isaac Lab + Isaac Sim/PhysX | 기존 보행·학습 환경과 풍부한 시뮬레이션 기능 | 전체 Isaac Sim 실행 경로의 메모리 요구와 로컬 8GB 조건이 맞지 않음 | 현재 로컬 학습의 필수 경로에서 제외 |
| Isaac Lab kit-less + Newton/MJWarp | Isaac Lab의 보행 task·manager·RL 연결을 활용하고 Isaac Sim 설치 의존성을 줄임 | Newton 지원 범위·커스텀 USD·API 호환성·로컬 처리량을 실제로 검증해야 함 | 1순위, 실행 관문 통과가 조건 |
| standalone MuJoCo | 가벼운 강체·관절 시뮬레이션 후보 | 현재 프로젝트에서 terrain·관측·보상·종료·학습 연결·비교 실험 구성을 새로 연결하는 작업이 증가할 수 있음 | 1순위 실패 시 재검토할 대안 |

공식 문서는 kit-less에서 Isaac Sim 없이 Newton과 RSL-RL을 사용할 수 있음을 명시한다. 이는 필요한 보행 연구 기능을 유지하면서 설치 범위를 줄일 수 있다는 선택을 뒷받침한다. **8GB에서 LoadShift-Q 학습이 충분히 빠르다는 보장은 아니다.** [Kit-less Installation](https://isaac-sim.github.io/IsaacLab/v3.0.0-beta/source/setup/installation/kitless_installation.html)

공식 설치 안내의 Isaac Sim 관련 일반 요구에는 VRAM 16GB 이상이 기재되어 있다. kit-less 실행 가능성은 별도로 확인해야 한다. 메모리 수치 하나를 모든 Isaac Lab 실행 경로의 불가능 판정으로 확대하지 않는다. [Local Installation](https://isaac-sim.github.io/IsaacLab/v3.0.0-beta2/source/setup/installation/index.html)

Newton 지원 목록에는 ANYmal C rough locomotion과 articulation·IMU·contact sensor 등이 포함된다. 그러나 추가 적재물 자산까지 자동으로 검증된 것은 아니다. 해당 문서는 Newton이 beta이고 task에 `newton_mjwarp` preset이 있어야 한다고 명시한다. [Supported Features](https://isaac-sim.github.io/IsaacLab/v3.0.0-beta2/source/overview/core-concepts/physical-backends/newton/supported-features.html)

실행 계층은 `LoadShift-Q → Isaac Lab/RSL-RL → Newton → MJWarp → GPU`다. standalone MuJoCo와 Newton 내부의 MJWarp 솔버 사용은 서로 다른 구성이다. 프레임워크 전환은 실패 원인을 확인한 뒤 별도 결정하며 실행 중 자동 전환하지 않는다. [C3, scripts/preflight.py, scripts/train.py]

## 4. 설계 결정별 근거

| 결정 | 선택 이유 | 대안과 적용 한계 | 근거 |
|---|---|---|---|
| 동적 CoM 이동을 연구 변수로 설정 | 같은 화물 질량에서도 위치 변화가 하중 분배와 보행에 영향을 주는 문제를 분리 | 단순 정적 하중 견디기만으로 동적 적응을 입증할 수 없음 | C1, L1, L2 §1 |
| ANYmal C rough task 활용 | 공식 보행 환경과 학습 설정을 출발점으로 삼아 적재 적응에 집중 | 실물 로봇 선정은 별도. ANYmal 선택이 다른 로봇보다 성능이 좋다는 결과는 없음 | C3, L2 §2, L3 §2 |
| X축 수동 레일 1개 | 화물 운동·반력을 포함하면서 상태 차원과 디버깅 범위를 제한 | XY 이동, 진자, 자유 충돌, 액체, 계단은 후속 확장 | C1, L2 §1.4·3, L3 §1·3 |
| 화물을 독립 강체로 모델링 | 질량·관성·마찰·완충 반력이 로봇 운동에 결합되어야 함 | base CoM 속성 덮어쓰기나 매 프레임 위치 순간이동은 주 실험의 대체 모델로 부적절 | L2 §1.2·3.2·3.4 |
| 레일은 정책이 구동하지 않음 | 제어해야 할 것은 화물 이동에 대한 보행 대응 | 화물 액추에이터를 추가하면 능동 하중 제어라는 다른 실험 변수가 생김 | L2 §3.2, L3 §3·4 |
| `[rho, dx, d_dx]` 명시적 추정 | 질량비, 화물 이동에 의한 CoM 변화량·변화율로 추정과 제어의 병목을 해석 | 질량·위치는 모든 운동 구간에서 유일하게 식별되지 않을 수 있음 | L2 §5.1·5.3, physics.py |
| 센서 이력 사용 | 한 순간의 기울기만으로 지형 영향과 화물 운동을 구분하기 어려움 | 1초는 초기 설계값. 길이 변경 실험과 실제 시간 수용 범위 확인 필요 | C1, L2 §4.5·5.2·7.5 |
| 인과적 추정기 | 미래 센서값을 쓰는 오프라인 추정 성능을 실시간 적응으로 오인하지 않도록 함 | 리셋·유효성·센서 지연·정답 시각 정합성까지 확인해야 함 | L2 §4.5·9.3 |
| 실제 센서에 대응하는 actor 입력 | 제안 정책이 시뮬레이터의 정답 상태에 의존하는 것을 방지 | true rail 상태·질량·root linear velocity·height scan은 actor에서 제외. 지형 정보는 별도 확장 | L2 §4.1·4.2·7.6, env_cfg.py |
| 추정기는 지도학습, 보행은 PPO | 상태 추정 오차와 추정값 활용 능력을 따로 진단할 수 있음 | PPO gradient가 상태 정의를 임의 latent로 바꾸지 않게 관리. 현재 학습 연결은 미완성 | C3, L2 §5.4·5.6, L3 §5 |
| 직접 조건부 actor | 기존 보행 구조를 활용하면서 적재 정보의 기여부터 비교 | residual은 기본 정책 한계와 보정 범위라는 변수를 추가하므로 후속 비교 후보 | L2 §2.1, C3 |
| 다리 관절 목표 12개 출력 | 공식 보행 제어 구조를 활용하고 화물 관절과 다리 구동을 분리 | 전체 관절 정규식으로 화물 관절을 관측·행동에 섞지 않아야 함 | L2 §4.6·9.2, config.py, env_cfg.py |
| 물리 200Hz, 제어 50Hz | 센서 이력·정책 추론·다리 제어의 기준 주기를 일치시킴 | 5ms 물리는 초기값. 2.5ms와의 수렴 비교 필요. 실물 안전값으로 그대로 적용하지 않음 | L2 §2.3·3.7, config.py |
| B1-D와 B1-H를 핵심 비교군으로 유지 | 동적 외란에 노출된 강건 정책, 같은 이력을 쓰는 latent 정책과 비교해야 명시적 추정의 기여를 분리 | 정적 DR 또는 일반 보행 대비 개선만으로 핵심 가설을 입증하지 않음 | L2 §7.1·7.2, L3 §7 |
| Oracle 비교군 | 정답 적재 정보를 줄 때와 추정값을 줄 때의 차이로 병목을 진단 | 학습된 Oracle이 항상 최고 성능이라는 수학적 상한은 아님 | L2 §5.5·7.1 |
| 지형×화물 조합 분리 | 관측한 요소의 새로운 조합에서도 적응하는지 평가 | 프레임 분할이나 seed 변경만으로 조합 일반화를 입증하지 않음 | L2 §7.3, C3, L3 §7 |
| 운송과 화물 안정성을 함께 평가 | 멈춰 서서 흔들림만 줄이는 정책을 운송 성공으로 판정하지 않도록 함 | 생존 시간만 평가하지 않고 속도·진행·실패 원인·화물 상대 운동도 보고 | L2 §1.1·8, L3 §8 |
| 로컬 단일 run, seed 순차 실행 | 제한된 VRAM에서 실험 간 자원 경쟁을 줄이고 비용을 측정 | 서버·분산 PPO·여러 seed 병렬 실행은 현재 선택에서 제외 | C3, README 로컬 전략 |

`physics.py`, `config.py`, `env_cfg.py`의 파일 경로는 각각 [물리식](../src/loadshift_q/physics.py), [설정](../src/loadshift_q/config.py), [환경 설정](../src/loadshift_q/isaac/env_cfg.py)이다.

## 5. 물리 상태와 정보 흐름

`m0`는 이동 적재물을 제외한 로봇·고정 tray/rail의 질량, `mp`는 이동 적재물 질량, `s`는 레일 중앙에서의 X축 변위다. 설계의 상태 정의는 다음과 같다. [L2 §3.1·5.1]

```text
rho = mp / m0
dx = mp / (m0 + mp) * s
d_dx = mp / (m0 + mp) * rail_velocity
```

`dx`는 같은 다리 자세에서 화물을 중앙에 둔 경우와 비교한 **화물 이동에 의한 전체 CoM 변화량**이다. 전체 CoM의 절대 위치나 다리 운동을 포함한 전체 CoM 속도를 뜻하지 않는다. 현재 `payload_state()`의 `robot_mass` 인자가 설계의 `m0`와 같은 범위를 포함하도록 자산 질량 산출을 확인해야 한다.

```mermaid
flowchart LR
    S[IMU와 다리 센서] --> H[현재까지의 센서 이력]
    H --> E[적재 상태 추정기]
    E --> P[PPO actor]
    S --> P
    C[속도 명령과 이전 행동] --> H
    C --> P
    P --> A[다리 관절 목표 12개]
    A --> W[로봇과 수동 이동 화물]
    W --> S
    W -. 지도학습 정답과 평가 전용 .-> T[분리된 실제 화물 상태]
    T -. 추정기 학습 때만 .-> E
```

제안 정책의 추론에는 점선 정답 경로를 사용하지 않는다. Oracle 실험만 추정값 대신 실제 적재 상태를 제공한다. 물리 계산에 화물 질량을 사용한다는 사실 자체는 actor 입력 누출과 다르다. [L2 §2.2·7.6]

## 6. 비교 실험과 단계별 검증 근거

| 비교군 | 입력 차이 | 답하려는 질문 |
|---|---|---|
| B0 | 적재 적응 없음 | 적재 적응 없이 기본 보행은 어느 정도 가능한가 |
| B1-D | 동적 화물을 경험하지만 적재 상태·이력 적응 없음 | 무작위화 기반 강건 정책만으로 충분한가 |
| B1-H | 제안 방식과 같은 센서 이력, 지도 적재 정답 없이 학습한 latent | 명시적 추정의 효과인가, 이력과 모델 용량의 효과인가 |
| B2 Oracle | 실제 `[rho, dx, d_dx]` | 정확한 적재 정보에 잠재적 이점이 있는가 |
| Proposed | 센서 이력에서 추정한 상태 | 추정값을 실제 보행에 활용하는가 |

초기 Pro 설계의 B1-S는 정적 mass/CoM DR을 분리하는 추가 진단군이다. 현재 저장소의 variant 목록에는 없으므로 구현된 비교군으로 표시하지 않는다. B1-H와 Proposed의 encoder 용량·센서·환경 전이 예산을 맞추고, 추정기 지도학습 비용은 별도 보고한다. [L2 §7, config.py]

실행 관문은 다음 순서로 둔다. 모두 **planned**이며 이번 문서 작성에서 통과시킨 실행 결과가 아니다.

1. **기본 실행:** Isaac Lab 버전·commit, GPU·CUDA·OS, Newton preset을 확인하고 기본 ANYmal C rough를 1개 환경에서 실행한다.
2. **확장 측정:** 8→16→32개 환경에서 peak VRAM과 종단간 전이/초를 측정한다. 안정적일 때 64/128개를 검토한다. C3의 재선정 답변은 30분 이상 NaN 없는 운용 확인도 제안했다.
3. **화물 물리:** 강체·관절 구성, 질량·관성, 정적 CoM, 중력·가감속 반력, 레일 제약·완충·수동성, timestep 수렴을 확인한다.
4. **기본 보행과 Oracle pilot:** B0, B1-D, Oracle을 비교하여 적재 정보 자체에 이점이 있는 조건인지 진단한다.
5. **추정기:** 이력 생성·부분 리셋·시각 정합·지도 데이터 split·실효 시간 수용 범위를 검증하고, 정책과 분리하여 오차를 측정한다.
6. **조건부 정책:** 고정된 추정기를 actor에 연결하여 smoke training 후 B1-H/Proposed를 같은 조건으로 비교한다.
7. **고정 평가:** 미관측 조합 manifest와 모델 선택 규칙을 동결하고 여러 seed를 순차 실행한다. 성공·낙상·정체·수치 오류를 구분한다.

주 지표는 운송 성공·실패율이고, 속도 RMSE, roll/pitch RMS, 미끄러짐, 토크·에너지/CoT, 화물 운동, 상태 추정 MAE, 외란 후 회복 시간을 함께 본다. 추정값 교체·제거·섞기와 이력 길이 변경은 정책이 추정값을 실제로 사용하는지 확인하는 ablation이다. [L2 §7.5·8]

초기 원문의 5%p 개선, 5mm 추정 오차 같은 숫자는 당시 **제안 목표**다. 현재 성공 기준으로 자동 승계하지 않는다. 현재 설계는 pilot 분포를 확인한 뒤 평가 전에 기준을 고정하도록 한다. 실제 성공률·학습 시간·실물 운송 성능은 아직 이 문서의 근거에 없다. [L2 §8.11, L3 §8]

## 7. 현재 코드와 설계가 다른 지점

아래는 Codex의 **static** 소스 대조다. 실행 실패를 재현한 결과나 이번 요청에서 수행한 코드 수정이 아니다.

| 항목 | 설계 또는 대화의 설명 | 현재 파일에서 확인한 범위 | 남은 확인 |
|---|---|---|---|
| 이력 누적 | 센서 50샘플, 약 1초 | `environment.py`는 50×49 버퍼 생성·리셋·조회만 포함. 센서 append 경로는 확인되지 않음 | 실제 관측으로 매 제어 step 갱신·유효성·부분 리셋 구현 |
| 추정기 시간 범위 | 초기 Pro 설계는 dilation 1/2/4/8의 4층 CNN으로 50샘플을 덮음 | 현재 `estimator.py`는 kernel 5, dilation 1의 CNN 2층 뒤 마지막 특징 선택. 시간 수용 범위는 `1+4+4=9`샘플 | 50샘플 입력과 약 1초 정보 활용을 같은 의미로 주장하지 말 것. 50Hz 기준 샘플 창 약 0.18초, 첫·마지막 시각 간격 0.16초 |
| 추정값과 actor 연결 | 추정값 3개를 PPO actor에 연결 | `conditioning()`은 존재하지만 현재 학습 진입점·환경·runner에서 호출이 확인되지 않음 | 데이터 수집·지도학습·고정 추정기 checkpoint 로드·actor 입력 연결 |
| B1-H | 같은 크기의 이력 encoder를 PPO로 학습 | variant 이름은 있으나 `conditioning()`은 Oracle/Proposed 외에 0을 반환. runner의 이력 encoder 설정도 확인되지 않음 | B1-H를 이름만 존재하는 비교군과 구분 |
| critic의 특권 정보 | 초기 Pro 설계는 actor와 critic 입력을 분리 | 현재 runner는 actor/critic 모두 `policy` 관측 그룹 사용 | 최신 학습 계약에서 특권 critic을 사용할지 확정하고 비교군에 동일 적용 |
| 레일 힘의 주기 | 상세설계는 매 물리 step 레일 저항·완충 갱신 | 현재 `step()`은 `super().step()` 전에 힘을 1회 설정 | 4회 decimation 안에서 실제 force 갱신·유지 의미 확인 |
| 학습·평가 완성도 | C3 구현 보고는 조건부 actor·학습·평가 진입점과 CPU 시험 50건을 주장 | 현재 클론은 `train.py`와 core 테스트를 포함하지만 평가 진입점은 없음. 대화의 산출물 commit은 `7ff5628...`, 현재 클론은 `b534353...` | 대화의 검사 건수·완료 범위를 다른 commit에 적용하지 말 것 |
| 설치 계약 | Isaac Lab 버전·backend 고정 필요 | `pyproject.toml`은 Python ≥3.12, torch ≥2.10 등이며 Isaac Lab 정확한 commit은 고정하지 않음 | 재현 가능한 환경·의존성 manifest, 현재 CLI/preset 호환성 확인 |

대조 파일: [추정기](../src/loadshift_q/estimator.py), [환경](../src/loadshift_q/isaac/environment.py), [runner](../src/loadshift_q/isaac/rsl_rl_cfg.py), [학습 진입점](../scripts/train.py), [테스트](../tests/test_core.py), [의존성](../pyproject.toml).

## 8. 출처 확인과 미확인 범위

| 출처 | 확인 상태 | 뒷받침하는 내용 |
|---|---|---|
| [Kit-less Installation](https://isaac-sim.github.io/IsaacLab/v3.0.0-beta/source/setup/installation/kitless_installation.html) | 2026-09-30 라이브 조회, HTTP 200 | Isaac Sim 없는 Newton 설치 경로와 RSL-RL 지원 |
| [Newton Supported Features](https://isaac-sim.github.io/IsaacLab/v3.0.0-beta2/source/overview/core-concepts/physical-backends/newton/supported-features.html) | 2026-09-30 라이브 조회, HTTP 200 | ANYmal C rough 및 필요한 API의 지원 범위, preset 조건, beta 한계 |
| [Local Installation](https://isaac-sim.github.io/IsaacLab/v3.0.0-beta2/source/setup/installation/index.html) | 2026-09-30 라이브 조회, HTTP 200 | kit-less/전체 설치 구분, Isaac Sim 관련 메모리 요구. Windows 일부 workflow 지원이 진행 중이라는 조건도 포함 |
| 초기 Pro 설계의 [출처 목록](chatgpt/sources.json) | 보존 자료를 확인. 12개 외부 페이지 모두를 이번에 재검증하지는 않음 | 이전 PhysX 기반 설계의 원출처 추적용. 최신 Newton API를 증명하지 않음 |
| C3의 재선정 답변 | 네이티브 읽기와 브라우저 본문 확인 | 요구 대비 개발비용·리스크 비교와 1순위 구성. 답변 ID `e9ddeea7-7ebb-427a-adcd-24af5e4fb662` |
| C3의 후속 구현 보고 | 네이티브 읽기와 브라우저 본문 확인 | 선택한 구성의 작업 컨테이너 산출물에 대한 보고. 답변 ID `8e22ad1f-46a2-4867-84ad-ef46e18d81b4`. 로컬 검증 결과로 사용하지 않음 |

문서 URL에 beta 태그가 있어도 실제 제공 내용은 변경될 수 있다. 이번 설치 안내는 페이지 내부의 Isaac Sim 버전 표기가 위치별로 다른 부분이 있어 특정 Sim 버전을 최종 kit-less 필수 의존성으로 확정하지 않았다. Newton의 task 지원 여부와 실제 CLI 형식은 설치한 commit에서 다시 확인한다.

**observed:** 프로젝트 대화와 원문을 읽었고 현재 코드의 지정 경로를 정적으로 대조했다. **planned:** 버전 고정, 설치·기본 task·커스텀 화물 물리·PPO 통합·비교 평가. **UNVERIFIED:** 이번 장비의 실제 GPU 프로파일, Newton 실행 안정성, 처리량·메모리, 추정 정확도, 운송 성능, 실물 적용.
