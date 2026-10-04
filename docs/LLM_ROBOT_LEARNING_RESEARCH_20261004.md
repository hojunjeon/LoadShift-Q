# LLM 주도 로봇 학습: 최신 연구와 LoadShift-Q 적용 제안

조사 기준: **2026-10-04**, 공개된 2023~2026 연구를 중심으로 조사하고 기반 방법을 대조했다. 이 문서는 **조사·설계 제안**이며 구현·GPU 시험·운영 적용 결과가 아니다. 기준 commit은 `f402036f4cbf41664436bc0c984937649989cf20`다. 논문·기업·코드의 원문 계열 29개를 기록했다. 일반 뉴스·재인용 블로그의 수치를 검증 근거로 사용하지 않았다.

## 결론과 기존 제안의 보강

현재 상황에 가장 맞는 설계는 **LLM이 완료 증거에서 실패 원인을 가설로 만들고, 전환 연습·참조 동작·학습 신호를 제안하며, 실제 물리에서 검증된 행동을 기존 작은 정책에 학습시키는 구조**다. 기존의 PPO 보존·전환 curriculum·성공 시범 모방을 유지하면서, 단순 성공 데이터 재사용에서 **실패 구간을 겨냥한 교사 시범 생성**으로 확장한다.

주요 근거는 참조 동작 생성의 [MimicAgent](https://arxiv.org/html/2609.24145v1), 시간 순서가 드러나는 보상의 [Video2STL](https://arxiv.org/html/2609.37519v1), 과제·환경 curriculum의 [CurricuLLM](https://arxiv.org/abs/2409.18382)/[Eurekaverse](https://proceedings.mlr.press/v270/liang25a.html), 현재 정책에 맞춰 보상을 개선하는 [ROSKA](https://arxiv.org/abs/2412.13492)이다. 이 방법들을 결합한 아래 설계는 **Codex의 제안**이며, 하나의 논문에서 그대로 검증된 조합은 아니다. 2단계 승급이나 실제 차량 성공을 보장하지 않는다.

| 역할 | 권고 | 현재 적용 가능성 |
|---|---|---|
| LLM 학습 관리자 | 실패 분류, 가설, 다음 연습과 단일 변경 후보 생성 | 가장 높음. 완료 증거와 작은 코드 문맥으로 구성 가능 |
| LLM 교사 설계자 | 몸체·발 궤적 또는 시간 조건을 생성하고 물리 학습의 목표로 사용 | 높지만 추가 구현 필요. 생성 궤적을 정답 액션으로 바로 사용하지 않음 |
| 물리 교사·성공 전문가 | 해당 지형·8kg에서 실제 성공한 액션을 학생에게 제공 | 먼저 검증해야 함. 현재 성공 정책부터 활용 |
| LLM/VLM 보상 평가자 | 항목별 선호·실패 해석, 필요하면 보조 보상 연구 | 후순위. 정확한 높이·화물 보존·유지 시간은 수치 판정 유지 |
| 대형 VLA로 현재 actor 교체 | GR00T/Gemini/Helix/π의 동작 정책 이식 | 현재 운영에서는 부적합. 몸체·관측·데이터·VRAM 호환이 입증되지 않음 |

## 1. 현재 로봇과 연구 대상의 차이

현재 코드·고정 프로필은 ANYmal 계열 12관절, actor 관측 49개, 시간 이력 없는 작은 MLP, 화물 8kg, 물리 5ms·제어 20ms, 12288월드·rollout32·고정 PPO다. GUI의 영상이나 추가 지형·화물 상태가 actor에 자동으로 전달되는 구조가 아니다. [운영 코드](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/scripts/delivery_workflow.py), [관측·보상](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/src/loadshift_q/isaac/delivery.py), [고정 프로필](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/configs/gui_learning.json).

평가는 복합 natural-v3 지형에서 코너 출발 5~8m 주행, 기한 내 발 3개 이상의 0.5초 지지 정지, 원 안에서 굽힘·배 간격 최대10cm·저속·10° 이내 자세·1초 유지·화물 보존을 요구한다. 배 간격은 실제 quaternion과 패드 오프셋·국소 지면으로 계산하며 음수 허용 오차는 −5mm다. 몸체 높이 한 숫자나 영상의 인상으로 대체할 수 없다. [도킹 계약](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/src/loadshift_q/docking.py), [기한·명령](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/src/loadshift_q/mission_speed.py).

이전 조사에서 완료 4500의 두 Stage2 미션은 수치 성공했고 실패는 Stage1의 접근→제동 전환이었다. 4000에서는 굽힘 뒤 배 간격 10.51cm 정체와 높이·자세 동시 실패가 있었다. 이는 **이번 조사의 역사적 기준선**이며 이후 모델의 현재 성능을 뜻하지 않는다. 새로운 승급 심사를 수행하지 않았다. [이전 9경계 조사](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/STAGE2_RL_DIRECTION_RESEARCH_20261004.md), [당시 실패 시계열](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/rl-direction-research-20261004/latest-bottlenecks.json).

## 2. LLM이 주도하는 방법론 비교

각 행의 효과는 해당 원문이 보고한 범위다. 적합성은 현재 프로젝트에 대한 판단이다. 신규 preprint는 동료평가·독립 재현이 확인된 논문과 구분한다.

| 방법·발표 | LLM이 하는 일과 확인된 실험 범위 | 현재 선택 |
|---|---|---|
| [Eureka](https://arxiv.org/abs/2310.12931), 2023/ICLR2024 | 환경 코드로 보상 후보 생성→RL 학습→통계 reflection. 다양한 시뮬레이션 로봇 | 탐색·피드백 구조 채택. 다수 후보 전체 재학습은 줄임 |
| [Text2Reward](https://arxiv.org/abs/2309.11489), ICLR2024 | 자연어 목표로 밀집 보상 코드 생성. 조작·MuJoCo 보행 | 코드 생성 보조. 물리 결함의 해결 근거로 쓰지 않음 |
| [Language to Rewards](https://arxiv.org/abs/2306.08647), CoRL2023 | 보상을 언어와 저수준 제어 사이의 인터페이스로 사용 | LLM 직접 토크 출력보다 적합한 인터페이스 |
| [DrEureka](https://arxiv.org/abs/2406.01967), RSS2024 | 보상과 domain randomization 구성, 사족보행·손의 sim-to-real | 실제상황 학습에서 활용. 지금 화물 질량 변경은 보류 |
| [Eurekaverse](https://proceedings.mlr.press/v270/liang25a.html), CoRL2024/PMLR2025 | 학습 가능한 환경 코드를 만들며 사족 parkour curriculum 개선·실물 이전 | 훈련 난이도·시작 상태 생성에 차용. 정식 natural-v3 맵 계약 유지 |
| [CurricuLLM](https://arxiv.org/abs/2409.18382), ICRA2025 | 과제 분해, 보상·목표 분포 코드, 이전 정책을 이어 학습 | 전환 연습과 기술 기록에 강하게 적합 |
| [RoboGen](https://arxiv.org/abs/2311.01455), ICML2024 | 과제·장면·하위 기술·훈련 방식을 생성하는 propose-generate-learn | 관리자 틀에 적합. 전체 자율 장면 생성기는 현재 범위보다 큼 |
| [ROSKA](https://arxiv.org/abs/2412.13492), AAAI2025 | 보상과 기존 정책을 함께 진화, 후보 정책의 재학습 비용 감소 | 현재 정책에 맞춘 개선 원칙 채택. 랜덤 가중치 혼합은 제외 |
| [PoRSE](https://openreview.net/pdf/c33f6e021c5f604c47633d5864c81606c7663106.pdf), ICLR2026 표기 원문 | 과제 관련 탐색 보너스와 보상·정책을 함께 개선 | 탐색 가설 후보. 전문 미확인 부분의 수치 효과는 인용하지 않음 |
| [SayTap](https://arxiv.org/abs/2306.07580), 2023 | 자연어→발 접촉 패턴, RL 제어기가 관절 명령 수행·실물 이전 | 사족 교사 인터페이스의 근거. 추가 접촉 입력 때문에 직접 이식 불가 |
| [MimicAgent](https://arxiv.org/html/2609.24145v1), 2026-09 preprint | LLM 코드→몸체·발 참조 궤적→물리 모방 RL→teacher/student | 가장 유망한 교사 생성 방향. Go2/Go2-W와 관측 차이는 별도 해결 |
| [Video2STL](https://arxiv.org/html/2609.37519v1), 2026-09 preprint | 영상의 사건 순서를 STL 시간 명세로 변환, 로봇 데이터로 수치화 | 기존 FSM의 순서·유지 시간을 학습 신호로 만드는 방향에 적합 |
| [MAPL](https://arxiv.org/html/2606.25398v1), 2026-06 preprint | 항목별 궤적 선호를 받아 다중 보상 모델 학습, Go2/PPO | 실패 분석의 항목 분리에 적합. 전체 보상 교체는 후순위 |
| [RL-VLM-F](https://arxiv.org/abs/2402.03681), ICML2024 | 이미지 쌍의 VLM 선호로 보상 학습 | 영상 해석 보조. mm·힘·화물 보존의 유일 판정자로 사용 불가 |
| [DenseReward](https://arxiv.org/abs/2607.13033), 2026-07 preprint | 실제 물리 실패를 합성해 조작용 밀집 시각 보상 모델 학습 | 실패 데이터 생성 원칙 차용. 공개 모델을 사족 도킹에 바로 적용하지 않음 |
| [Listwise VLM supervision](https://arxiv.org/abs/2608.25350), 2026-08 preprint | 여러 이미지의 순위를 사용해 선호 보상 학습, Meta-World | 후보 영상 정렬의 연구 선택지. 현재 수치 계약보다 우선하지 않음 |
| [ROSETTA](https://proceedings.iclr.cc/paper_files/paper/2026/hash/329c7e0ede6a7e229a7915da7b4bd7bd-Abstract-Conference.html), ICLR2026 | 자유로운 언어 선호를 다단계 보상 코드로 구성, 조작 실험 | 사용자 의도를 구조화하는 근거. 성공 조건을 LLM이 재정의하지 않음 |
| [TransCurriculum](https://arxiv.org/abs/2603.14156), 2026-03 preprint | 속도·지형·물성 curriculum의 학습 이력을 transformer가 예측 | 유용한 비교군이지만 **LLM 방법은 아님** |

## 3. 핵심 논문을 엄격하게 읽은 결과

### 3.1 보상 코드를 잘 쓰는 관리자: Eureka와 ROSKA

Eureka는 논문에서 29개 과제·10개 몸체를 평가했고 인간 보상보다 우수한 과제 비율 83%, 평균 정규화 개선 52%를 보고한다. 이는 개별 과제 성공률 83%나 현재 로봇의 개선 예측치가 아니다. 후보를 실제 GPU RL로 비교하는 과정이 핵심이다. LLM의 설명만으로 선택하면 연구의 중요한 검증 단계를 빠뜨린다. [Eureka](https://arxiv.org/abs/2310.12931)

현재 코드가 실패할 때마다 보상 숫자를 조정하는 것과 차이를 만들려면, 같은 시작 정책·표본 예산·평가 조건에서 후보별 물리 결과를 비교해야 한다. 기존 성공 정책을 보존하는 ROSKA의 방향은 잘 맞지만, 논문의 이전 정책/랜덤 정책 가중치 혼합을 그대로 쓰면 학습한 굽힘과 optimizer 계보를 훼손할 수 있다. warm start와 단일 변경 대조만 차용한다. [ROSKA](https://arxiv.org/abs/2412.13492) 보상 탐색 전에 잘못된 명령·종료 판정·접촉 모델을 분리한다는 것은 **우리 설계 판단**이다.

### 3.2 교사를 만드는 방향: MimicAgent

이 연구는 언어를 몸체·발 궤적 코드와 참조 motion으로 바꾼 뒤 물리 RL로 추종 정책을 학습한다. 운동학적으로 유효해도 동역학적으로 실현되지 않는 참조를 허용하고, 실제 실행 가능성은 학습 단계가 담당한다. 기본 단위 시험은 관절 한계·지면 관통·높이·접촉 등을 검사한다. **87%는 참조 동작의 의미 정합성**이다. 57명 영상 평가와 7개 Go2/Go2-W 기술 비교가 중심이며, 한 기술에서의 모든 우위나 8kg 운송 성공을 주장할 근거는 없다. [MimicAgent](https://arxiv.org/html/2609.24145v1)

저수준 제어 주기는 50Hz지만 Go2-W 액션은 16개다. 교사는 추가 시뮬레이터 정보, 학생은 참조 목표와 50-step 관측 이력을 받는다. 현재 49입력·12출력 정책에 checkpoint를 꽂을 수 없다. 아이디어를 적용할 때는 ANYmal의 패드·관절·화물과 실제 지면을 사용해 참조를 새로 만들고, 물리에서 성공한 교사의 액션만 증류한다. 이는 논문의 직접 복제가 아니라 수정 설계다.

앞선 조사에서 검증되지 않은 LLM 관절각을 정답으로 쓰지 말라고 한 원칙은 유지한다. 이번 연구는 **LLM이 교사의 목표 동작을 설계하는 길**을 더 적극적으로 열어준다. 합성 motion을 즉시 강제 실행하거나 동역학 검증 없이 BC 액션 라벨로 사용하는 방식과 구분한다.

### 3.3 순서와 유지 시간을 학습시키는 방향: Video2STL

2026-09-29 preprint다. VLM은 사건 순서와 시간 관계를 구성하고, 로봇 궤적은 수치 파라미터를 제공한다. 짧은 구간의 명세 만족 여유와 긴 구간의 일회성 진행 보상을 분리한다. Barkour/MJX에서는 20ms·12개 관절 액션·PPO를 사용했다. [Video2STL](https://arxiv.org/html/2609.37519v1)

중요한 한계는 사족 실험이 주기적 속도 추종이고, 긴 순차 명세의 진행 보상은 조작에서 평가됐다는 점이다. 논문의 보행 100%는 평균 속도 오차 15% 이내 등 해당 실험의 조건이며, Text2Reward도 그 구간에서 100%였다. 우리의 운송→정지→낮춤에 적용하는 것은 새로운 전이 가설이다.

현재 성공 조건은 이미 지정됐으므로 논문처럼 성공 예시에서 **10cm·1초·기한을 다시 추정하지 않는다.** 기존 수치와 판정 함수를 명세의 기준으로 고정하고, 순서·유지 시간을 드러내는 훈련 보조 신호만 연구한다. 영상에서 문장으로 만든 명세가 정확한지 전체 시계열로 확인해야 한다.

### 3.4 과제와 환경을 설계하는 관리자: CurricuLLM·Eurekaverse

CurricuLLM은 상태·행동·동역학을 유지하며 보상과 목표 분포로 하위 과제를 구성하고 앞서 배운 정책을 이어 사용한다. 조작·AntMaze와 Berkeley Humanoid 실험을 포함한다. Eurekaverse는 사족 parkour의 환경 생성·난이도 확장을 실제 이전까지 평가했다. [CurricuLLM](https://arxiv.org/abs/2409.18382), [Eurekaverse](https://proceedings.mlr.press/v270/liang25a.html)

현재에는 과제 순서를 접근→제동→하강→유지로 더 늘리는 것보다, **전환이 실패하는 시작 상태를 만들어 연결을 학습**시키는 쪽이 맞다. 0m 낮춤과 5~8m 주행 사이에 짧은 접근 구간을 넣고 회전·국소 기울기를 별도 축으로 다룬다. 산악 난이도를 올리거나 정식 평가를 쉬운 맵으로 교체하는 의미가 아니다. 이 적용 판단은 이전 실패 시계열에 근거한다.

### 3.5 선호를 세분화하는 관리자: MAPL

MAPL은 속도 추종·안정성·부드러움을 각각 비교해 transformer 보상 모델을 학습한다. Go2의 평지·언덕·계단·장애물 시뮬레이션과 RSL-RL/PPO를 사용했고, 주 비교는 500개 궤적 쌍·정책 5seed다. 항목별 가중치는 별도로 설정한다. “보상 공학을 없앰”을 모든 가중치·평가 설계가 없어졌다는 뜻으로 읽을 수 없다. [MAPL](https://arxiv.org/html/2606.25398v1)

우리는 수치로 정확히 알 수 있는 낙상·화물 이탈·배 높이를 LLM 선호로 다시 예측할 이유가 약하다. 우선 항목별 실패 설명과 실제 수치에 대한 해석 일치율을 평가한다. 학습 보상 모델은 사람이 원하는 스타일 등 수치화가 어려운 목표가 남을 때 검토한다.

### 3.6 잘 배운 부분을 보존하고 마지막 구간만 다듬기: PI의 RL 연구

RECAP은 VLA의 경험·보상·교정 데이터를 이용해 advantage-conditioned 정책을 학습한다. 인간의 라벨링·개입·reset 노력이 필요하며 완전 자율이라고 주장하지 않는다. RLT는 pretrained VLA의 압축 표현에 작은 actor-critic을 붙여 정밀 조작의 어려운 구간을 개선한다. [pi-star0.6 / RECAP](https://arxiv.org/html/2511.14759v1), [RL Token](https://arxiv.org/html/2604.23073v1)

우리 상황에 맞는 것은 **전체 보행을 다시 배우는 대신 정지·하강 구간을 집중 개선하고 성공 동작을 보존한다는 원칙**이다. 현재 ANYmal 정책에는 VLA feature token이 없으므로 RLT 코드를 바로 이식하거나 π의 숙련도를 우리 teacher로 취급할 수 없다. PPO를 유지하는 기술별 모방·정련 실험으로 원칙을 구현한다.

## 4. 기업의 최신 연구 동향과 현재 적합성

| 기업·확인한 최신 자료 | 연구 방향 | 엄격한 현재 판단 |
|---|---|---|
| Google DeepMind: Gemini Robotics2/ER2, 2026-07-30 | ER의 장기 추론·진행 확인과 VLA의 전신 동작, On-Device2 | ER 모델 카드의 출력은 text다. reasoning API와 모터 정책을 혼동하면 안 됨. 관리자 후보이지만 ANYmal12 액션 teacher 증거 없음. [Gemini Robotics 2 / ER2](https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/) |
| NVIDIA: GR00T N1.7, 2026-07 기술 자료·현재 공식 코드 | 대규모 데이터의 VLA와 시범 수집→정련→시뮬 평가 | 공식 repo는 추론16GB+·미세조정40GB+ VRAM 권장. 현재 8GB GPU에서 PPO와 병행하는 설계는 배제. 새 몸체·관측·액션용 데이터도 필요. [NVIDIA GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T) |
| Physical Intelligence: π0.7, 2026-04-16; RECAP·RLT | 일반 행동을 데이터로 학습하고 RL로 실패 구간·정밀도 개선 | 논문으로 확인한 RL 원칙은 유용. π0.7의 검색 색인 원문 외 직접 본문/PDF는403이므로 상세 수치 검증은 제한. 사족 teacher로 직접 사용 근거 없음. [pi0.7](https://www.pi.website/blog/pi07), [pi-star0.6 / RECAP](https://arxiv.org/html/2511.14759v1), [RL Token](https://arxiv.org/html/2604.23073v1) |
| Figure: Helix2.5, 2026-09-17; Helix02, 2026-01-27 | 사람 동작 사전학습·전신 제어·새 집 일반화 | 회사는 새 집30곳 평가를 발표. Helix02는 느린 추론/200Hz 동작/1kHz 몸체 제어의 계층을 설명. 호환 공개 ANYmal 모델은 확인하지 못함. 발표를 독립 실물 재현으로 표현하지 않음. [Figure Helix 2.5 / 02](https://www.figure.ai/news/helix-2-5-zero-shot-30-home-generalization) |

네 계열에서 공통으로 읽히는 것은 언어·지각 추론, 대규모 또는 검증된 동작 데이터, 빠른 물리 제어/정련을 연결한다는 방향이다. **일반 채팅 LLM이 로봇 몸체를 이해해 곧바로 숙련된 20ms 관절 교사가 된다**는 증거는 이번 자료에서 확보하지 못했다. 이는 원문을 비교한 해석이며 모든 미래 시스템의 불가능 주장도 아니다.

## 5. 현재 제약을 통과하는 설계

아래는 제안이며 미구현이다. LLM은 다음 훈련을 설계하고, 실시간 50Hz 동작은 작은 정책이 수행한다. 생성·검증 모듈은 별도 LLM 에이전트를 여러 명 띄우라는 의미가 아니며, 현재 총괄·단일 GPU 운영 제약을 유지하는 설계다.

```mermaid
flowchart TD
    A[완료된 500 증거와 코드 계약] --> B[LLM: 실패 가설과 연습 후보]
    B --> C[기존 수치 계약으로 명세·참조 검사]
    C --> D[단일 GPU 파이프라인의 순차 물리 시험]
    D --> E[성공 동작·실패 반례 기록]
    E --> F[기존 정책의 모방 보조와 PPO 정련]
    F --> G[독립 진단과 기존 공식 500 심사]
    G --> B
```

### 5.1 관리자: 실패를 재현 가능한 질문으로 바꾼다

입력은 완료된 READY·정책·freeze·파일 SHA, 지형/미션/성공 계약, 보상항별 통계, 시간·거리별 행동과 접촉, 해당 구간 영상이다. 작성 중 파일과 불완전 산출물은 사용하지 않는다. 성공 표본만 보지 않고 각 실패 유형과 이전 단계 유지 실패를 포함한다.

출력은 가설 하나, 근거 SHA, 대안 원인, 기대 변화, 반증 조건, 후보 하나, 표본 예산이다. 선택 범위는 근거리 명령, 참조 동작, 훈련 시작 분포, 보상 보조 중 하나다. 이미 교정된 pad/대기 월드 문제를 다시 새 원인으로 분류하지 않는다. 실패 원인이 명령 불일치면 교사 생성에 앞서 제어 계약 시험을 제안한다.

관리자는 완료 이벤트마다 돌아오는 연구·판정 역할이다. 새 하트비트나 실시간 LLM 추론을 추가하지 않는다. 현재 Claude 총괄에 통합하는 미래안이며 이 조사에서 dispatch나 다른 채팅을 변경하지 않았다.

### 5.2 명세: 현재 성공 조건을 그대로 계산 가능한 훈련 목표로 만든다

단순히 “낮게 앉아라”라는 보상을 추가하지 않는다. 현재 판정 함수가 제공하는 다음 조건들을 연결한다.

1. 접근 기한 내 제동 경계 안에서 3발 이상 지지·저속·안정 자세를 0.5초 달성.
2. 굽힘·국소 배 간격·원 안 위치·자세·화물 보존을 함께 만족.
3. 저속·3발 이상 지지와 위 조건을 1초 유지.

LLM은 순서를 설명하고 후보 명세를 작성하되, 임계값은 기존 계약에서 가져온다. 진행 완료를 같은 episode에서 반복 보상하지 않도록 prefix 완료를 기록한다. 넘어지거나 화물이 이탈한 뒤 높이만 낮아진 상태를 진행으로 취급하지 않는다. 부호·단위·단계 전환·종료 부트스트랩을 검사한다.

시간 명세는 보상 변화뿐 아니라 숨은 monitor 상태를 도입할 수 있다. 현재 actor의 phase 한 비트로 필요한 이력을 알 수 있는지 확인해야 한다. 정보가 부족하면 관측·critic·history를 바꾸는 별도 모델 계약 실험으로 넘어간다. 이 점을 무시하고 보상만 추가하면 새로운 부분관측 문제를 만들 수 있다. Video2STL의 활용은 여기까지의 방향이며 PPO 구현을 그대로 복사한다는 뜻이 아니다. [Video2STL](https://arxiv.org/html/2609.37519v1)

### 5.3 교사 설계: 실패 구간의 몸체·발 목표를 생성한다

첫 목표는 세 종류다. A: 목표가 뒤쪽이고 제동 경계 바깥에서 멈춘 상태의 회전·안쪽 진입·정지. B: 안정하게 굽혔지만 배 간격이10.51cm인 상태에서 추가 하강. C: 굽힘은 됐으나 기울어진 상태의 지지 재배치·수평화·하강. 예시는 이전 완료 시계열에서 가져오고 현재 정책·실제 지형에서 재현한다.

LLM은 임의의 12관절 정답을 주는 대신 몸체 자세·발 위치·접촉 순서·속도 제한의 **후보 프로그램**을 작성한다. 운동학 solver는 현재 ANYmal의 관절 한계와 pad 형상으로 변환한다. 국소 배 간격을 root z와 혼동하지 않는다. root 궤적을 teleport로 강제해 만든 성공은 교사 데이터로 인정하지 않는다.

참조 생성은 기존 성공 동작을 출발점으로 하거나 작은 변화부터 한다. 구조 검사는 관절·속도·가속도 한계, 발의 지면 관통, 몸체·화물 충돌, 단계별 지지, 목표와 패드 위치의 일치를 확인한다. 실제 8kg 물리 rollout에서 접촉·토크·화물·최종 유지까지 통과해야 교사 액션으로 사용한다. MimicAgent가 허용한 동역학 불가능 참조보다 더 엄격한 교사 검증은 우리 운송 과제에 대한 설계 선택이다. [MimicAgent](https://arxiv.org/html/2609.24145v1)

### 5.4 물리 교사와 학생

우선 현재 성공 정책·과거 검증된 굽힘 전문가를 활용하고 작은 전환 참조로 PPO를 정련한다. 새 privileged teacher는 이 경로가 부족할 때 후보로 둔다. 여러 대형 정책을 동시에 GPU에 올리지 않는다.

학생 데이터는 실제 관측49, teacher의 정규화 액션12, phase·접촉·배 간격·화물·seed/지형 SHA를 포함한다. MP4는 동작 설명용이며 액션 정답 데이터가 아니다. 기본 joint offset, 액션 스케일·clipping, 관절 순서까지 일치시킨다.

동일하거나 유사한 학생 관측에서 teacher가 다른 행동을 요구하는 반례가 지속되면, teacher가 쓰는 정보를 학생이 못 보는 것이다. 현재49입력으로 완전 증류를 강행하지 않는다. 관측 추가·history·기술별 정책의 필요성을 따로 검증하고 계약 변경으로 다룬다. [DAgger](https://proceedings.mlr.press/v15/ross11a.html)

모방 보조나 self-imitation에는 실제 유효 행동을 사용한다. 단순 pose 추종과 임무 완료를 같은 것으로 취급하지 않는다. 기존 보행·굽힘의 재현을 함께 검사하며 PPO로 전체 미션을 다시 정련한다. [DeepMimic](https://arxiv.org/abs/1804.02717), [Self-Imitation Learning](https://proceedings.mlr.press/v80/oh18b.html), [PPO](https://arxiv.org/abs/1707.06347)

### 5.5 curriculum: 전환의 빈 구간을 채운다

훈련용 시작 거리는 제안상0.15/0.3/0.5/1m이며, 회전 오차·국소 기울기·초기 속도도 분리해 표본화한다. robot/cargo의 유효 상태를 reset 시에만 초기화한다. 기존25%0m 연습과 정식5~8m 평가 계약은 유지한다. 추가 연습 배분은 별도 훈련 분포 변경이다. 성공하면 거리와 회전을 늘리고 정체하면 해당 조건을 세분화한다. [Reverse Curriculum](https://arxiv.org/abs/1707.05300), [CurricuLLM](https://arxiv.org/abs/2409.18382)

코드에는 지도 생성 시20% 확률의 이전 단계 replay가 이미 있다. 새로 도입한다고 표현하지 않고 **실제 단계별 활성 물리 표본**을 측정한다. 과거 성공 데이터의 모방·이전 단계 점검으로 유지 효과를 확인한다. [기존 replay](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/scripts/delivery_workflow.py:187).

## 6. 엄격한 적용 검토: 그대로 가져오면 실패하는 부분

| 검토 항목 | 통과 조건 | 미충족 시 판단 |
|---|---|---|
| 몸체·액션 | ANYmal 관절·12출력·기본 자세·스케일 일치 | Go2-W16액션·휴머노이드 checkpoint 직접 이식 배제 |
| 입력·정보 | 학생49가 해당 교사 행동을 구분 가능 | 추가 정보의 완전 증류 주장 보류, 모델 계약 실험 필요 |
| 하중·지면 | 같은8kg·국소 지면·마찰·접촉에서 실제 성공 | 무하중/평지 교사 성공을 현재 성공으로 인정하지 않음 |
| 정지·순서 | 기한·지지 정지·하강·유지 순서를 기존 판정과 일치 | reward 상승만으로 채택하지 않음 |
| 실현 가능성 | actuator를 통해 물리 수행, 가짜 contact/pose 없음 | 합성 animation을 행동 라벨로 쓰지 않음 |
| 유지 | 이전 성공 기술·Stage1을 독립 검증 | 현재 단계 개선이 과거 기술 손실을 상쇄한다고 가정하지 않음 |
| 판정 독립성 | LLM이 쓴 보상과 분리된 기존 성공 계약 | LLM의 자기평가·보기 좋은 영상만으로 승급 금지 |
| 자원 | 현재 단일 GPU·프로필 내 실측 VRAM과 처리량 | 대형 VLA 병행·다중 후보 병렬 학습 배제 |
| 데이터 | 실제 obs/action/physics 조건·계보와 전체 실패 보존 | 성공 영상만으로 증류 가능 주장 금지 |
| 운영 권한 | 현재 총괄·중단 상태·프로필·학습 계약을 존중한 적용 계획 | 연구 제안을 즉시 실행하지 않음 |

## 7. 실제 채택을 위한 순차 실험

LLM의 기여를 입증하려면 “기존 실패를 다 고친 새 시스템”과 기존 모델만 비교해서는 안 된다. 아래는 동일한 선택 checkpoint·optimizer·물리·8kg·표본 예산에서 비교하는 제안이다. 새로운 GPU 시험은 아직 수행하지 않았다.

| 단계 | 후보·비교 | 반드시 볼 결과 |
|---|---|---|
| 0 | 기존 명령·FSM·수치 판정의 CPU 대조와 실패 상태 재현 | 명령 결함과 학습 부족 분리 |
| 1 | 기준선 vs 사람이 정한 전환 curriculum | LLM 없이 얻는 기본 개선량 |
| 2 | 같은 후보 예산의 LLM 설계 curriculum vs 사람 설계 | 조건별 전환 성공·전체 주행·Stage1 유지 |
| 3 | 기존 성공 참조 vs LLM 생성 후 물리 검증 참조 | 하강10cm·자세·유지·화물 동시 만족, 참조 제작 비용 |
| 4 | 동일 참조·분포에서 기존 보상 vs 시간 명세 보조 | 반복 보상 악용 없음, 실제 시퀀스 완료율 개선 |
| 5 | 통과한 구성의 통합과 독립 평가 | 개선 효과와 회귀·자원 비용을 함께 판단 |

실험은 한 GPU에서 순차로만 계획한다. 현재 GPU 작업과 별도 학습을 중복 실행하지 않는다. 기존 운영을 임의로 중단하거나 교체하는 시험 일정은 이 조사에서 만들지 않았다. 후보 시험을 어떻게 단일 파이프라인에 넣을지 별도 구현·권한 검토가 필요하다.

첫 검증 구간은 제안상50~100 PPO update다. 너무 짧아서 효과가 없으면 종료라고 단정하지 않고 목적에 맞는 후속 예산을 정의한다. 현재 12288×32 기준100update는39,321,600 명목 transition이다. 기존 벤치마크 약25,000transition/s를 단순 대입하면 수집만약26.2분이며 지도·최적화·영상·LLM 시간이 추가된다. 현재 속도나 교사 개발 완료 시간을 실측한 것은 아니다. 여러 후보를 무제한 탐색하는 Eureka식 full search는 현재 자원에 맞지 않는다. [기존 HW 측정](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/docs/trainlog/261003.md:75).

개발 진단은 이전 보고서의 조건별 고정 미션 설계를 활용하되 별도의 미사용 평가 seed를 둔다. 공식500 결과를 보며 설계에 사용했다면 그 seed는 개발용 반례가 되고 독립 일반화 성능의 근거로 다시 사용하지 않는다. 공유 타일·같은 seed의 반복 월드를 모두 독립된 지형 표본으로 세지 않는다. 조건별 결과와 지도/seed별 변동을 함께 비교한다. 최종 승급은 기존 새500 full-sweep·영상·수치·무결성 기준을 따른다. 연습 성공을 승급 증거에 합산하지 않는다.

채택 지표는 완주 성공, 조건별 접근→하강 전환, 하강·유지 소요시간, 낙상·화물 이탈, 이전 단계 유지, 수치 오류, 활성 표본·wall time·LLM 호출 비용이다. 평균 reward나 LLM 선호 점수만으로 후보를 선택하지 않는다. 아직 기준선 표본·변동성이 없으므로 임의의 개선율·유의확률을 확정하지 않는다.

## 8. LLM 관리자 출력 계약과 프롬프트 예시

다음은 미구현 출력 형식이다. 가설·후보가 완료 증거에 연결되고 실제 시험으로 반증될 수 있어야 한다.

```json
{
  "evidence": {"ready_sha": "...", "policy_sha": "...", "contracts": ["..."]},
  "failure_bucket": "near_goal_transition",
  "hypothesis": "관측 사실과 분리한 원인 가설",
  "alternative_explanation": "학습 부족 또는 관측 정보 부족",
  "change_type": "reference_motion",
  "candidate": "검증할 목표 동작 프로그램 또는 연습 분포",
  "preserved": ["8kg", "49 actor inputs", "fixed PPO", "official mission and success contract"],
  "expected_effect": "어떤 조건별 실패가 줄어야 하는가",
  "falsifier": "실패 원인 가설을 기각할 결과",
  "validation": "CPU 계약 검사, 실제 물리, 기술 유지, 독립 평가",
  "budget": "승인된 단일 후보 표본 예산"
}
```

> 완료 증거와 현재 코드만으로 접근·제동·하강·유지 중 실패 구간을 분류하라. 관측 사실과 원인 가설을 구분하고 다른 원인을 하나 이상 제시하라. 해결된 물리 결함을 반복 제안하지 말라. 공식5~8m·8kg·자세·높이·시간 조건을 바꾸지 말라. 기존 기술을 보존하면서 실패 구간을 가르칠 연습 또는 참조 프로그램 하나를 제안하라. 검증되지 않은 관절 액션을 정답으로 쓰지 말라. 실제 physics에서 성립해야 할 조건, 실패하면 기각할 기준, 같은 표본 예산의 비교군을 제시하라. 자료가 부족하면 필요한 관측을 명시하라.

이는 여러 LLM의 다수결을 요구하는 설계가 아니다. 하나의 관리자가 가설을 만들고, deterministic 계약 검사와 실제 시험이 채택 근거를 제공한다. 사용자 요청 없는 추가 에이전트·별도 컨트롤러·하트비트는 생성하지 않았다.

## 9. 산악·실제상황 학습으로 확장할 때

초기학습의 같은 단계 안에서는 목표 전환 연습을 발전시키고, 단계6~9에서는 지형·회전·접촉 변화에서 기술이 유지되는지 평가한다. LLM의 환경 생성은 고정 natural-v3 계약 안의 훈련 분포 후보부터 사용한다. 실제상황 학습은 마찰·하중 배치·관절 응답·지각 오류의 현장 근거를 얻은 뒤 DrEureka식 물성 후보·적응을 검증한다. [DrEureka](https://arxiv.org/abs/2406.01967)

기존 정책이 보지 못하는 지형·화물 변화가 원인이면 관측·history/critic 확장을 검토한다. LLM이 환경 설명을 안다고 actor49도 그 정보를 얻는 것은 아니다. 생성된 실사 영상이나 세계 모델의 장면을 정확한 접촉·토크·화물 물성의 정답으로 사용하지 않는다.

## 10. 근거 수준, 접근 제한, 최종 권고

- **확인:** 원문들의 방법·해당 실험 범위, 현재 코드·프로필, 이전 완료 증거 분석과의 연결.
- **부분 확인:** PoRSE의 색인된 원문은 확인했으나 전문 접근은 browser challenge였다. PIπ0.7의 공식 색인·논문 색인은 확인했으나 직접 본문/PDF는403이었다. 이 부분의 세부 성능 수치나 코드 재현을 주장하지 않는다.
- **미확인:** MimicAgent/Video2STL/MAPL 최신 preprint의 독립 재현, 이 프로젝트에서의 GPU 효과, 학습·API 호출 비용,49입력 증류 가능성, 실제 로봇 이전. 프로젝트 페이지·코드 링크의 존재와 실행 성공은 다르다. Video2STL 프로젝트 페이지 접근 실패도 기록했다.
- **현재 구현하지 않음:** 새 교사, 참조 생성기, 시간 명세 보상, 보상 모델, curriculum 변경, GPU 실험, 모델 다운로드, LLM API 호출, 운영 dispatch 변경.

**현재 선택은 LLM 관리자 + 시간 계약에 맞춘 전환 연습 + 물리 검증 교사 시범 + 기존 PPO 정련이다.** 처음에는 4500의 근거리 정체와4000의 하강 사례를 재현하는 좁은 교사부터 만든다. LLM을 학습 설계와 교사 제작의 중심에 두면서, 채택은 독립 수치·물리·기술 유지 결과로 결정한다. 대형 VLA 전체 교체·무검증 관절 증류·무제한 보상 탐색은 현재 선택에서 제외한다.

## 11. 원문 목록과 재현 메타데이터

자료 종류의 `paper`는 원문 논문, `preprint`는 최신 미재현 공개 논문, `company`는 기업 발표/모델 카드, `partial`은 접근 제한이 있는 원문 색인이다. 기업 자료의 성과는 기업이 보고한 범위다. [출처·범위·코드SHA](C:/Users/SSAFY/Desktop/Self-PJT/13_LoadShift-Q/artifacts/verification/llm-robot-learning-20261004/sources-and-scope.json).

- **S01** [Eureka](https://arxiv.org/abs/2310.12931) — 2023 / ICLR 2024; paper · [추가 원문/코드](https://eureka-research.github.io/)
- **S02** [Text2Reward](https://arxiv.org/abs/2309.11489) — 2023 / ICLR 2024; paper
- **S03** [Language to Rewards](https://arxiv.org/abs/2306.08647) — 2023 / CoRL; paper
- **S04** [DrEureka](https://arxiv.org/abs/2406.01967) — 2024 / RSS; paper · [추가 원문/코드](https://github.com/eureka-research/DrEureka)
- **S05** [Eurekaverse](https://proceedings.mlr.press/v270/liang25a.html) — CoRL 2024 / PMLR 2025; paper · [추가 원문/코드](https://github.com/eureka-research/eurekaverse)
- **S06** [CurricuLLM](https://arxiv.org/abs/2409.18382) — 2024 / ICRA 2025; paper · [추가 원문/코드](https://github.com/labicon/CurricuLLM)
- **S07** [RoboGen](https://arxiv.org/abs/2311.01455) — 2023 / ICML 2024; paper · [추가 원문/코드](https://github.com/Genesis-Embodied-AI/RoboGen)
- **S08** [ROSKA](https://arxiv.org/abs/2412.13492) — 2024 / AAAI 2025; paper · [추가 원문/코드](https://ojs.aaai.org/index.php/AAAI/article/download/33597/35752)
- **S09** [PoRSE](https://openreview.net/pdf/c33f6e021c5f604c47633d5864c81606c7663106.pdf) — ICLR 2026; partial_primary
- **S10** [SayTap](https://arxiv.org/abs/2306.07580) — 2023; paper · [추가 원문/코드](https://saytap.github.io/)
- **S11** [MimicAgent](https://arxiv.org/html/2609.24145v1) — 2026-09-21; preprint · [추가 원문/코드](https://luckykantnayak.github.io/mimic-agent/)
- **S12** [Video2STL](https://arxiv.org/html/2609.37519v1) — 2026-09-29; preprint · [추가 원문/코드](https://arxiv.org/abs/2609.37519)
- **S13** [MAPL](https://arxiv.org/html/2606.25398v1) — 2026-06-24; preprint
- **S14** [RL-VLM-F](https://arxiv.org/abs/2402.03681) — 2024 / ICML; paper
- **S15** [DenseReward](https://arxiv.org/abs/2607.13033) — 2026-07-14; preprint
- **S16** [Listwise VLM supervision](https://arxiv.org/abs/2608.25350) — 2026-08-26; preprint
- **S17** [ROSETTA](https://proceedings.iclr.cc/paper_files/paper/2026/hash/329c7e0ede6a7e229a7915da7b4bd7bd-Abstract-Conference.html) — ICLR 2026; paper
- **S18** [TransCurriculum](https://arxiv.org/abs/2603.14156) — 2026-03-14; preprint
- **S19** [pi-star0.6 / RECAP](https://arxiv.org/html/2511.14759v1) — 2025-11-17; company_paper
- **S20** [RL Token](https://arxiv.org/html/2604.23073v1) — 2026-04-24 arXiv / 2026-03-19 company; company_paper · [추가 원문/코드](https://www.pi.website/research/rlt)
- **S21** [pi0.7](https://www.pi.website/blog/pi07) — 2026-04-16; partial_company · [추가 원문/코드](https://www.pi.website/download/pi07.pdf)
- **S22** [Gemini Robotics 2 / ER2](https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/) — 2026-07-30; company · [추가 원문/코드](https://deepmind.google/models/model-cards/gemini-robotics-er-2/)
- **S23** [NVIDIA GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T) — 2026-07-07 technical blog; current repo; company_code · [추가 원문/코드](https://developer.nvidia.com/blog/develop-humanoid-robot-policies-end-to-end-with-nvidia-isaac-gr00t/)
- **S24** [Figure Helix 2.5 / 02](https://www.figure.ai/news/helix-2-5-zero-shot-30-home-generalization) — 2026-09-17 / 2026-01-27; company · [추가 원문/코드](https://www.figure.ai/news/helix-02)
- **S25** [PPO](https://arxiv.org/abs/1707.06347) — 2017; paper
- **S26** [DeepMimic](https://arxiv.org/abs/1804.02717) — 2018; paper
- **S27** [DAgger](https://proceedings.mlr.press/v15/ross11a.html) — 2011; paper
- **S28** [Reverse Curriculum](https://arxiv.org/abs/1707.05300) — 2017; paper
- **S29** [Self-Imitation Learning](https://proceedings.mlr.press/v80/oh18b.html) — 2018; paper
