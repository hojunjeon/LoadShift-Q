# 하드웨어 효율 설정과 Opus max 이벤트 운영 — 2026-10-04

동일한 실제 2단계 정책으로 세 환경 수를 비교해 **12,288개를 유지**했다. 14,336개는 처리량이3.39% 줄었다. 16,384개는0.51% 늘었지만 VRAM을1,516MiB 더 썼다. 이 짧은 비교에서 확실한 추가 효율을 얻지 못했으므로 원래 학습 배치와 메모리 여유를 보존했다. CPU 학습 스레드8개·지형 생성 프로세스14개를 유지한다. 메모리 점유율을 채우는 것과 처리 효율은 구분한다.

|병렬 환경|총 전이/총 rollout+PPO 초|12,288 대비|NVIDIA VRAM 최고 MiB|시스템 RAM 최소 여유 GiB|
|---:|---:|---:|---:|---:|
|12,288|22,979|+0.00%|5,283|37.5|
|14,336|22,200|-3.39%|6,031|31.0|
|16,384|23,096|+0.51%|6,799|37.3|

각 후보는 실제 GPU로8PPO를 완료했다. 최초2회는 준비 구간으로 제외하고 나머지6회의 전체 전이를 전체 시간으로 나눴다. 중앙값은 각각23,958/23,100/24,377 전이/초다. 선택 기준은 최소3% 처리량 증가·전체VRAM7600MiB 이하·RAM여유16GiB 이상이었다. 동일 CUDA/물리/PPO 코드 SHA, 실제 복합지형 SHA와7.0564m 코너 미션을 대조했다. 환경 수가 달라 확률적 상태 궤적까지 동일한 것은 아니다. 6회 측정은 전체 맵 재생성 주기와 향후3~9단계의 최적 용량을 입증하지 않는다.

장비는 Core Ultra9 185H(16코어/22스레드), RTX4070 Laptop(8188MiB), 약63.5GiB RAM이다. 운영 학습5037~5111의75회 로그에서는 중앙값20,477 전이/초, 맵 생성 포함19,906 전이/초였다. 맵 재생성이 포함된5088 업데이트 수집 시간은109.094초다.44초 GPU 표본 중10개는 GPU10%미만인 재생성 구간이므로 전체 학습 GPU평균으로 해석하지 않는다. 알고리즘 최적화는 약0.3초이며 물리/수집과 맵 생성 비용이 큰 구간이다. 수치를 채우기 위해 LR·clip·entropy·물리 정밀도를 변경하지 않았다. 실제 작업의 병목을 먼저 측정하는 기준은 [NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#profiling)에 따른다.

확정 프로필: 환경12288, rollout32, epochs4, minibatches4, LR0.0001fixed, entropy0.001, clip0.1, CPU8, nconmax64, njmax256. 물리5ms/control20ms, actor49/critic49,8kg와 mixed-natural-initial-v3·corner-5to8-v1·정식500n 성공 기준을 유지했다. 프로필 값/해시는 변경하지 않았으며 실제 학습 설정 변경이 없어 Trainlog는 만들지 않았다.

정식 운영은5111에서 repair 저장하고 실험과 분리했다. 원본 SHA `db5c8c007b2e231e553bf30d6910a9a08df721cd2d874ab638548e2f38adf0ed`의 actor·critic·Adam을 정확히 유지해 같은 단계에서 재개했다. seed20260930·next_episode3636817·phase-bridge-v1을 보존했다. 신규 손실 업데이트는0이다. 기존107회 정책 손실 계보를 지우지 않았다. 5117 실제 완료 PPO·PID40532·OS 표시 창0개를 확인했고 다음 정식 경계는5500이다. 미래5500의 동작 개선이나 승급은 아직 미검증이다.

새500n READY 이벤트부터 한 명의 읽기 전용 `claude -p --model claude-opus-5-5 --effort max` 카운터가 적대 검토와 학습 전략 자문을 함께 맡는다. Codex는 독립 의견을 먼저 기록하고 인과 가설·예상 변화·반증 조건·최소 검증·부작용을 대조해 유지/교정/승급을 판단한다. 과거에 생성되거나 시작한 high 이벤트는 원래 조건을 유지한다. 모델은 주기적으로 깨우지 않으며, 실시간 GUI 없이500n 원본/라벨 영상과 전체 시계열을 계속 만든다.

max 실행은 출력 한도64000·stream-json을 사용한다. 부분/비공개 thinking은 결과로 사용하지 않고, 최종 result·정상 종료·정확한 modelUsage·JSON·READY SHA·결과 SHA·이벤트 effort를 검증한다. max 이벤트에 high/단독 영수증을 넣을 수 없다. 미래5500 max 심사가 완료됐다는 주장은 하지 않는다. 변경 중 dispatch hold를 선택된 이벤트 사이에서도 재확인해 추가 운영 컨트롤러와 GPU 조정이 경쟁하지 않도록 했다.

검증: 해당 CPU 테스트9건 PASS, PowerShell 구문 검사 PASS, skill-creator skill 검증 PASS. 유한 실제GPU 실험3건×8업데이트와 각 정책/optimizer 로드 보존 PASS, 새 운영 첫 완료 PPO/headless/PID 확인 PASS. 최초 실험 검사기의 state.smoke 키 가정 오류는 manifest.evidence.smoke로 바로잡았다. 원래 거부 기록을 보존하고 완료된 실제 실험을 재검증해 중복 학습을 피했다. 전체 기존 테스트 스위트를 통과했다고 주장하지 않는다.

원본: `runs/experiments/hardware-efficient-20261004/`. 게시: `artifacts/verification/hardware-efficient-20261004/`(원본/게시 바이트 SHA 대조). 실행: `C:\Users\SSAFY\Desktop\Self-PJT\13_LoadShift-Q\runs\delivery\20261001-143859\runtime\continue-s2-u5111-1791085942278407100`. 학생 관절각을 LLM이 직접 라벨링하거나 새 teacher loss/critic를 주입하지 않았다.
