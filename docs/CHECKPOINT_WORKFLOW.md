# GUI 학습과 체크포인트 확인

**현재 운송 학습의 기본 경로는 [GUI 학습과 배 접촉 도착 심사](BELLY_DOCKING_WORKFLOW.md)의 지속 파이프라인이다.** `--legacy` 없는 `train [--gui]`는 `scripts/delivery_workflow.py train [--gui]`로 전달된다. 환경 수는 고정 프로필 `configs/gui_learning.json`(현재 8192)이 정하고, PPO 완료 업데이트는 단계별(stage-local)로만 센다. 단계별 500의 배수에 동결 `model_<N>.pt`와 현재 단계 증거를, 10000의 배수에 단계 1..현재 두 순회 증거를 만들며 파이프라인은 판정·승급을 하지 않는다(외부 30분 하트비트가 한다). `--seed`를 생략하면 delivery 기본 master seed를 쓴다. `--checkpoint`는 이 경로로 전달하지 않는다(delivery `train --checkpoint`는 공식 교사 정책만 받고, 현재 delivery 정책은 `continue`/`correct`로 이어 간다). `--legacy` 없는 `train`에서 `--iterations`·`--save-interval`·`--num-envs`·`--task`는 오류다(rail 전용 옵션이며 정지 한도나 프로필 변경으로 해석하지 않는다). `--dry-run`은 전달할 명령과 프로필 값만 출력한다. `--run`·`--stage`가 필요하면 `delivery_workflow.py`를 직접 실행한다.

아래 8/32환경·50주기·replay/video 설명과 실행 근거는 기존 rail 진단 경로이며 학습 시 `--legacy`를 지정한다. 본문의 "현재"는 작성 당시(2026-09-30) 기준이고, 30분 하트비트 절은 초기 rail checkpoint 감시 설정의 기록이다(현재 하트비트 계약은 최신 문서를 따른다). 옛 누적 500 경계 정지 계약과 그 실행 근거는 [DELIVERY_WORKFLOW.md](DELIVERY_WORKFLOW.md)(과거 계약)에 보존한다. 새 운송 정책은 `delivery_workflow.py evaluate`로 녹화·평가한다.

사용자 결정(2026-09-30): GPU 물리 학습은 GUI 없이 수행하고, 중간 체크포인트를 GUI 재생 또는 영상으로 확인한다. Codex 하트비트는 30분마다 상태를 확인한다.

추가 요청(2026-09-30): 영상처럼 학습 과정을 보는 `train --gui` 모드를 추가했다. 기본 `train`은 기존 화면 없는 학습이다.

## 실행

저장소 루트에서 전용 환경을 활성화한다. 아래 실행기는 Isaac Lab의 기존 RSL-RL 학습·재생·영상 기능을 호출한다.

```powershell
. .\scripts\env.ps1

# 화면 없이 학습, PPO 50회 업데이트마다 checkpoint 저장
python scripts/checkpoint_workflow.py train --legacy

# GUI에서 실제 PPO 학습: 기본 8개 환경, 화면에는 0번 환경 1개 표시
python scripts/checkpoint_workflow.py train --legacy --gui

# 짧은 GUI 실행 확인
python scripts/checkpoint_workflow.py train --legacy --gui --iterations 2

# 특정 checkpoint에서 이어 학습
python scripts/checkpoint_workflow.py train --legacy --checkpoint logs/rsl_rl/loadshift_q/<run>/model_50.pt

# 최근 LoadShift-Q checkpoint를 Newton GUI에서 재생 (Ctrl+C로 종료)
python scripts/checkpoint_workflow.py replay

# 특정 checkpoint를 GUI 창 없이 녹화: 기본 500 제어 step, 약 10초
python scripts/checkpoint_workflow.py video --checkpoint logs/rsl_rl/loadshift_q/<run>/model_50.pt

# 읽기 전용 checkpoint 목록
python scripts/checkpoint_workflow.py status
```

- 학습: `--headless --viz none`, 초기 32개 환경, TensorBoard 로그, 1,500 PPO 업데이트. 횟수는 `--iterations`, 저장 주기는 `--save-interval`, 환경 수는 `--num-envs`로 조절한다. 50회는 시간이나 물리 step 수가 아니다.
- GUI 학습: `--gui`를 추가하면 native Newton OpenGL 창에서 0번 로봇을 따라간다. 기본 8개 환경에서 PPO를 학습하며 1개만 표시한다. 학습 횟수·저장 주기·checkpoint 이어 학습 옵션은 동일하다. 렌더링 비용으로 화면 없는 학습보다 느릴 수 있다. 고정 추적 카메라를 사용한다.
- 재생: 환경 1개, `newton_gl` 시각화, 실시간 재생. 학습한 정책을 불러오는 것이며 체크포인트 파일 자체가 영상은 아니다.
- 녹화: 환경 1개, headless Newton OpenGL, native video recorder. native 기본 출력은 해당 run 아래 `videos/play/`이며 checkpoint 이름을 영상 이름에 포함한다. `--video-steps`로 길이를 바꾼다.
- 학습 seed는 생략하면 새로 샘플링한다. 재생·녹화는 비교를 위해 기본 seed `20260930`을 사용하며 `--seed`로 변경할 수 있다. seed 고정만으로 지형×적재 holdout이 완성되는 것은 아니다.
- checkpoint를 생략하면 `logs/rsl_rl/loadshift_q/*/model_*.pt` 중 최근 수정된 비어 있지 않은 파일을 선택한다. 다른 task의 파일은 명시적으로 `--task`와 `--checkpoint`를 함께 지정한다. checkpoint가 없으면 실패하고 다른 정책으로 대체하지 않는다.
- `--dry-run`은 실행 인자를 출력할 뿐 시뮬레이션·학습·렌더링을 실행하지 않는다.

정책 입력이나 모델 구조를 바꾼 뒤에는 과거 checkpoint가 호환되지 않을 수 있다. native loader 오류를 숨기지 않는다. 현재 저장된 설치 검사용 `model_0.pt`는 유효한 운송 정책이나 완성 checkpoint가 아니며, 주 실험에서 관측 구조를 변경했다면 새 학습 결과를 사용해야 한다.

## 30분 하트비트

하트비트는 checkpoint 파일·TensorBoard 지표·실험 결과·프로세스 상태를 읽고 유지·수정 검토·완료 후보를 판단한다. 새 checkpoint가 없거나 학습이 정상 진행 중이며 필요한 조치가 없으면 조용히 대기한다. 새 checkpoint, 실패, 의미 있는 변화 또는 사용자 결정이 필요할 때만 알린다.

GPU 학습·균형 실험이 실행 중이면 별도 GUI·녹화·평가를 띄우지 않는다. 이 설정 요청은 실행 중 프로세스 종료, 보상·관측·물리 코드의 자동 수정, 새로운 장시간 학습의 시작을 승인하는 요청으로 확대하지 않는다. 수정이 필요하면 원인·근거·변경 후보를 보고한다. 완료는 평균 보상이나 영상 한 편만으로 판정하지 않고, 미관측 조건의 반복 평가 근거를 요구한다.

## 확인 수준

실행 인자와 checkpoint 선택 경계는 GPU 없이 테스트한다. native 설치 소스에서 headless 학습, checkpoint 로드, Newton OpenGL 영상 캡처 경로를 확인했다. 일반 replay/video 모드의 전체 실행과 첫 예약 감시 실행은 별도 검증이 필요하다.

### GUI 학습 실행 확인 — 2026-09-30

- **observed:** RTX 4070 Laptop / Newton-MJWarp에서 GUI 학습 8개 환경 × 24 step × 2 PPO 업데이트 = 384 transition, 학습 구간 5.31초, exit 0. 짧은 확인 실행에서는 `--save-interval 1`을 사용했다.
- **observed:** `model_0.pt`와 `model_1.pt`가 저장됐고 actor 첫 층 가중치의 최대 변화량은 약 0.003426이었다. 정책 재생이 아닌 실제 학습이다. 저장 설정에서 `gui_training: true`, `headless: false`, `visible_env_indices: [0]`을 확인했다.
- **observed:** native recorder로 48프레임을 캡처하고 [프레임](../logs/archive/gui-mode-check/gui-follow-frame.png)을 직접 확인했다. 로봇·화물·지형이 표시됐다. [실행 로그](../logs/archive/gui-mode-check/follow-runtime.log), [MP4](../logs/rsl_rl/loadshift_q/2026-09-30_14-55-35_gui-smoke-follow/videos/train/clip_0000.mp4), 체크포인트는 로컬 `logs/`에 있으며 Git 추적 대상이 아니다.
- **observed:** CPU 테스트 20건 통과. **UNVERIFIED:** 장시간 GUI 학습 안정성과 운송 성능. 현재 GUI는 기존 rail 화물 태스크다. [상자 내부 자유 화물](TERRAIN_AND_CARGO_RESEARCH.md)과 [난이도 승급·매 에피소드 새 맵](CURRICULUM_DESIGN.md)의 주 환경 구현은 아직 완료되지 않았다.

## 초기 모델 영상에서 추가 확인한 사항

2026-09-30 [초기 미션 실행](INITIAL_MISSION.md)에서 기존 `model_0.pt`의 평지·요철 GPU 재생과 MP4 캡처를 확인했다. 이 검증은 원래 47차원 입력을 재현하는 별도 `initial_mission.py`의 결과다. 현재 45차원 관측의 일반 `video` 모드와 과거 모델의 호환 성공을 뜻하지 않는다.

녹화 의존성은 `uv pip install --python vendor/IsaacLab/.venv/Scripts/python.exe -e ".[video]"`로 설치한다. Windows에서 공통 `prepare_hidden_gl()`이 WGL을 먼저 초기화해 EGL headless 실패를 피하고 숨겨진 창의 native 프레임을 사용한다.
