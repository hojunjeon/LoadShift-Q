# 학습 산출물 경로

규칙의 기준은 [AGENTS.md](../AGENTS.md)의 "산출물 경로 규칙"이다. 2026-10-11 사용자 요청으로 다시 정리했다. 사람이 보는 곳은 `training/` 하나다.

## 사람이 보는 결과: `training/` (Git 추적)

```text
training/
├── README.md                          run 목록
├── 01-delivery-bellydock/             이전 과제(배 도킹 운송), 정지
│   ├── README.md                      체크포인트 표 + 학습 버전(trainlog) 표
│   └── stage1/ … stage5/
├── 02-goal-reach/                     현재 과제(목표 도달형 험지 운송)
│   ├── README.md
│   └── stage1/
│       └── u2000-v058/                체크포인트 하나
│           ├── summary.md             정식 미션 결과, 영상 판정, 결정
│           ├── mission-1.mp4 …        정식 미션 k의 라벨 영상
│           ├── model.pt               정책
│           └── data/                  나머지 원본 증거(원래 상대 경로, 바이트 그대로)
│               └── layout.json        옛 경로 → 새 경로, 크기, SHA-256
├── _archive/                          2026-09-30 초기 시험 학습 2개(원래 형식)
└── migration-20261011.json            artifacts/training → training 이동 기록
```

- 체크포인트 이름: `<run>/stage<S>/u<업데이트>-v<버전>`. 업데이트는 단계별 완료 PPO 수이고 4자리 이상이다.
- 버전 `v<TTT>`는 그 체크포인트를 동결하기 전에 쓴 마지막 trainlog 번호다. 같은 단계·같은 업데이트라도 학습 방법이 다르면 버전이 다르다. 판정·기록만 바꾼 경우는 trainlog가 없으므로 버전도 그대로다.
- 새 run 번호는 다른 출발점에서 새로 학습할 때만 붙인다(과제 변경, 처음부터 학습, 다른 사전학습 정책). 번호와 세션의 대응은 `src/loadshift_q/training_tree.py`의 `RUNS`에 있다.
- 게시: `python scripts/training_tree.py publish runs/delivery/<session>/stage_<S>/model_<N> [--window <훈련 기록 json> …]`. 원본을 복사한다. 훈련 기록(`--window`, `training-windows/`)은 복사하지 않고 `layout.json`에 원본 경로·크기·SHA만 남긴다(사용자 지시 2026-10-29, LFS 한도). 원본은 `runs/`에 있다. summary.md와 README 표를 다시 만든다. 심사 뒤 같은 명령을 다시 실행하면 결정이 반영된다.
- 영상 정지 화면(png·jpg)은 게시하지 않는다(사용자 지시 2026-10-29). `layout.json`은 그 파일을 `"to": null`로 기록하고, 원본은 `runs/`에 남는다. 이전에 게시한 35,411개(8.7 GB)는 Git 추적에서 뺐다. 목록과 마지막 커밋은 `training/removed-stills-20261029.json`에 있다. 같은 날 게시된 훈련 기록(LFS 84개)도 Git 추적에서 뺐다. 파일은 로컬 `training/`에 남는다(무시 대상). 목록은 `training/removed-training-windows-20261029.json`에 있다.
- 검증 기록: `docs/verification/<주제>-<yyyymmdd>/`.

## 프로그램 원본: `runs/`, `logs/` (Git 제외, 사람이 볼 필요 없음)

```text
runs/
├── delivery/                          학습 프로그램 작업 폴더(코드 경로)
│   ├── active-run.json  path-redirects.json  review-events/  review-dispatch.json  …
│   └── goal-reach-20261011/           현재 세션(= training/02-goal-reach의 원본)
│       ├── run.json                   active_execution
│       ├── runtime/<NN>-<작업>-s<S>-u<시작>/   실행 하나(예: 03-continue-s1-u1312)
│       └── stage_<S>/model_<N>/       동결 정책과 full-sweep 원본
├── experiments/<주제>/                스모크·벤치마크(새 실험)
└── _archive/
    ├── 01-delivery-bellydock/20261001-143859/   이전 과제 원본
    ├── sessions/                      09-30 초기 세션
    ├── experiments/                   지난 실험
    └── moves-20261011.json            이동 기록
logs/
├── learning/goal-reach-20261011/<실행 이름>/   PPO tfevents
├── learning/goal-reach-20261011/launches/<시각>-<라벨>/   Detach stdout/stderr
├── operator/  controllers/            오늘(현재 과제) 운영 파일
├── rsl_rl/  setup/                    기본 학습기 출력(checkpoint_workflow가 읽음), 설치 로그
└── _archive/                          지난 운영·컨트롤러·학습 로그
```

- 실행 폴더 이름은 `<순번>-<작업>-s<단계>-u<시작 업데이트>`다. 2026-10-11 이전 이름(`continue-s1-u1312-<time_ns>`)은 `path-redirects.json`으로 새 이름에 연결한다.
- 경로 계산은 `src/loadshift_q/run_paths.py`(`resolve_path`, `execution_path`, `run_root`, `boundary_root`)를 쓴다. 옛 절대 경로는 `runs/delivery/path-redirects.json`의 `{from, to}`를 끝까지 따라간다.
- 증거 파일과 freeze/READY/evaluation/계보 JSON은 바이트를 고쳐 쓰지 않는다. 이동은 같은 볼륨에서 하고 전후 크기·SHA를 대조한다.
