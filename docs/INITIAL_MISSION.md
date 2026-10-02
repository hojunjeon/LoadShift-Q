# 초기 체크포인트의 적재 이동 미션

2026-09-30 사용자가 초기 상태 확인을 위해 기본 모델로 미션을 수행하고 영상을 첨부하도록 요청했다. 현재 로컬에 있는 초기 체크포인트를 사용해 실제 Newton/MJWarp GPU 시뮬레이션을 실행했다. 추가 학습이나 다른 정책으로의 교체는 하지 않았다.

## 사용한 모델과 미션

- 체크포인트: `logs/rsl_rl/loadshift_q/2026-09-30_11-33-06/model_0.pt`.
- 설치 smoke training의 `max_iterations=1` 산출물이며 저장된 iteration index는 0이다. 충분히 학습한 기본 보행 정책을 뜻하지 않는다.
- 로봇: ANYmal C, 고정 tray와 8kg 수동 이동 화물, 초기 레일 위치 0m.
- 구동기: 기존 ANYdrive LSTM 설정. 영상 확보를 위한 실행에서 임의 PD 제어로 정책 행동을 대체하지 않았다.
- 미션: 처음 1초는 정지 명령, 이후 전방 0.3m/s 명령. 총 12초 안에 전방 2m에 도달하고 옆 이동이 ±0.5m 이내이며 자세 유지 기준을 벗어나지 않아야 성공이다.
- 조건: 평지 1회와 새 랜덤 요철 지형 1회. 요철은 6×6m, 원시 높이 표본 ±1.5cm이고 실제 geometry·seed를 저장했다.
- 실패 기준: roll/pitch 절댓값 45° 초과 또는 지형 origin 대비 base 높이 0.25m 미만. 자동 리셋 없이 실패 이후도 12초까지 촬영했다.

**입력 호환성:** 이 체크포인트는 원래의 47차원 입력을 요구하며 여기에는 레일 위치·속도가 포함된다. 재생 실행에서만 그 스키마와 관절 순서를 복원하고 저장된 runner 설정을 읽었다. 현재 프로젝트의 다리 관측 whitelist는 유지했다. 따라서 이 실행을 특권 정보가 없는 B0나 제안 정책의 공정한 최종 비교 결과로 사용하지 않는다.

## 실제 결과

| 지형 | 영상 길이 | 최초 기준 미달 | 최종 전방 변위 | 최대 전방 변위 | 2m 미션 |
|---|---:|---:|---:|---:|---|
| 평지 | 12초 | 0.76초 | 0.200m | 0.205m | 실패 |
| 랜덤 요철 | 12초 | 0.76초 | 0.186m | 0.198m | 실패 |

**observed:** 두 경우 모두 전방 이동 명령을 주기 전부터 자세 유지 기준을 벗어났으며, 영상의 2초 시점에서 로봇이 뒤집힌 상태를 확인했다. 현재 체크포인트가 초기 미션을 수행하지 못한다는 기준 측정이다. 이 결과로 ANYmal C 자체나 충분히 학습한 공식 보행 정책의 능력을 판단하지 않는다.

합본은 원본 프레임을 그대로 이어 붙인 **앞 12초 평지 → 뒤 12초 랜덤 요철** 순서다. H.264, 1280×720, 25fps, 600프레임, 24초를 ffprobe로 확인했다. 원본 각 300프레임의 실제 시뮬레이터 캡처이며 생성 영상이나 데이터 애니메이션이 아니다.

- [24초 합본 영상](../runs/experiments/initial-mission-20260930-v3/initial-mission.mp4)
- [평지 원본](../runs/experiments/initial-mission-20260930-v3/flat/initial-flat_0000.mp4), [실행 조건·결과](../runs/experiments/initial-mission-20260930-v3/flat/manifest.json)
- [요철 원본](../runs/experiments/initial-mission-20260930-v3/rough/initial-rough_0000.mp4), [실행 조건·결과](../runs/experiments/initial-mission-20260930-v3/rough/manifest.json)

각 폴더에 `timeseries.csv`, 실제 로드한 `mission_robot.usda`, `runtime.log`가 있고 요철 폴더에는 `terrain.npz`도 있다. 원시 산출물은 `runs/` 아래이므로 Git 추적에서 제외된다.

## 재실행

```powershell
. .\scripts\env.ps1
uv pip install --python vendor/IsaacLab/.venv/Scripts/python.exe -e ".[test,video]"
python scripts/initial_mission.py --output runs/experiments/initial-mission-replay
```

출력 폴더는 새 경로를 사용한다. 필요한 체크포인트나 저장된 `params/agent.yaml`이 없으면 실행을 실패시키고 다른 정책을 대신 쓰지 않는다. `scripts/initial_mission.py`는 평지와 요철의 원본 MP4를 생성한다. 두 원본의 합본은 아래처럼 FFmpeg로 만들 수 있다.

```powershell
@("file 'flat/initial-flat_0000.mp4'", "file 'rough/initial-rough_0000.mp4'") |
  Set-Content runs/experiments/initial-mission-replay/playlist.txt -Encoding ascii
ffmpeg -f concat -safe 1 -i runs/experiments/initial-mission-replay/playlist.txt -c copy -movflags +faststart runs/experiments/initial-mission-replay/initial-mission.mp4
```

Windows의 EGL headless 초기화가 실패하여 WGL 모듈을 먼저 초기화하고 Newton의 숨겨진 창에서 프레임을 캡처했다. 공통 처리는 `checkpoint_workflow.prepare_hidden_gl()`에 두었다. native recorder가 요구하는 MoviePy 1.0.3·imageio-ffmpeg를 전용 가상환경에 설치하고 `video` optional dependency로 기록했다.

실행 중 발견한 fresh runner config의 `stochastic` 호환 오류는 이 체크포인트에 저장된 native-normalized runner 설정을 사용해 해결했다. 가중치와 정규화 통계를 임의 변환하지 않았다. CPU 테스트 20건, 동영상 metadata 검사와 각 지형의 시작·실패 이후 프레임 확인을 수행했다. 보행 정책의 본 학습과 적재 추정·적응은 후속 작업이다.
