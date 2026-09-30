# 로컬 PC 설정

Windows 11 노트북 한 대에서 Isaac Lab 3.0 EA(kit-less, Newton/MJWarp)로 LoadShift-Q를 실행하기 위한 설정이다. 2026-09-30에 아래 장비에서 처음부터 설치하고 검증했다.

| 항목 | 값 |
|---|---|
| OS | Windows 11 Enterprise 10.0.26200 |
| CPU / RAM | Core Ultra 9 185H / 64 GB |
| GPU | RTX 4070 Laptop, 8 GB, 드라이버 591.44 |
| Python | 3.12.13 (uv 관리형) |
| 주요 패키지 | torch 2.11.0+cu128, warp-lang 1.16.0, newton 1.5.2, mujoco / mujoco-warp 3.11.0, rsl-rl-lib 5.4.1, usd-exchange 2.3.0 |
| Isaac Lab | `v3.0.0-EA` 태그, 커밋 `ae37b028ea415c91ea2bc32609efcd759ed2b974` |

## 설치

사전 조건은 NVIDIA 드라이버(Isaac Lab 문서 권장 581.42 이상), `git`, `uv`, Windows long path 활성화다. 저장소 루트에서 한 번 실행한다. 다시 실행해도 안전하다.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1
```

스크립트가 하는 일:

1. 사전 조건 확인
2. `vendor/IsaacLab`에 Isaac Lab을 `v3.0.0-EA`로 받고 커밋 해시를 대조
3. `vendor/IsaacLab`에서 `uv sync --frozen`으로 잠금 파일 그대로 환경 구성 (`vendor/IsaacLab/.venv`)
4. 이 패키지를 `[test]` extra와 함께 editable로 설치
5. ANYmal-C 원본 USD를 `vendor/assets`에 받고 `scripts/build_asset.py`로 `assets/generated/anymal_c_load.usda` 생성
6. `scripts/preflight.py`와 CPU 단위 테스트 실행

첫 실행은 PyTorch(약 2.6 GB)를 포함해 수 GB를 받는다. `vendor/`, `logs/`, `assets/generated/`는 `.gitignore` 대상이다.

## 매 세션

```powershell
. .\scripts\env.ps1
isaaclab train --rl_library rsl_rl --task IsaacContrib-Velocity-Rough-AnymalC physics=newton_mjwarp --num_envs 32 --viz none
```

`env.ps1`은 가상환경을 활성화하고 `PXR_WORK_THREAD_LIMIT=1`을 설정한다. 끄려면 `deactivate`.

## 설정 결정과 이유

- **`uv sync --frozen`**: 태그의 `uv.lock`이 워크스페이스 패키지 버전 표기 2건(`isaaclab` 17.0.1→17.0.2, `isaaclab-rl` 0.16.2→0.16.3)만 뒤처져 `--locked`가 실패한다. 외부 의존성 438개는 동일하므로 잠금 파일을 고치지 않고 그대로 설치한다.
- **`PXR_WORK_THREAD_LIMIT=1`**: kit-less는 `usd-exchange` 2.3.0(OpenUSD 25.05)을 쓰는데, Isaac Lab known issues에 따르면 26.05 미만은 한 강체에 collider가 여럿일 때 USD 파싱 중 충돌할 수 있다. 문서가 제시한 우회책이다. OpenUSD 26.05 이상으로 올라가면 제거한다.
- **가상환경 위치**: Isaac Lab 체크아웃의 기본 위치(`vendor/IsaacLab/.venv`)를 쓴다. `vendor/IsaacLab`에서 `uv sync`를 직접 다시 돌리면 exact sync라 이 패키지와 pytest가 지워진다. 그럴 때는 설치 스크립트를 다시 실행한다.
- **VRAM**: Isaac Lab 문서의 16 GB 최소치는 Isaac Sim 기준이다. kit-less Newton에서는 env 수로 조절한다(아래 측정 참고).

## 검증 결과 (2026-09-30)

| 검사 | 결과 |
|---|---|
| `scripts/preflight.py` | PASS, CUDA 사용 가능, VRAM 8.0 GiB, CUDA runtime 12.8 |
| `pytest -q` | 15 passed |
| `Isaac-Cartpole-Direct`, `physics=newton_mjwarp`, 5 iteration | 완료, 약 16만 steps/s |
| `IsaacContrib-Velocity-Rough-AnymalC`, 32 env, 3 iteration | 완료, 워밍업 후 1,000~1,400 steps/s, 최대 VRAM 2,485 MiB (1초 간격 `nvidia-smi`) |
| `LoadShift-Q-Rough-Anymal-C-v0`, 1 env, 1 iteration (아래 1번 우회) | 완료. 관절 13개(`payload_slide` 포함), action 12 |

이 결과는 설치와 실행 경로를 확인한 것이다. 학습 성능이나 적재물 물리의 타당성을 뜻하지 않는다.

## 다음 작업: 설정 중 발견한 코드 문제

커밋 `b534353` 코드 기준이며, 세팅 범위 밖이라 수정하지 않았다. 작성 시점에 다른 세션이 `build_asset.py`, `env_cfg.py`, `environment.py`를 고치고 있었으므로 반영 여부를 다시 확인한다.

1. **`scripts/train.py`의 `--physics newton_mjwarp`**: EA는 Hydra식 선택자 `physics=newton_mjwarp`를 쓰므로 `unrecognized arguments: --physics`로 종료된다. 같은 진입점을 `physics=newton_mjwarp`로 직접 호출하면 실행된다.
2. **`scripts/build_asset.py`의 xformOp 순서**: `AddScaleOp()` 뒤에 `AddTranslateOp()`를 붙여 이동값이 scale에 곱해진다. 생성된 USD의 월드 좌표가 트레이 z=0.006 m(의도 0.24), 적재물 z=0.038 m(의도 0.38)이며, 조인트 앵커 `localPos0`(0.38)와 어긋난다.
3. **정책 관측의 rail 상태 누출**: `policy` 그룹이 `joint_pos (13,)`, `joint_vel (13,)`로 `payload_slide` 위치·속도를 포함한다(총 47차원). DESIGN.md 4절은 이를 actor 입력에서 제외하도록 한다. `config.py`의 `OBS_DIM = 48`과도 다르다.
4. **`env_cfg.py`의 `ASSET_PATH`**: `Path("assets/generated/...").resolve()`가 import 시점의 현재 폴더 기준이라 저장소 루트가 아닌 곳에서 실행하면 경로가 틀어진다(코드 확인, 실행 재현은 안 함).
5. **확인 안 됨**: `_apply_passive_payload_force`의 수동 rail 힘이 실제로 적용되는지. EA는 `robot.data.*`가 `ProxyArray`를 반환하고 effort 설정이 `robot.actuators.target_command`로 옮겨졌으므로 별도 검증이 필요하다.

## 참고

- [Isaac Lab 3.0 EA 릴리스](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0-EA)
- 설치 문서: `vendor/IsaacLab/docs/source/setup/installation/index.rst`
- Known issues: `vendor/IsaacLab/docs/source/refs/issues.rst` (Newton backends 절)
- 2.x→3.0 마이그레이션: `vendor/IsaacLab/docs/source/migration/migrating_to_isaaclab_3-0.rst`
