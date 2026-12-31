# Picky Sim

SO-101이 L자형 바구니에 쌓인 봉제인형 12개 중 목표 인형을 수거함으로 옮기는 MuJoCo 시뮬레이션입니다. 인형은 Rigid Body(강체)로 모델링합니다.

| 파일 | 책임 |
| --- | --- |
| [`scene.xml`](scene.xml), [`assets/`](assets) | SO-101 모델, 바구니와 수거함, 인형, 조명과 카메라 위치 |
| [`task.py`](task.py), [`pile.py`](pile.py), [`robot.py`](robot.py) | 물리 진행, 재배치, 관절과 준비 자세, 성공 및 실패 판정 |
| [`camera.py`](camera.py), [`wrist_view.py`](wrist_view.py) | RGB 영상, Segmentation(영역 분할), 뷰 선택, 손목 화면과 목표 표시 |
| [`build_scene.py`](build_scene.py), [`tools/`](tools) | 장면 생성과 에셋 변환 |

[ACT](../agents/act/README.md)는 `sim`을 불러와 장면을 표시하고 SO-101 Leader(조작용 로봇 팔)의 입력, 녹화 세션, Dataset(데이터셋) 저장과 Hub(원격 저장소) 동기화를 관리합니다. 장비와 준비 자세는 [공통 로봇 설정](../agents/robot-config.json)에 있습니다.

## 시작하기

[패키지 설정](pyproject.toml)은 이 디렉터리의 Python 코드를 `sim`이라는 이름으로 설치합니다.

[저장소 설치 안내](../../README.md#저장소와-picky-환경-준비)에 따라 `picky` 환경을 준비합니다. 시뮬레이션만 설치하려면 활성화한 Python 3.12 환경에서 저장소 루트를 기준으로 `python -m pip install -e ./picky-packages/sim`을 실행합니다.

```sh
python -c "from sim.task import PickyTask; task = PickyTask(); task.step(); print(len(task.toys), 'toys')"
```

화면에서 확인하려면 `picky-packages/agents/act`에서 `python main.py`를 실행합니다. 같은 위치에서 `python main.py --render`로 카메라 이미지 다섯 장을 저장할 수 있습니다. Leader(조작용 로봇 팔) 연결과 시연 저장에 필요한 의존성은 [ACT 설치 안내](../agents/act/README.md#실행)를 참고합니다.

## 배치와 성공 기준

- 로봇 베이스 중심이 원점입니다. 바구니 방향은 +Y, 로봇의 오른쪽은 +X, 높이는 +Z입니다.
- 전체 외곽은 220 × 220 mm입니다. L자형 바구니 벽은 70 mm, 바닥이 막힌 수거함 벽은 113 mm 높이입니다. 수거함의 안쪽 폭과 깊이는 각 96 mm입니다.
- 인형별 가장 긴 치수는 78~95 mm입니다. 각 인형은 자유롭게 움직이며 여러 개의 Convex Hull(볼록 껍질)로 충돌을 계산합니다. 질량과 마찰은 시뮬레이션용 가정값입니다.
- `Third-Cam`은 로봇 오른쪽 앞 삼각대의 높이 650 mm에서 바구니 쪽을 내려다봅니다. 수직 아래 방향에서 20° 기울여 로봇이 화면 아래쪽에, 수거함이 오른쪽 위에 보이도록 설정했습니다. 각도를 바꾸려면 `build_scene.py`의 `THIRD_TILT_DEG`를 수정한 뒤 장면을 다시 생성합니다. `wrist_cam`은 SO-101 손목 움직임을 따릅니다. 삼각대는 외형만 표현하며 충돌은 계산하지 않습니다.
- `task.py`의 `PickyTask.step()`은 2 ms씩 진행합니다. 인형이 로봇과 떨어져 수거함 바닥에 접촉하고 선속도 25 mm/s 이하, 각속도 1 rad/s 이하인 상태를 연속 0.3초 유지하면 인형 이름을 반환합니다. 그전에는 `None`을 반환합니다. 최초 성공은 `reset()`까지 유지됩니다.
- 성공 판정은 수거함 안에서 인형이 놓인 최종 상태를 기준으로 합니다. 목표를 지정한 경우 다른 인형을 놓거나 여러 개를 함께 놓으면 실패합니다.
- `PickyTask.reset()`은 `ready` Keyframe(준비 자세)에서 로봇 자세와 인형 배치를 복원합니다. `picky-packages/agents/act`에서 실행하면 호출자가 전달한 준비 자세 로더를 통해 `agents/robot-config.json`의 최신 관절 각도를 적용합니다.

## 장면 재생성

에셋은 이 디렉터리의 `assets/`에 있습니다.

- `assets/source/`에는 원본 GLB 12개가 있습니다.
- `assets/plush/`에는 인형별 OBJ, MTL, PNG, MuJoCo 재질과 충돌 형상을 담은 `materials.xml`이 있습니다. `catalog.json`에 원본 크기와 출처를 기록했습니다.
- `assets/so101/`에는 MuJoCo Menagerie 원본 모델, STL, 문서와 라이선스가 있습니다.
- `build_scene.py`의 `DROPS`에서 인형 크기와 초기 낙하 위치를, 상단의 상수에서 배치를 조정합니다. `python -m sim.build_scene`으로 `scene.xml`을 다시 만듭니다. 생성 중에는 벽을 임시로 높여 인형을 쌓고, 실제 높이로 돌려놓은 뒤 물리 시뮬레이션으로 안정화합니다. 실행할 때는 저장된 초기 장면을 복원합니다.

기존 에셋으로 장면을 다시 생성하려면 `picky` 환경을 활성화하고 저장소 루트에서 실행합니다.

```sh
python -m sim.build_scene
```

공통 로봇 설정의 `ready_pose_deg`를 생성된 XML에 넣으려면 `--config picky-packages/agents/robot-config.json`을 추가합니다.

원본 다운로드나 에셋 변환이 필요할 때는 아래 명령을 실행한 뒤 장면을 다시 생성합니다. 내려받기 스크립트는 이미 존재하는 원본을 건너뜁니다. 변환은 별도 환경에서 V-HACD(볼록 분해)를 수행합니다.

```sh
python picky-packages/sim/tools/download.py
uv run --isolated --python 3.12 --with vhacdx==0.1.1 --with numpy --with pillow python picky-packages/sim/tools/convert.py
```

출처와 수정 내용은 [CREDITS.md](CREDITS.md)에 있습니다.

## 검증

저장소 루트에서 실행합니다. 물리, 인형 배치, 배송 성공과 실패, 손목 화면을 검사합니다.

```sh
python -m unittest discover -s picky-packages/sim/tests -v
(cd picky-packages/agents/act && python -m unittest -v)
```

두 번째 명령은 ACT의 조작과 녹화 흐름을 검사합니다.
