# Picky ACT

SO-101이 봉제인형 12개 중 아무 인형이나 하나를 오른쪽 위 수거함으로 옮기는 MuJoCo 초기 환경입니다. 인형은 모양이 고정된 Rigid Body(강체)입니다. ACT 학습, 시연 수집, 실물 로봇 연결은 포함하지 않습니다.

## 실행

기존 Picky 저장소의 Conda 환경에서 다음과 같이 실행합니다. 변환된 파일을 함께 제공하므로 다시 내려받을 필요가 없습니다.

```sh
conda activate picky
cd picky-act
python main.py
```

macOS에서는 실행기가 같은 환경의 `mjpython`으로 자동 전환합니다. 첫 화면은 일시 정지 상태입니다. 키보드를 영문으로 설정하고 MuJoCo 창에 포커스를 둡니다.

| 키 | 동작 |
| --- | --- |
| V | 전체 작업대, 상단, 손목, 인형 근접, 삼각대 포함 전경 순으로 전환 |
| F | 마우스로 회전하고 확대할 수 있는 자유 시점 |
| P | 물리 시뮬레이션 재생 또는 일시 정지 |
| R | 인형 배치와 로봇을 준비 자세로 복원하고 일시 정지 |

```sh
python main.py --camera Third-Cam
python main.py --camera wrist_cam
python main.py --render
python -m unittest -v
```

`--render`는 MuJoCo로 다섯 시점을 1600 × 1200으로 렌더링해 `outputs/`에 저장합니다. 테스트는 창을 열지 않습니다. 검증한 환경은 Python 3.12, MuJoCo 4.0.1, NumPy 2.2.6, Pillow 12.3.0입니다.

## 배치와 성공 기준

- 로봇 베이스 중심이 원점입니다. 바구니 방향은 +Y, 로봇의 오른쪽은 +X, 높이는 +Z입니다.
- 전체 외곽은 220 × 220 mm입니다. L자형 바구니 벽은 70 mm, 바닥이 막힌 수거함 벽은 113 mm 높이입니다. 수거함의 안쪽 폭과 깊이는 각 96 mm입니다.
- 인형별 가장 긴 치수는 78~95 mm입니다. 각 인형은 자유롭게 움직이며 여러 개의 Convex Hull(볼록 껍질)로 충돌을 계산합니다. 질량과 마찰은 시뮬레이션용 가정값입니다.
- `Third-Cam`은 오른쪽 삼각대에서 뻗은 지지대 끝의 높이 650 mm에 고정됩니다. `wrist_cam`은 SO-101 손목 움직임을 따릅니다. 삼각대는 외형만 표현하며 충돌은 계산하지 않습니다.
- `task.py`의 `PickyTask.step()`은 2 ms씩 진행합니다. 인형이 로봇과 떨어져 수거함 바닥에 접촉하고 선속도 25 mm/s 이하, 각속도 1 rad/s 이하인 상태를 연속 0.3초 유지하면 인형 이름을 반환합니다. 그전에는 `None`을 반환합니다. 최초 성공은 `reset()`까지 유지됩니다.
- 성공 판정은 최종 배치만 확인합니다. 들어 올리는 동작이나 파지 이력은 검사하지 않습니다. 검증은 두 작업 지점의 정적 도달 가능성과 인형별 낙하 판정까지 수행했습니다.
- `scene.xml`을 직접 불러오면 `ready` Keyframe(준비 자세)을 적용해야 실행기와 같은 자세가 됩니다. `PickyTask.reset()`이 이 작업을 수행합니다.

## 파일과 재생성

- `assets/source/`에는 원본 GLB 12개가 있습니다.
- `assets/plush/`에는 인형별 OBJ, MTL, PNG, MuJoCo 재질과 충돌 형상을 담은 `materials.xml`이 있습니다. `catalog.json`에 원본 크기와 출처를 기록했습니다.
- `assets/so101/`에는 MuJoCo Menagerie 원본 모델, STL, 문서와 라이선스가 있습니다.
- `build_scene.py`의 `DROPS`에서 인형 크기와 초기 낙하 위치를, 상단의 상수에서 배치와 준비 자세를 조정합니다. `python build_scene.py`로 `scene.xml`을 다시 만듭니다. 생성 중에는 벽을 임시로 높여 인형을 쌓고, 실제 높이로 돌려놓은 뒤 물리 시뮬레이션으로 안정화합니다. 실행할 때는 저장된 초기 장면을 복원합니다.

아래 명령은 원본이나 변환 결과를 다시 만들 때만 필요합니다. 내려받기 스크립트는 이미 존재하는 원본을 건너뜁니다. 변환은 별도 환경에서 V-HACD(볼록 분해)를 수행합니다.

```sh
python tools/download.py
uv run --python 3.12 --with vhacdx==0.1.1 --with numpy --with pillow python tools/convert.py
python build_scene.py
python -m unittest -v
python main.py --render
```

출처와 수정 내용은 [CREDITS.md](CREDITS.md)에 정리했습니다.
